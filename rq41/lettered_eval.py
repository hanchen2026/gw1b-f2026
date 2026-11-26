"""Score one checkpoint on the lettered ARC-Easy, ARC-Challenge, PIQA and HellaSwag tasks (decision log d-22).

Real evaluation (inside a Slurm GPU allocation; started by rq41/suite_job.py stage "lettered"):
  python -m rq41.lettered_eval --run RUN --step STEP --out NEW_DIR
Full-structure dry run (CPU, no model; every real question through the record checks):
  python -m rq41.lettered_eval --fake-lm --out NEW_DIR

Zero-shot, complete splits, dataset commits from rq41/lettered_revisions.json. Records and checks
are rq41/suite.py's, so the bundle is a suite-schema bundle that rq41.final_analysis pairs with the
cloze scores for H2. The fake model gives deterministic made-up scores and says nothing about any model.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from rq41 import lettered, suite
from rq41.suite_eval import fake_lm, task_sources

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--step", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(lettered.LETTERED_TASKS))
    ap.add_argument("--revisions", default=str(ROOT / "rq41/lettered_revisions.json"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--fake-lm", action="store_true", help="cpu structure dry run with made-up scores")
    args = ap.parse_args(argv)
    if not args.fake_lm and (not args.run or args.step is None or not os.environ.get("SLURM_JOB_ID")):
        ap.error("real evaluation needs --run, --step and a Slurm allocation (use rq41/suite.sbatch)")

    from gw1b.rq41_records import reserve_output
    import lm_eval

    out = reserve_output(args.out)  # refuse an existing folder before any expensive work
    revisions = json.loads(Path(args.revisions).read_text())
    names = args.tasks.split(",")
    manager, tasks, layout, calls = lettered.prepare(names, revisions["dataset_commits"], revisions["expected_examples"])
    print("lettered tasks: {} tasks, {} questions, each document identical to its cloze twin".format(
        len(tasks), sum(v["examples"] for v in layout.values())), flush=True)

    if args.fake_lm:
        lm = fake_lm()
        metadata = {"synthetic": True,
                    "model": {"run_name": "fake-lm-dry-run", "loaded_step": None, "training_tokens": None},
                    "provenance": {"slurm_job_id": os.environ.get("SLURM_JOB_ID")},
                    "protocol": {"batch_size": args.batch_size}}
    else:
        from gw1b.evaluate import load_run
        from gw1b.lm_eval_adapter import GW1BLM
        from gw1b.rq41_evaluation import build_metadata
        from gw1b.tokenizer import Tokenizer
        model, cfg, loaded_step = load_run(args.run, args.step, shard_params=False)
        if loaded_step != args.step:
            raise ValueError("restored step {} differs from requested {}".format(loaded_step, args.step))
        tok = Tokenizer(cfg.data.tokenizer)
        lm = GW1BLM(model, tok, batch_size=args.batch_size)
        metadata = build_metadata(args.run, cfg, model, tok, loaded_step, args.batch_size, args.eval_seed)
        print(json.dumps(metadata["provenance"], indent=2), flush=True)

    sources = {p: suite.file_sha256(ROOT / "rq41" / p) for p in ("suite.py", "lettered.py", "lettered_eval.py")}
    sources.update({"lettered_tasks_hc/" + p.name: suite.file_sha256(p) for p in lettered.task_files()})
    metadata["protocol"]["suite"] = {
        "schema": suite.SCHEMA, "version": revisions["suite"], "tasks": names, "format": "lettered",
        "task_files_author": lettered.AUTHOR, "task_files_folder": "rq41/lettered_tasks_hc",
        "selection": "complete evaluation splits (no limit)", "dataset_commits": revisions["dataset_commits"],
        "revisions_file_sha256": suite.file_sha256(args.revisions), "suite_source_sha256": sources,
        "task_yaml_sha256": task_sources(manager, tasks), "num_fewshot": 0, "batch_size": args.batch_size}
    start = time.time()
    raw = lm_eval.simple_evaluate(model=lm, tasks=list(tasks.values()), num_fewshot=0, limit=None,
                                  batch_size=args.batch_size, log_samples=True, task_manager=manager,
                                  random_seed=args.eval_seed, numpy_random_seed=args.eval_seed,
                                  torch_random_seed=args.eval_seed, fewshot_random_seed=args.eval_seed,
                                  bootstrap_iters=0)
    seconds = time.time() - start
    records = suite.build_records(raw, tasks, layout)
    counts = suite.write_bundle(out, raw, records, {**metadata, "layout": layout, "dataset_loads": calls,
                                                     "evaluation_seconds": seconds})
    summary = {}
    for name in layout:
        rows = [r for r in records if r["task"] == name]
        picks = [r["prediction"]["acc"] for r in rows]
        top = max(set(picks), key=picks.count)
        summary[name] = {"questions": len(rows), "acc": sum(r["metrics"]["acc"] for r in rows) / len(rows),
                         "most_common_letter": "ABCDE"[top], "most_common_share": picks.count(top) / len(picks)}
    suite.write_json(out / "summary.json", {"model": metadata["model"], "synthetic": metadata["synthetic"],
                                           "question_weighted_scores": summary, "saved_counts": counts,
                                           "evaluation_seconds": seconds})
    print(json.dumps(summary, indent=2), flush=True)
    print("[rq41.lettered] wrote verified bundle to {}".format(out), flush=True)


if __name__ == "__main__":
    main()
