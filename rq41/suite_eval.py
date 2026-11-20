"""Evaluate one checkpoint on the RQ4.1 suite tasks and save a verified per-question bundle.

Real evaluation (inside a Slurm GPU allocation; started by rq41/suite_job.py):
  python -m rq41.suite_eval --run RUN --step STEP --out NEW_DIR
Full-structure dry run (CPU, no model; checks every real question's record layout):
  python -m rq41.suite_eval --fake-lm --out NEW_DIR

Tasks default to arc_challenge, winogrande, lambada_openai, mmlu, mmlu_continuation, scored
zero-shot on complete splits (no --limit), with dataset commits from rq41/suite_v1_revisions.json.
The fake model gives deterministic made-up scores; its bundle proves the parsing and checks run on
the real task data and says nothing about any model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from rq41 import suite

ROOT = Path(__file__).resolve().parents[1]


def fake_lm():
    """A TemplateLM that returns deterministic pseudo-random log-likelihoods without a model."""
    from lm_eval.api.model import TemplateLM

    class FakeLM(TemplateLM):
        def __init__(self):
            super().__init__()

        @property
        def eot_token_id(self):
            return 0

        def tok_encode(self, string, **kwargs):
            return list(string.encode("utf-8"))

        def _loglikelihood_tokens(self, requests, disable_tqdm=False, **kwargs):
            out = []
            for _, context, continuation in requests:
                key = hashlib.sha256(bytes(context[-512:]) + b"|" + bytes(continuation)).digest()
                value = int.from_bytes(key[:4], "big")
                out.append((-(value % 100000) / 1000.0 - 0.001, value % 7 == 0))
            return out

        def loglikelihood_rolling(self, requests, disable_tqdm=False):
            raise NotImplementedError("rolling log-likelihood is not part of the suite")

        def generate_until(self, requests, disable_tqdm=False):
            raise NotImplementedError("generation is not part of the suite")

    return FakeLM()


def task_sources(manager, tasks):
    """Hash each leaf task's YAML file for provenance; a lookup failure is recorded, not fatal."""
    hashes = {}
    for leaf in tasks:
        try:
            hashes[leaf] = suite.file_sha256(manager.task_index[leaf].yaml_path)
        except Exception as exc:  # provenance detail only; scoring checks do not depend on it
            hashes[leaf] = "unavailable: {}".format(type(exc).__name__)
    return hashes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--step", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(suite.SUITE_TASKS))
    ap.add_argument("--revisions", default=str(ROOT / "rq41/suite_v1_revisions.json"))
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
    manager, tasks, layout, calls = suite.prepare(names, revisions["dataset_commits"], revisions["expected_examples"])
    print("suite tasks: {} leaf tasks, {} questions".format(len(tasks), sum(v["examples"] for v in layout.values())), flush=True)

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

    metadata["protocol"]["suite"] = {
        "schema": suite.SCHEMA, "tasks": names, "selection": "complete evaluation splits (no limit)",
        "dataset_commits": revisions["dataset_commits"], "revisions_file_sha256": suite.file_sha256(args.revisions),
        "suite_source_sha256": {p: suite.file_sha256(ROOT / "rq41" / p) for p in ("suite.py", "suite_eval.py")},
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
    for leaf, info in layout.items():
        group = info["group"]
        rows = [r for r in records if r["task"] == leaf]
        entry = summary.setdefault(group, {"questions": 0})
        entry["questions"] += len(rows)
        for metric in rows[0]["metrics"]:
            entry[metric] = entry.get(metric, 0.0) + sum(r["metrics"][metric] for r in rows)
    for group, entry in summary.items():
        for metric in list(entry):
            if metric != "questions":
                entry[metric] = entry[metric] / entry["questions"]
    suite.write_json(out / "summary.json", {"model": metadata["model"], "synthetic": metadata["synthetic"],
                                           "question_weighted_scores": summary, "saved_counts": counts,
                                           "evaluation_seconds": seconds})
    print(json.dumps(summary, indent=2), flush=True)
    print("[rq41.suite] wrote verified bundle to {}".format(out), flush=True)


if __name__ == "__main__":
    main()
