"""Run a fixed three-task checkpoint pair inside a user-submitted Slurm allocation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gw1b.rq41_records import file_sha256, reserve_output, write_json
from gw1b.rq41_pilot import check_repeat, verify_checkout


def run_pair(args):
    """Restore both checkpoints, check repeated inference, and save a paired comparison."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Submit rq41/pair.sbatch through Slurm")
    if not 0 <= args.early < args.late or args.limit < 1:
        raise ValueError("Require 0 <= early < late and a positive limit")
    if not Path(args.run).is_absolute() or not Path(args.out).is_absolute():
        raise ValueError("Use absolute run/output paths")
    root = verify_checkout(args.checkout)
    out = reserve_output(args.out)
    start = time.monotonic()
    revisions = root / "rq41/pilot_revisions.json"
    # record the chosen steps, sample count, and immutable dataset revisions before inference.
    write_json(out / "plan.json", {**vars(args), "tasks": ["hellaswag", "arc_easy", "piqa"],
               "dataset_revisions": json.loads(revisions.read_text()),
               "config_sha256": file_sha256(Path(args.run) / "config.yaml"),
               "slurm_job_id": os.environ["SLURM_JOB_ID"],
               "selection": "fixed first N eligible examples; smoke defaults to 50",
               "replicates": 10000, "bootstrap_seed": 0,
               "scope": "individual unadjusted question intervals for one training seed"})

    def execute(module, cli, name):
        # separate logs identify the failing stage; a failed subprocess prevents a completion marker.
        with (out / f"{name}.log").open("x") as log:
            subprocess.run([sys.executable, "-u", "-m", module, *map(str, cli)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    for step in (args.early, args.late):
        # use explicit steps so a concurrently running trainer cannot move the evaluation target.
        execute("gw1b.rq41_checkpoint", ["--run", args.run, "--step", step,
                "--out", out / f"restore-{step}.json"], f"restore-{step}")

    def evaluate(step, name, limit):
        # fixed templates, seeds, and first-N selection make question-level pairing reproducible.
        execute("gw1b.lm_eval_adapter", ["--run", args.run, "--step", step,
                "--tasks", "hellaswag,arc_easy,piqa", "--num-fewshot", 0,
                "--limit", limit, "--batch-size", 2, "--rq41", "--eval-seed", 0,
                "--task-revisions", revisions, "--out", out / name], name)

    for name in ("repeat-a", "repeat-b"):
        evaluate(args.late, name, min(50, args.limit))
    write_json(out / "repeatability.json", check_repeat(out / "repeat-a/records.jsonl", out / "repeat-b/records.jsonl"))
    # the existing analyzer checks IDs, content, prompts, and protocol before bootstrapping B minus A.
    evaluate(args.early, "early", args.limit)
    evaluate(args.late, "late", args.limit)
    execute("gw1b.rq41_analysis", [out / "early/records.jsonl", "--compare", out / "late/records.jsonl",
            "--replicates", 10000, "--seed", 0, "--out", out / "comparison.json"], "analysis")
    write_json(out / "complete.json", {"status": "complete", "driver_seconds": time.monotonic() - start,
               "comparison_sha256": file_sha256(out / "comparison.json"),
               "allocation_cost_source": "retrieve final Slurm ElapsedRaw and AllocTRES with sacct"})
    print(f"Complete: {out / 'comparison.json'}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--early", required=True, type=int)
    ap.add_argument("--late", required=True, type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args(argv)
    try:
        run_pair(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        ap.exit(2, f"rq41_pair: {exc}; inspect logs in {args.out}\n")


if __name__ == "__main__":
    main()
