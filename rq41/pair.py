"""Evaluate two saved versions of one model on the same three benchmark subsets.

Entry point: pair.sbatch starts this module inside an allocated compute node.
Inputs: run directory, earlier/later steps, sample count, and a fresh output path.
Stages: restore both models; repeat the later evaluation; score both checkpoints;
validate question pairing; bootstrap the saved correctness differences.
Outputs: stage logs, restoration reports, four evaluation bundles, repeatability,
comparison.json and a final complete.json marker. The helper never submits jobs.
"""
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
    """Execute the stages in order and stop at the first failed subprocess.

The same limit, template, dataset revision and evaluation seed apply to each main
checkpoint. Accuracy differences therefore pair outcomes for identical questions.
A failed stage leaves its log in the reserved output folder for diagnosis.
"""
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
               "selection": "complete evaluation splits" if args.full_splits else "fixed first N eligible examples; smoke defaults to 50",
               "replicates": 10000, "bootstrap_seed": 0,
               "scope": "individual unadjusted question intervals for one training seed"})

    def execute(module, cli, name):
        """Run one class module in the current runtime and capture its output."""
        # separate logs identify the failing stage; a failed subprocess prevents a completion marker.
        with (out / f"{name}.log").open("x") as log:
            subprocess.run([sys.executable, "-u", "-m", module, *map(str, cli)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    for step in (args.early, args.late):
        # use explicit steps so a concurrently running trainer cannot move the evaluation target.
        execute("gw1b.rq41_checkpoint", ["--run", args.run, "--step", step,
                "--out", out / f"restore-{step}.json"], f"restore-{step}")

    def evaluate(step, name, limit):
        """Write one checkpoint's per-question results to its own new bundle."""
        # fixed templates, seeds, and first-N selection make question-level pairing reproducible.
        module = "rq41.full_eval" if args.full_splits and name in ("early", "late") else "gw1b.lm_eval_adapter"
        execute(module, ["--run", args.run, "--step", step,
                "--tasks", "hellaswag,arc_easy,piqa", "--num-fewshot", 0,
                "--limit", limit, "--batch-size", 2, "--rq41", "--eval-seed", 0,
                "--task-revisions", revisions, "--out", out / name], name)

    # repeat a small sample before the main evaluation to detect numerical instability.
    # these are validation bundles; the comparison uses the separate early/late bundles below.
    for name in ("repeat-a", "repeat-b"):
        evaluate(args.late, name, min(50, args.limit))
    write_json(out / "repeatability.json", check_repeat(out / "repeat-a/records.jsonl", out / "repeat-b/records.jsonl"))
    # the existing analyzer checks IDs, content, prompts, and protocol before bootstrapping B minus A.
    evaluate(args.early, "early", args.limit)
    evaluate(args.late, "late", args.limit)
    execute("gw1b.rq41_analysis", [out / "early/records.jsonl", "--compare", out / "late/records.jsonl",
            "--replicates", 10000, "--seed", 0, "--out", out / "comparison.json"], "analysis")
    # this marker certifies all driver stages returned successfully. Slurm reports allocation time.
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
    ap.add_argument("--full-splits", action="store_true",
                    help="evaluate every example in the three pinned task splits; --limit applies only to repeat checks")
    args = ap.parse_args(argv)
    try:
        run_pair(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        ap.exit(2, f"rq41_pair: {exc}; inspect logs in {args.out}\n")


if __name__ == "__main__":
    main()
