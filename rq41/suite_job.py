"""Score one saved checkpoint on the RQ4.1 suite inside one Slurm GPU allocation.

Entry point: rq41/suite.sbatch. Stages, each a separate process with its own log:
  restore  gw1b.rq41_checkpoint: the requested step restores and its token count is recorded
  core3    rq41.full_eval: HellaSwag, ARC-Easy, PIQA on full splits with the unchanged validated
           code and settings (batch 2), so these bundles pair with earlier ones (only with --core3)
  suite    rq41.suite_eval: ARC-Challenge, Winogrande, LAMBADA, MMLU lettered and cloze, full splits
  bpb      rq41.bpb: bits per byte on the fixed 400 held-out windows
A failed stage is recorded and later stages still run, so one problem does not discard the rest.
complete.json says "complete" only if every stage succeeded.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gw1b.rq41_pilot import verify_checkout
from gw1b.rq41_records import file_sha256, reserve_output, write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", required=True, type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--core3", action="store_true", help="also score hellaswag, arc_easy, piqa with the validated code")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        ap.error("submit rq41/suite.sbatch through Slurm")
    if not Path(args.run).is_absolute() or not Path(args.out).is_absolute():
        ap.error("use absolute run and output paths")
    root = verify_checkout(args.checkout)
    out = reserve_output(args.out)
    start = time.monotonic()
    write_json(out / "plan.json", {**vars(args), "slurm_job_id": os.environ["SLURM_JOB_ID"],
               "config_sha256": file_sha256(Path(args.run) / "config.yaml"),
               "suite_revisions": json.loads((root / "rq41/suite_v1_revisions.json").read_text()),
               "core3_revisions": json.loads((root / "rq41/pilot_revisions.json").read_text()),
               "stages": ["restore"] + (["core3"] if args.core3 else []) + ["suite", "bpb"]})

    def execute(module, cli, name):
        """Run one stage in the class runtime; return True on success."""
        began = time.monotonic()
        with (out / "{}.log".format(name)).open("x") as log:
            code = subprocess.run([sys.executable, "-u", "-m", module, *map(str, cli)],
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        stages[name] = {"exit_code": code, "seconds": round(time.monotonic() - began, 1)}
        print("{}: exit {} after {:.0f}s".format(name, code, stages[name]["seconds"]), flush=True)
        return code == 0

    stages = {}
    if not execute("gw1b.rq41_checkpoint", ["--run", args.run, "--step", args.step,
                                            "--out", out / "restore.json"], "restore"):
        write_json(out / "complete.json", {"status": "failed", "stages": stages})
        sys.exit("restore failed; no evaluation attempted. see restore.log")
    if args.core3:
        execute("rq41.full_eval", ["--run", args.run, "--step", args.step, "--tasks", "hellaswag,arc_easy,piqa",
                                   "--num-fewshot", 0, "--batch-size", 2, "--rq41", "--eval-seed", 0,
                                   "--task-revisions", root / "rq41/pilot_revisions.json", "--out", out / "core3"], "core3")
    execute("rq41.suite_eval", ["--run", args.run, "--step", args.step, "--out", out / "suite"], "suite")
    execute("rq41.bpb", ["--run", args.run, "--step", args.step, "--out", out / "bpb"], "bpb")

    hashes = {}
    for name in ("core3/records.jsonl", "core3/manifest.json", "suite/records.jsonl", "suite/manifest.json",
                 "bpb/records.jsonl", "bpb/summary.json"):
        if (out / name).is_file():
            hashes[name] = file_sha256(out / name)
    ok = all(stage["exit_code"] == 0 for stage in stages.values())
    write_json(out / "complete.json", {"status": "complete" if ok else "partial", "stages": stages,
                                       "sha256": hashes, "driver_seconds": round(time.monotonic() - start, 1),
                                       "allocation_cost_source": "retrieve final Slurm ElapsedRaw and AllocTRES with sacct"})
    if not ok:
        sys.exit("one or more stages failed; see their logs in {}".format(out))
    print("complete: {}".format(out), flush=True)


if __name__ == "__main__":
    main()
