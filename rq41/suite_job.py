"""Score one saved checkpoint on the RQ4.1 suite inside one Slurm GPU allocation.

Entry point: rq41/suite.sbatch. Stages, each a separate process with its own log:
  restore  gw1b.rq41_checkpoint: the requested step restores and its token count is recorded
  core3    rq41.full_eval: HellaSwag, ARC-Easy, PIQA on full splits with the unchanged validated
           code and settings (batch 2), so these bundles pair with earlier ones (only with --core3)
  suite    rq41.suite_eval: ARC-Challenge, Winogrande, LAMBADA, MMLU lettered and cloze, full splits
  lettered rq41.lettered_eval: lettered ARC-Easy, ARC-Challenge, PIQA, HellaSwag for H2 (decision
           log d-22); only when asked for in --stages, never part of the default
  bpb      rq41.bpb: bits per byte on the fixed 400 held-out windows
A failed stage is recorded and later stages still run, so one problem does not discard the rest.
complete.json says "complete" only if every requested stage succeeded.

--stages selects stages for a rerun (restore always runs first as the gate), for example
"restore,suite" to redo only the suite tasks for a checkpoint whose other stages already passed.
The suite stage reads datasets only from the local cache (HF_DATASETS_OFFLINE, HF_HUB_OFFLINE):
the pinned commits are cached already, and contacting the Hugging Face API from many jobs at once
hits its rate limit (HTTP 429, seen on November 20). The lettered stage reads the cache the same way.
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

STAGES = ("restore", "core3", "suite", "lettered", "bpb")
DEFAULT_STAGES = "restore,core3,suite,bpb"
OFFLINE = {"HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}


def parse_stages(text, core3):
    """Validate a comma list of stages; restore is mandatory, core3 needs --core3."""
    stages = [s for s in text.split(",") if s]
    if not stages or stages[0] != "restore" or len(set(stages)) != len(stages) or not set(stages) <= set(STAGES):
        raise ValueError("stages must start with restore and use only {}: got {!r}".format(", ".join(STAGES), text))
    if "core3" in stages and not core3:
        stages.remove("core3")
    if core3 and "core3" not in stages:
        raise ValueError("--core3 was given but core3 is not among the requested stages")
    return [s for s in STAGES if s in stages]
from gw1b.rq41_records import file_sha256, reserve_output, write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", required=True, type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--core3", action="store_true", help="also score hellaswag, arc_easy, piqa with the validated code")
    ap.add_argument("--stages", default=DEFAULT_STAGES, help="comma list starting with restore")
    args = ap.parse_args(argv)
    try:
        stages_wanted = parse_stages(args.stages, args.core3)
    except ValueError as exc:
        ap.error(str(exc))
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
               "stages": stages_wanted, "suite_dataset_access": "local cache only (offline)"})

    def execute(module, cli, name, extra_env=None):
        """Run one stage in the class runtime; return True on success."""
        began = time.monotonic()
        env = {**os.environ, **(extra_env or {})}
        with (out / "{}.log".format(name)).open("x") as log:
            code = subprocess.run([sys.executable, "-u", "-m", module, *map(str, cli)],
                                  stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        stages[name] = {"exit_code": code, "seconds": round(time.monotonic() - began, 1)}
        print("{}: exit {} after {:.0f}s".format(name, code, stages[name]["seconds"]), flush=True)
        return code == 0

    stages = {}
    if not execute("gw1b.rq41_checkpoint", ["--run", args.run, "--step", args.step,
                                            "--out", out / "restore.json"], "restore"):
        write_json(out / "complete.json", {"status": "failed", "stages": stages})
        sys.exit("restore failed; no evaluation attempted. see restore.log")
    if "core3" in stages_wanted:
        execute("rq41.full_eval", ["--run", args.run, "--step", args.step, "--tasks", "hellaswag,arc_easy,piqa",
                                   "--num-fewshot", 0, "--batch-size", 2, "--rq41", "--eval-seed", 0,
                                   "--task-revisions", root / "rq41/pilot_revisions.json", "--out", out / "core3"], "core3")
    if "suite" in stages_wanted:
        execute("rq41.suite_eval", ["--run", args.run, "--step", args.step, "--out", out / "suite"], "suite", OFFLINE)
    if "lettered" in stages_wanted:
        execute("rq41.lettered_eval", ["--run", args.run, "--step", args.step, "--out", out / "lettered"], "lettered", OFFLINE)
    if "bpb" in stages_wanted:
        execute("rq41.bpb", ["--run", args.run, "--step", args.step, "--out", out / "bpb"], "bpb")

    hashes = {}
    for name in ("core3/records.jsonl", "core3/manifest.json", "suite/records.jsonl", "suite/manifest.json",
                 "lettered/records.jsonl", "lettered/manifest.json", "bpb/records.jsonl", "bpb/summary.json"):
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
