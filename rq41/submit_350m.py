"""Plan or submit a 50-question checkpoint evaluation of Team 3's 350M AdamW run.

Run with system Python on a Pegasus login node from the private checkout.
The default prints a plan; --submit sends one job to Slurm.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


RUN = "/scratch/gw1b-class/teams/team3/runs/team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0"
JOB_NAME = "rq41-350m-smoke"


def inspect_run(run):
    """Select the oldest and final retained metadata-bearing checkpoints."""
    run = Path(run).resolve()
    summary = json.loads((run / "summary.json").read_text())
    if summary.get("finished") is not True:
        raise ValueError("Training summary must report finished=true")
    if not 300_000_000 < summary.get("n_params", 0) < 400_000_000:
        raise ValueError("Expected a model in the 350M size range")
    if not (run / "config.yaml").is_file():
        raise ValueError("Missing saved training configuration")
    checkpoints = []
    for path in (run / "checkpoints").iterdir():
        if not path.is_dir() or not path.name.isdecimal():
            continue
        metadata = path / "meta/metadata"
        if not metadata.is_file():
            continue
        meta = json.loads(metadata.read_text())
        step = int(path.name)
        tokens = meta.get("tokens_seen")
        if meta.get("step") != step or not isinstance(tokens, int) or tokens <= 0:
            raise ValueError(f"Invalid checkpoint metadata: {metadata}")
        checkpoints.append({"step": step, "tokens": tokens})
    checkpoints.sort(key=lambda row: row["step"])
    if len(checkpoints) < 2:
        raise ValueError("Need at least two retained checkpoints with token metadata")
    early, late = checkpoints[0], checkpoints[-1]
    if late["step"] != summary.get("step") or late["tokens"] != summary.get("tokens"):
        raise ValueError("Final retained checkpoint must match the completed training summary")
    if early["tokens"] >= late["tokens"]:
        raise ValueError("Expected increasing training tokens")
    return {"run": str(run), "n_params": summary["n_params"], "early": early, "late": late,
            "checkpoint_selection": "oldest retained to final; selected without benchmark scores",
            "restore_status": "parameter restoration will be verified inside the GPU job"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args(argv)
    checkout = Path(__file__).resolve().parents[1]
    try:
        plan = inspect_run(args.run)
        # this run checks feasibility before committing to a larger 350M evaluation.
        plan.update(tasks=["hellaswag", "arc_easy", "piqa"], questions_per_task=50,
                    gpus=1, gpu_type="v100", wall_time_limit="01:00:00",
                    scope="single-seed exploratory checkpoint comparison")
        print(json.dumps(plan, indent=2), flush=True)
        if not args.submit:
            print("\nTo submit this plan, repeat the command with --submit.")
            return
        # an existing active job with this name indicates a likely duplicate submission.
        user = os.environ["USER"]
        active = subprocess.check_output(
            ["squeue", "--noheader", "--user", user, "--name", JOB_NAME, "--format=%i"], text=True)
        if active.strip():
            raise ValueError(f"An evaluation with this job name is already active: {active.strip()}")
        base = Path("/scratch/gw1b-class/users") / user
        (base / "jobs").mkdir(parents=True, exist_ok=True)
        (base / "rq41_outputs").mkdir(parents=True, exist_ok=True)
        # each submission gets its own plan and a fresh child directory for the pair driver.
        folder = Path(tempfile.mkdtemp(prefix="350m-smoke-", dir=base / "rq41_outputs"))
        (folder / "selection.json").write_text(json.dumps(plan, indent=2) + "\n")
        command = ["sbatch", "--parsable", "--time=01:00:00", f"--job-name={JOB_NAME}",
                   f"--output={base}/jobs/rq41-350m-%j.out", str(checkout / "rq41/pair.sbatch"),
                   str(checkout), plan["run"], str(plan["early"]["step"]), str(plan["late"]["step"]),
                   str(folder / "evaluation"), "50"]
        (folder / "command.txt").write_text(shlex.join(command) + "\n")
        job = subprocess.check_output(command, text=True).strip()
        (folder / "job_id.txt").write_text(job + "\n")
        print(f"Submitted job: {job}\nResults directory: {folder}", flush=True)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        ap.exit(2, f"submit_350m: {exc}\n")


if __name__ == "__main__":
    main()
