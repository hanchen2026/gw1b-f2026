"""Plan or submit 50-question checkpoint evaluations of Team 3's 350M runs.

Run with system Python on a Pegasus login node from the private checkout.
The default prints a plan; --optimizer both --submit sends two jobs to Slurm.

This is the three-task smoke launcher: it selects earlier/later checkpoint pairs
and delegates inference and bootstrap analysis to pair.sbatch on compute nodes.
For Team 3's five-task final-checkpoint scores, use evaluate_team3_350m.sh.
Only Python 3.6 standard-library metadata inspection and Slurm commands run here.
Each submission saves the chosen steps, exact command, job receipt and output path.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


RUN = "/scratch/gw1b-class/teams/team3/runs/team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0"
JOB_NAME = "rq41-350m-smoke"


def inspect_run(run, size=350):
    """Read summary.json and checkpoint metadata without loading model weights.

Require completed training, the expected size range and a final state matching
the summary. Return all candidate steps for matching across optimizers; actual
Orbax restoration remains a stage of the scheduled evaluation.
"""
    # preserve the /scratch alias mounted by the class container; resolving symlinks
    # can expose a login-node /gpfs automount path unavailable inside the GPU job.
    run = Path(os.path.abspath(os.path.expanduser(str(run))))
    summary = json.loads((run / "summary.json").read_text())
    if summary.get("finished") is not True:
        raise ValueError("Training summary must report finished=true")
    lower, upper = {200: (180_000_000, 220_000_000), 350: (300_000_000, 400_000_000)}[size]
    if not lower < summary.get("n_params", 0) < upper:
        raise ValueError("Expected a model in the {}M size range".format(size))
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
            "retained_checkpoints": checkpoints,
            "checkpoint_selection": "oldest retained to final; selected without benchmark scores",
            "restore_status": "parameter restoration will be verified inside the GPU job"}


def match_intervals(plans):
    """Mutate each plan to use the oldest shared step/token pair and shared final.

Matching tokens avoids comparing progress over different training intervals.
Full training-config compatibility still needs review for an optimizer-effect claim.
"""
    if len({p["n_params"] for p in plans}) != 1:
        raise ValueError("Optimizer runs must have matching parameter counts")
    common = set.intersection(*[
        {(c["step"], c["tokens"]) for c in p["retained_checkpoints"]} for p in plans])
    finals = {(p["late"]["step"], p["late"]["tokens"]) for p in plans}
    if len(common) < 2 or len(finals) != 1 or next(iter(finals)) not in common:
        raise ValueError("Need a shared final checkpoint and at least one earlier matching step/token pair")
    early = min(common)
    for plan in plans:
        plan["early"] = {"step": early[0], "tokens": early[1]}
        plan["checkpoint_selection"] = "oldest shared step/token pair to shared final; selected without benchmark scores"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", help="override the run path for a single optimizer")
    ap.add_argument("--optimizer", choices=["adamw", "muon", "both"], default="adamw")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args(argv)
    checkout = Path(__file__).resolve().parents[1]
    try:
        if args.run and args.optimizer == "both":
            raise ValueError("--run is supported for a single optimizer only")
        optimizers = ["adamw", "muon"] if args.optimizer == "both" else [args.optimizer]
        plans = []
        # validate every requested run before submitting any allocation.
        for optimizer in optimizers:
            plan = inspect_run(args.run or RUN.replace("-adamw-", f"-{optimizer}-"))
            plan.update(optimizer=optimizer, tasks=["hellaswag", "arc_easy", "piqa"],
                        questions_per_task=50, gpus=1, gpu_type="v100", wall_time_limit="01:00:00",
                        scope="single-seed exploratory checkpoint comparison")
            plans.append(plan)
        if len(plans) > 1:
            match_intervals(plans)
        print(json.dumps(plans, indent=2), flush=True)
        if not args.submit:
            print("\nTo submit this plan, repeat the command with --submit.")
            return
        # an existing active job with this name indicates a likely duplicate submission.
        user = os.environ["USER"]
        names = [JOB_NAME] + [f"rq41-350m-{o}" for o in optimizers]
        active = subprocess.check_output(
            ["squeue", "--noheader", "--user", user, "--name", ",".join(names), "--format=%i"], universal_newlines=True)
        if active.strip():
            raise ValueError(f"An evaluation with this job name is already active: {active.strip()}")
        base = Path("/scratch/gw1b-class/users") / user
        (base / "jobs").mkdir(parents=True, exist_ok=True)
        (base / "rq41_outputs").mkdir(parents=True, exist_ok=True)
        # keep both selections together so the planned comparison survives a partial submission failure.
        folder = Path(tempfile.mkdtemp(prefix="350m-smoke-", dir=str(base / "rq41_outputs")))
        (folder / "selection.json").write_text(json.dumps(plans, indent=2) + "\n")
        print(f"Batch directory: {folder}", flush=True)
        for plan in plans:
            optimizer = plan["optimizer"]
            command = ["sbatch", "--parsable", "--time=01:00:00", f"--job-name=rq41-350m-{optimizer}",
                       f"--output={base}/jobs/rq41-350m-{optimizer}-%j.out", str(checkout / "rq41/pair.sbatch"),
                       str(checkout), plan["run"], str(plan["early"]["step"]), str(plan["late"]["step"]),
                       str(folder / optimizer), "50"]
            # use quoting and subprocess options available in Pegasus's system Python 3.6.
            (folder / f"{optimizer}-command.txt").write_text(" ".join(shlex.quote(arg) for arg in command) + "\n")
            job = subprocess.check_output(command, universal_newlines=True).strip()
            (folder / f"{optimizer}-job_id.txt").write_text(job + "\n")
            print(f"{optimizer}: submitted job {job}; results {folder / optimizer}", flush=True)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        ap.exit(2, f"submit_350m: {exc}\n")


if __name__ == "__main__":
    main()
