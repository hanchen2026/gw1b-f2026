"""Preview or submit full-split checkpoint comparisons for 200M and 350M models.

Run from the private checkout with Pegasus system Python (3.6 or later).
Only metadata inspection and Slurm submission run on the login node. Four GPU
jobs evaluate the three supported tasks, with question records and paired CIs.
The 350M jobs require successful completion of the specified validation jobs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from rq41.submit_350m import inspect_run, match_intervals


def make_plans(root, sizes, after_350m):
    """Validate all selected model pairs before allowing any submission."""
    plans = []
    for size in sizes:
        experiment, tokens = {200: ("e5", "2B"), 350: ("e8", "3.5B")}[size]
        pair = []
        for index, optimizer in enumerate(("adamw", "muon")):
            run = root / "team3-{}-{}-lr4.8e-3-wd0.1-tok{}-s0".format(experiment, optimizer, tokens)
            plan = inspect_run(run, size=size)
            plan.update(size=size, optimizer=optimizer,
                        job_name="rq41-full-{}m-{}".format(size, optimizer),
                        dependency=after_350m[index] if size == 350 else None,
                        selection="full evaluation splits", tasks=["hellaswag", "arc_easy", "piqa"],
                        gpus=1, gpu_type="v100", wall_time="04:00:00", host_memory="32G",
                        analysis="within-run paired checkpoint change; individual unadjusted 95% intervals")
            pair.append(plan)
        match_intervals(pair)
        plans.extend(pair)
    return plans


def submission_command(plan, checkout, batch, jobs):
    """Pass public mount paths directly to Slurm, retaining per-job dependencies."""
    label = "{}m-{}".format(plan["size"], plan["optimizer"])
    command = ["sbatch", "--parsable", "--job-name=" + plan["job_name"],
               "--output={}/{}-%j.out".format(jobs, plan["job_name"])]
    if plan["dependency"]:
        command += ["--dependency=afterok:" + plan["dependency"], "--kill-on-invalid-dep=yes"]
    return command + [str(checkout / "rq41/full.sbatch"), str(checkout), plan["run"],
                      str(plan["early"]["step"]), str(plan["late"]["step"]), str(batch / label)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", choices=["200", "350", "both"], default="both")
    ap.add_argument("--after-350m", nargs=2, metavar=("ADAMW_JOB", "MUON_JOB"),
                    help="successful validation jobs required before each 350M full evaluation")
    ap.add_argument("--run-root", default="/scratch/gw1b-class/teams/team3/runs")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args(argv)
    sizes = [200, 350] if args.sizes == "both" else [int(args.sizes)]
    if 350 in sizes and (not args.after_350m or any(not x.isdecimal() for x in args.after_350m)):
        ap.error("350M requires --after-350m ADAMW_JOB MUON_JOB with numeric Slurm IDs")
    try:
        # PWD preserves /scratch even when the login node's physical directory is /gpfs.
        checkout = Path(os.environ.get("PWD", os.getcwd()))
        if not checkout.is_absolute() or not os.path.samefile(checkout, Path(__file__).parent.parent):
            raise ValueError("Run from the private repository root using cd /scratch/.../rq41-hc")
        for name in ("full.sbatch", "full_eval.py", "pair.py", "pilot_revisions.json"):
            if not (checkout / "rq41" / name).is_file():
                raise ValueError("Missing rq41/{}; transfer the evaluation files first".format(name))
        root = Path(args.run_root)
        if not root.is_absolute():
            raise ValueError("Use an absolute --run-root path")
        plans = make_plans(root, sizes, args.after_350m)
        print(json.dumps(plans, indent=2), flush=True)
        base = Path("/scratch/gw1b-class/users") / os.environ["USER"]
        jobs = base / "jobs"
        if not args.submit:
            for plan in plans:
                print(" ".join(shlex.quote(x) for x in submission_command(
                    plan, checkout, base / "rq41_outputs/FULL_BATCH_CREATED_ON_SUBMIT", jobs)))
            print("Preview only. Add --submit to queue these full-split jobs.")
            return
        names = ",".join(p["job_name"] for p in plans)
        active = subprocess.check_output(["squeue", "--noheader", "--user", os.environ["USER"],
                                          "--name", names, "--format=%i"], universal_newlines=True)
        if active.strip():
            raise ValueError("Full evaluations already active: " + active.strip())
        jobs.mkdir(parents=True, exist_ok=True)
        (base / "rq41_outputs").mkdir(parents=True, exist_ok=True)
        batch = Path(tempfile.mkdtemp(prefix="full-pairs-", dir=str(base / "rq41_outputs")))
        sources = {name: hashlib.sha256((checkout / "rq41" / name).read_bytes()).hexdigest()
                   for name in ("submit_full.py", "submit_350m.py", "full_eval.py", "full.sbatch", "pair.py", "pilot_revisions.json")}
        (batch / "selection.json").write_text(json.dumps({"plans": plans, "source_sha256": sources}, indent=2) + "\n")
        print("Batch directory: {}".format(batch), flush=True)
        for plan in plans:
            label = "{}m-{}".format(plan["size"], plan["optimizer"])
            command = submission_command(plan, checkout, batch, jobs)
            (batch / (label + "-command.txt")).write_text(" ".join(shlex.quote(x) for x in command) + "\n")
            job = subprocess.check_output(command, universal_newlines=True).strip()
            (batch / (label + "-job_id.txt")).write_text(job + "\n")
            print("{}: submitted {}; results {}".format(label, job, batch / label), flush=True)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        ap.exit(2, "submit_full: {}; preserve any printed job IDs before retrying\n".format(exc))


if __name__ == "__main__":
    main()
