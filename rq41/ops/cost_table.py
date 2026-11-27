"""RQ4.1 cost ledger (playbook D6/D7): GPU-hours of every evaluation job, and tokens and FLOPs per checkpoint.

Run on a Pegasus login node from the checkout root (standard library only, python 3.6+):
  python3 rq41/ops/cost_table.py [--usd-per-gpu-hour RATE]

Reads every submission receipt (<batch>/<label>-job_id.txt) under rq41_outputs, asks Slurm's sacct
for each job's state, elapsed time and allocated GPUs, and reads each job's saved manifests for the
checkpoints it scored. Writes a new folder rq41_logs/cost-<time>/ with:
  jobs.csv          one row per Slurm job: batch, label, state, GPU type and count, GPU-hours
  checkpoints.csv   one row per checkpoint: parameters, training tokens, training FLOPs (6 N D),
                    and the evaluation GPU-hours attributed to it (a job's hours split evenly
                    across the checkpoints it scored)
  summary.md        totals per batch and overall, failed jobs included (they used GPUs too)
Nothing is submitted or changed. Dollars are filled in only when --usd-per-gpu-hour is given.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

FIELDS = ("JobID", "JobName", "State", "ElapsedRaw", "AllocTRES", "Start", "End")


def run_sacct(job_ids):
    """Rows from sacct for the given job ids (allocation lines only)."""
    rows = []
    for start in range(0, len(job_ids), 200):
        chunk = job_ids[start:start + 200]
        text = subprocess.check_output(["sacct", "-j", ",".join(chunk), "-X", "-n", "-P",
                                        "-o", ",".join(FIELDS)], universal_newlines=True)
        for line in text.splitlines():
            parts = line.split("|")
            if len(parts) == len(FIELDS):
                rows.append(dict(zip(FIELDS, parts)))
    return rows


def gpus(tres):
    """(count, type) from an AllocTRES string such as 'cpu=2,gres/gpu:v100=1,gres/gpu=1,mem=32G'."""
    count, kind = 0, None
    for item in tres.split(","):
        key, _, value = item.partition("=")
        if key == "gres/gpu":
            count = int(value or 0)
        elif key.startswith("gres/gpu:"):
            kind = key.split(":", 1)[1]
            count = count or int(value or 0)
    return count, kind


def receipts(outputs):
    """(batch, label, job id, job folder) for every receipt under the outputs folder."""
    found = []
    for batch in sorted(os.listdir(outputs)):
        folder = os.path.join(outputs, batch)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.endswith("-job_id.txt"):
                label = name[:-len("-job_id.txt")]
                with open(os.path.join(folder, name)) as stream:
                    job = stream.read().strip()
                if re.match(r"^\d+$", job):
                    found.append((batch, label, job, os.path.join(folder, label)))
    return found


def checkpoints_in(folder):
    """Checkpoints a job scored, from the manifests and summaries it saved (any depth up to 2)."""
    seen = {}
    if not os.path.isdir(folder):
        return seen
    for root, dirs, files in os.walk(folder):
        if root[len(folder):].count(os.sep) >= 2:
            dirs[:] = []
        for name in ("manifest.json", "summary.json"):
            if name not in files:
                continue
            try:
                with open(os.path.join(root, name)) as stream:
                    model = json.load(stream).get("model") or {}
            except (ValueError, OSError):
                continue
            if model.get("run_name") and model.get("loaded_step") is not None:
                key = "{}@{}".format(model["run_name"], model["loaded_step"])
                seen[key] = {"n_params": model.get("n_params"), "tokens": model.get("training_tokens")}
    return seen


def planned_checkpoint(folder):
    """The checkpoint a suite job was asked to score, when it saved no manifest (for example it failed)."""
    try:
        with open(os.path.join(folder, "plan.json")) as stream:
            plan = json.load(stream)
        return "{}@{}".format(os.path.basename(plan["run"].rstrip("/")), plan["step"])
    except (OSError, ValueError, KeyError):
        return None


def build(outputs, rate=None, sacct=run_sacct):
    found = receipts(outputs)
    if not found:
        raise SystemExit("no job receipts found under {}".format(outputs))
    accounting = {row["JobID"]: row for row in sacct([job for _, _, job, _ in found])}
    jobs, checkpoints = [], {}
    for batch, label, job, folder in found:
        row = accounting.get(job)
        state = row["State"].split()[0] if row else "UNKNOWN (not in sacct)"
        seconds = int(row["ElapsedRaw"]) if row and row["ElapsedRaw"].isdigit() else 0
        count, kind = gpus(row["AllocTRES"]) if row else (0, None)
        gpu_hours = count * seconds / 3600.0
        scored = checkpoints_in(folder)
        if not scored:
            planned = planned_checkpoint(folder)
            if planned:
                scored = {planned: {"n_params": None, "tokens": None}}
        jobs.append({"batch": batch, "label": label, "job_id": job, "state": state, "gpu_type": kind or "",
                     "gpus": count, "elapsed_hours": round(seconds / 3600.0, 4), "gpu_hours": round(gpu_hours, 4),
                     "usd": round(gpu_hours * rate, 2) if rate is not None else "",
                     "checkpoints": ";".join(sorted(scored))})
        for key, info in scored.items():
            entry = checkpoints.setdefault(key, {"checkpoint": key, "n_params": None, "training_tokens": None,
                                                 "eval_gpu_hours": 0.0, "jobs": 0})
            entry["n_params"] = entry["n_params"] or info["n_params"]
            entry["training_tokens"] = entry["training_tokens"] or info["tokens"]
            entry["eval_gpu_hours"] += gpu_hours / max(1, len(scored))
            entry["jobs"] += 1
    rows = []
    for key in sorted(checkpoints):
        entry = checkpoints[key]
        n, d = entry["n_params"], entry["training_tokens"]
        entry["training_flops_6nd"] = "{:.3e}".format(6.0 * n * d) if n and d else ""
        entry["eval_gpu_hours"] = round(entry["eval_gpu_hours"], 4)
        entry["eval_usd"] = round(entry["eval_gpu_hours"] * rate, 2) if rate is not None else ""
        rows.append(entry)
    return jobs, rows


def summary(jobs, checkpoints, outputs, rate, budget):
    total = sum(j["gpu_hours"] for j in jobs)
    lost = sum(j["gpu_hours"] for j in jobs if j["state"] != "COMPLETED")
    running = [j for j in jobs if j["state"] in ("RUNNING", "PENDING")]
    kinds = sorted({j["gpu_type"] for j in jobs if j["gpu_type"]})
    lines = ["# RQ4.1 evaluation cost ledger", "",
             "Generated {} from `{}` with Slurm sacct (allocation elapsed time x allocated GPUs).".format(
                 time.strftime("%Y-%m-%d %H:%M"), outputs), "",
             "- Jobs: {} ({} still running or pending, counted so far)".format(len(jobs), len(running)),
             "- GPU-hours, all jobs: **{:.1f}** on {}".format(total, ", ".join(kinds) or "unknown GPUs"),
             "- GPU-hours in jobs Slurm does not mark completed (failed, cancelled, timed out, still running): {:.1f}. "
             "Stages that succeeded inside such jobs were kept, so this is not all wasted.".format(lost),
             "- Playbook evaluation budget: about {} A100-hours. These are {} hours; an A100 is faster, so the "
             "A100-equivalent use is lower than this total.".format(budget, "/".join(kinds) or "GPU"),
             "- Dollars: {}".format("{:.2f} at {} per GPU-hour".format(total * rate, rate) if rate is not None
                                    else "not computed (pass --usd-per-gpu-hour RATE)"), "",
             "## By batch", "", "| Batch | Jobs | Completed | GPU-hours |", "| --- | --- | --- | --- |"]
    batches = {}
    for j in jobs:
        b = batches.setdefault(j["batch"], [0, 0, 0.0])
        b[0] += 1
        b[1] += j["state"] == "COMPLETED"
        b[2] += j["gpu_hours"]
    for name, (count, done, hours) in sorted(batches.items()):
        lines.append("| {} | {} | {} | {:.1f} |".format(name, count, done, hours))
    lines += ["", "## Training compute of the scored checkpoints", "",
              "Training FLOPs use the standard 6 x parameters x training tokens approximation.", "",
              "| Checkpoint | Parameters | Training tokens | Training FLOPs | Evaluation GPU-hours |",
              "| --- | --- | --- | --- | --- |"]
    for c in checkpoints:
        lines.append("| {} | {} | {} | {} | {:.2f} |".format(
            c["checkpoint"], "{:,}".format(c["n_params"]) if c["n_params"] else "?",
            "{:,}".format(c["training_tokens"]) if c["training_tokens"] else "?",
            c["training_flops_6nd"] or "?", c["eval_gpu_hours"]))
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None, sacct=run_sacct):
    user = os.environ.get("USER", "")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="/scratch/gw1b-class/users/{}/rq41_outputs".format(user))
    ap.add_argument("--out", help="new folder (default: rq41_logs/cost-<time> next to the outputs folder)")
    ap.add_argument("--usd-per-gpu-hour", type=float, help="optional notional price for the dollar column")
    ap.add_argument("--budget-a100-hours", type=float, default=40.0)
    args = ap.parse_args(argv)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.outputs)), "rq41_logs",
                                   "cost-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out)
    jobs, checkpoints = build(args.outputs, args.usd_per_gpu_hour, sacct)
    write_csv(os.path.join(out, "jobs.csv"), jobs)
    if checkpoints:
        write_csv(os.path.join(out, "checkpoints.csv"), checkpoints)
    report = summary(jobs, checkpoints, args.outputs, args.usd_per_gpu_hour, args.budget_a100_hours)
    with open(os.path.join(out, "summary.md"), "w") as stream:
        stream.write(report)
    sys.stdout.write(report)
    print("\nwrote {}".format(out))


if __name__ == "__main__":
    main()
