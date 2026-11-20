"""Evaluate all examples in the three pinned RQ4.1 task splits on a compute node.

The existing adapter requires a positive integer limit. This wrapper discovers
actual split lengths, uses their maximum as that limit, and verifies saved counts.
It preserves the adapter's validated records and provenance without changing it.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path


def verify_counts(records, expected):
    """Reject incomplete output before declaring a full-split evaluation complete."""
    counts = Counter()
    with Path(records).open() as stream:
        for line in stream:
            counts[json.loads(line)["task"]] += 1
    if dict(counts) != expected:
        raise ValueError("Full-split counts differ: expected {}, saved {}".format(expected, dict(counts)))
    return dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", required=True, type=int)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--num-fewshot", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--task-revisions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rq41", action="store_true", required=True)
    ap.add_argument("--limit", type=int, help="driver compatibility; full split lengths determine the actual limit")
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        ap.error("Submit rq41/full.sbatch through Slurm")
    from gw1b.rq41_evaluation import prepare_tasks
    from gw1b.rq41_records import write_json
    from gw1b.lm_eval_adapter import run

    revisions = json.loads(Path(args.task_revisions).read_text())
    names = args.tasks.split(",")
    # task loading inspects the pinned datasets inside the allocation, before model inference.
    _, tasks = prepare_tasks(names, 1, args.num_fewshot, args.batch_size, args.eval_seed, revisions)
    counts = {name: len(task.eval_docs) for name, task in tasks.items()}
    if any(count < 1 for count in counts.values()):
        raise ValueError("Every evaluation split must contain examples")
    # the harness clips each task to its own split length, so this cap includes every example.
    limit = max(counts.values())
    print("Full-split expected counts: {}".format(counts), flush=True)
    run(args.run, names, args.step, limit, args.batch_size, args.num_fewshot,
        args.out, rq41=True, eval_seed=args.eval_seed, task_revisions=revisions)
    actual = verify_counts(Path(args.out) / "records.jsonl", counts)
    write_json(Path(args.out) / "full_split.json",
               {"selection": "all evaluation examples", "expected_counts": counts,
                "saved_counts": actual, "adapter_limit": limit})


if __name__ == "__main__":
    main()
