#!/usr/bin/env python3
"""List saved RQ4.1 comparison results in a compact table. Never modifies anything.

Runs with the Pegasus login-node system Python (3.6), standard library only.

usage:
  python3 rq41/ops/list_results.py COMPARISON_JSON [COMPARISON_JSON ...]

One line per result: date written, model run, earlier and later step, questions per task,
and the folder. Works for both the pair-driver and the earlier pilot output layouts.
"""
import json
import os
import sys
import time


def main(paths):
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    rows = []
    for path in paths:
        try:
            with open(path) as stream:
                data = json.load(stream)
            a, b = data.get("model_a") or {}, data.get("model_b") or {}
            counts = {}
            for task in data.get("tasks", []):
                counts[task["task"]] = task["n"]
            run = a.get("run_name") or os.path.basename(str(a.get("run_dir", "?")))
            steps = "{} -> {}".format(a.get("loaded_step"), b.get("loaded_step") if b else "-")
            sizes = ",".join("{}={}".format(k, v) for k, v in sorted(counts.items()))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            run, steps, sizes = "unreadable ({})".format(exc), "", ""
        stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
        rows.append((stamp, run, steps, sizes, os.path.dirname(path)))
    for row in sorted(rows):
        print("{}  {:<46} {:<13} {}\n                  {}".format(*row))
    print("{} result files".format(len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
