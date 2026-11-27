"""Check that a rerun reproduces an earlier bundle question by question (standard library only, python 3.6+).

  python3 rq41/ops/compare_repro.py ORIGINAL_BUNDLE RERUN_BUNDLE [--tolerance 1e-5]

A bundle is a folder with records.jsonl (core3/, suite/ or lettered/ inside a job folder). Every
question must be present in both, with the same document hash, the same 0/1 result for every
metric, and every answer's log-likelihood within the tolerance (decision log d-13 uses 1e-5).
Prints the task means from both runs and a REPRODUCED or NOT REPRODUCED verdict (exit code 0 or 1).
The verdict uses only the rule above. Detail lines after it describe the size of any log-likelihood
differences: how many answers exceed the tolerance, the largest difference relative to the answer's
own log-likelihood, and the smallest gap between a question's top two answers, which shows whether
differences that size could have changed any raw-score answer.
"""
import argparse
import json
import os
import sys


def load(folder):
    path = os.path.join(folder, "records.jsonl")
    records = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            records[(record["task"], str(record["example_id"]))] = record
    return records


def compare(original, rerun, tolerance):
    a, b = load(original), load(rerun)
    problems, worst, sums = [], 0.0, {}
    detail = {"answers": 0, "over": 0, "worst_relative": 0.0, "smallest_top_gap": None}
    if set(a) != set(b):
        problems.append("question sets differ: {} only in the original, {} only in the rerun".format(
            len(set(a) - set(b)), len(set(b) - set(a))))
    for key in sorted(set(a) & set(b)):
        ra, rb = a[key], b[key]
        if ra["content_hash"] != rb["content_hash"]:
            problems.append("{}: document differs".format(key))
            continue
        if ra["metrics"] != rb["metrics"]:
            problems.append("{}: result differs {} vs {}".format(key, ra["metrics"], rb["metrics"]))
        lla = [c["loglikelihood"] for c in ra.get("candidates", [])]
        llb = [c["loglikelihood"] for c in rb.get("candidates", [])]
        if len(lla) != len(llb):
            problems.append("{}: answer count differs".format(key))
        else:
            for x, y in zip(lla, llb):
                worst = max(worst, abs(x - y))
                detail["answers"] += 1
                detail["over"] += abs(x - y) > tolerance
                if x:
                    detail["worst_relative"] = max(detail["worst_relative"], abs(x - y) / abs(x))
            for lls in (lla, llb):
                if len(lls) > 1:
                    top = sorted(lls, reverse=True)
                    gap = top[0] - top[1]
                    if detail["smallest_top_gap"] is None or gap < detail["smallest_top_gap"]:
                        detail["smallest_top_gap"] = gap
        for metric, value in ra["metrics"].items():
            entry = sums.setdefault((ra.get("group") or ra["task"], metric), [0.0, 0.0, 0])
            entry[0] += value
            entry[1] += rb["metrics"].get(metric, float("nan"))
            entry[2] += 1
    if worst > tolerance:
        problems.append("largest log-likelihood difference {:.2e} exceeds the tolerance {:.0e}".format(worst, tolerance))
    return problems, worst, sums, detail


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original")
    ap.add_argument("rerun")
    ap.add_argument("--tolerance", type=float, default=1e-5)
    args = ap.parse_args(argv)
    problems, worst, sums, detail = compare(args.original, args.rerun, args.tolerance)
    print("original: {}\nrerun:    {}\n".format(args.original, args.rerun))
    print("{:<22} {:<12} {:>8} {:>10} {:>10}".format("task", "metric", "n", "original", "rerun"))
    for (task, metric), (x, y, n) in sorted(sums.items()):
        print("{:<22} {:<12} {:>8} {:>9.4f}% {:>9.4f}%".format(task, metric, n, 100 * x / n, 100 * y / n))
    print("\nlargest answer log-likelihood difference: {:.2e} (tolerance {:.0e})".format(worst, args.tolerance))
    for line in problems[:20]:
        print("  problem: " + line)
    if len(problems) > 20:
        print("  ... and {} more".format(len(problems) - 20))
    print("\n" + ("REPRODUCED" if not problems else "NOT REPRODUCED ({} problems)".format(len(problems))))
    print("\ndetail (describes the differences; the verdict above does not use it):")
    print("  answers compared: {}; above the tolerance: {} ({:.2f}%)".format(
        detail["answers"], detail["over"], 100.0 * detail["over"] / max(1, detail["answers"])))
    print("  largest difference relative to the answer's own log-likelihood: {:.1e}".format(detail["worst_relative"]))
    if detail["smallest_top_gap"] is not None:
        print("  smallest gap between a question's top two answers (raw log-likelihood): {:.2e}".format(
            detail["smallest_top_gap"]))
        print("  a difference smaller than that gap cannot change which raw-score answer is picked: {}".format(
            "yes, every difference is smaller" if worst < detail["smallest_top_gap"] else "no, check those questions"))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
