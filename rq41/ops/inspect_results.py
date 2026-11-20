#!/usr/bin/env python3
"""Read saved RQ4.1 result folders and report what they show. Never modifies anything.

Runs with the Pegasus login-node system Python (3.6), standard library only.

usage:
  python3 rq41/ops/inspect_results.py summary DIR [DIR ...]
      print completion markers and the comparison table for each pair-result folder.
  python3 rq41/ops/inspect_results.py gate-350m SMOKE_BATCH
      exit 0 only if both 350M smoke folders completed with exact repeatability;
      prints "OPTIMIZER RUN EARLY_STEP LATE_STEP" lines for submit_wave1.sh.
  python3 rq41/ops/inspect_results.py verify-full BATCH
      check every full-split pair folder inside BATCH; exit 1 if any check fails.
"""
import hashlib
import json
import os
import sys

# published full split sizes for the three validated tasks; the job verifies the pinned
# revisions itself, so a difference here is a warning to investigate, not proof of an error.
PUBLISHED = {"hellaswag": 10042, "arc_easy": 2376, "piqa": 1838}


def load(path):
    """return parsed json, or None when the file does not exist."""
    if not os.path.isfile(path):
        return None
    with open(path) as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def marker_problems(folder):
    """check the three files every successful pair job writes."""
    problems = []
    complete = load(os.path.join(folder, "complete.json"))
    if complete is None:
        problems.append("complete.json missing (job failed, timed out or is still running)")
    elif complete.get("status") != "complete":
        problems.append("complete.json status is {!r}".format(complete.get("status")))
    else:
        comparison = os.path.join(folder, "comparison.json")
        if not os.path.isfile(comparison):
            problems.append("comparison.json missing")
        elif sha256(comparison) != complete.get("comparison_sha256"):
            problems.append("comparison.json hash differs from complete.json")
    repeat = load(os.path.join(folder, "repeatability.json"))
    if repeat is None:
        problems.append("repeatability.json missing")
    elif repeat.get("predictions_and_metrics") != "exact match" or \
            repeat.get("max_absolute_loglikelihood_difference", 1) > repeat.get("tolerance", 0):
        problems.append("repeatability not exact: {}".format(repeat))
    return problems


def print_comparison(folder):
    data = load(os.path.join(folder, "comparison.json"))
    if data is None:
        print("  no comparison.json")
        return
    a, b = data["model_a"], data["model_b"]
    print("  {}  step {} ({:,} tokens) -> step {} ({:,} tokens)  params {:,}".format(
        a["run_name"], a["loaded_step"], a["training_tokens"], b["loaded_step"],
        b["training_tokens"], a["n_params"]))
    for task in data["tasks"]:
        diff = task["difference_b_minus_a"]
        print("  {:<10} {:<13} n={:<6} {:5.1f}% -> {:5.1f}%  change {:+5.1f} pp [{:+5.1f}, {:+5.1f}]".format(
            task["task"], task["metric"], task["n"], 100 * task["score_a"]["estimate"],
            100 * task["score_b"]["estimate"], 100 * diff["estimate"],
            100 * diff["ci95"][0], 100 * diff["ci95"][1]))


def summary(folders):
    for folder in folders:
        print("== {}".format(folder))
        problems = marker_problems(folder)
        print("  markers: " + ("ok" if not problems else "; ".join(problems)))
        print_comparison(folder)
    return 0


def gate_350m(batch):
    """validate the corrected 350M smoke batch before any 350M full-split submission."""
    selection = load(os.path.join(batch, "selection.json"))
    if selection is None:
        print("gate-350m: no selection.json in {}".format(batch), file=sys.stderr)
        return 1
    plans = {plan["optimizer"]: plan for plan in selection}
    failed = False
    lines = []
    for optimizer in ("adamw", "muon"):
        plan = plans.get(optimizer)
        if plan is None:
            print("gate-350m: {} missing from selection.json".format(optimizer), file=sys.stderr)
            failed = True
            continue
        problems = marker_problems(os.path.join(batch, optimizer))
        if problems:
            print("gate-350m: {}: {}".format(optimizer, "; ".join(problems)), file=sys.stderr)
            failed = True
        lines.append("{} {} {} {}".format(optimizer, plan["run"], plan["early"]["step"], plan["late"]["step"]))
    if failed:
        return 1
    print("\n".join(lines))
    return 0


def verify_full(batch):
    """every check that defines success for one full-split pair job."""
    folders = sorted(os.path.join(batch, name) for name in os.listdir(batch)
                     if os.path.isfile(os.path.join(batch, name, "plan.json")))
    if not folders:
        print("verify-full: no result folders with plan.json in {} yet".format(batch))
        return 1
    failures = 0
    for folder in folders:
        print("== {}".format(folder))
        problems = marker_problems(folder)
        plan = load(os.path.join(folder, "plan.json"))
        if not plan.get("full_splits"):
            problems.append("plan.json does not record --full-splits")
        expected = None
        for stage in ("early", "late"):
            record = load(os.path.join(folder, stage, "full_split.json"))
            if record is None:
                problems.append("{}/full_split.json missing".format(stage))
                continue
            if record["saved_counts"] != record["expected_counts"]:
                problems.append("{} saved {} but expected {}".format(
                    stage, record["saved_counts"], record["expected_counts"]))
            if expected is not None and record["expected_counts"] != expected:
                problems.append("early and late expected counts differ")
            expected = record["expected_counts"]
            print("  {} counts: {}".format(stage, record["saved_counts"]))
        for step in (plan.get("early"), plan.get("late")):
            restore = load(os.path.join(folder, "restore-{}.json".format(step)))
            if restore is None or restore.get("parameter_restore_verified") is not True:
                problems.append("restore-{}.json missing or unverified".format(step))
            elif restore.get("loaded_step") != step:
                problems.append("restore-{}.json loaded step {}".format(step, restore.get("loaded_step")))
        if expected:
            if expected != PUBLISHED:
                print("  WARNING: pinned split sizes {} differ from published {}; report this before analysis".format(
                    expected, PUBLISHED))
            comparison = load(os.path.join(folder, "comparison.json"))
            if comparison is not None:
                wrong = [t["task"] for t in comparison["tasks"] if t["n"] != expected.get(t["task"])]
                if wrong:
                    problems.append("comparison n differs from full counts for {}".format(sorted(set(wrong))))
        print("  result: " + ("PASS" if not problems else "FAIL: " + "; ".join(problems)))
        print_comparison(folder)
        failures += bool(problems)
    print("\n{} of {} folders passed".format(len(folders) - failures, len(folders)))
    return 1 if failures else 0


def main(argv):
    if len(argv) < 3 or argv[1] not in ("summary", "gate-350m", "verify-full"):
        print(__doc__, file=sys.stderr)
        return 2
    if argv[1] == "summary":
        return summary(argv[2:])
    if argv[1] == "gate-350m":
        return gate_350m(argv[2])
    return verify_full(argv[2])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
