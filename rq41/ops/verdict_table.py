"""Build the D8 verdict table from one RQ4.1 final analysis folder (standard library only, python 3.6+).

  python3 rq41/ops/verdict_table.py ANALYSIS_FOLDER [--plan rq41/analysis_plan_v1.json]

Writes ANALYSIS_FOLDER/verdicts.csv and ANALYSIS_FOLDER/verdicts.md (refuses to overwrite): one row
per hypothesis test with the test, statistic, interval, the rule's verdict, the outcome against the
hypothesis as stated in the playbook (pass / fail / inconclusive), and the batch folders holding the
logged runs behind it. The playbook's hypotheses:
  H1  HellaSwag, ARC-Easy, PIQA, LAMBADA and bits per byte separate checkpoints beyond seed noise;
      Winogrande, ARC-Challenge and MMLU do not.
  H2  the scoring format (cloze vs lettered, and length normalization) changes which model ranks best.
  H3  MMLU stays within 2 points of chance (25%) at every sub-1B checkpoint.
"""
import argparse
import csv
import json
import os
import sys

PREDICT_SEPARATES = {"hellaswag", "arc_easy", "piqa", "lambada_openai", "bpb"}
NAMES = {"hellaswag": "HellaSwag", "arc_easy": "ARC-Easy", "piqa": "PIQA", "lambada_openai": "LAMBADA",
         "bpb": "Bits per byte", "winogrande": "Winogrande", "arc_challenge": "ARC-Challenge",
         "mmlu_continuation": "MMLU cloze"}


def batches(results, checkpoints):
    """The batch folders (under rq41_outputs) that hold the logged runs of these checkpoints."""
    found = set()
    for ckpt in checkpoints:
        for path in results["checkpoints"][ckpt]["sources"].values():
            parts = path.rstrip("/").split("/")
            if "rq41_outputs" in parts:
                found.add(parts[parts.index("rq41_outputs") + 1])
    return "; ".join(sorted(found))


def fmt(value, task):
    return "{:.4f}".format(value) if task == "bpb" else "{:+.2f} pts".format(100 * value)


def h1_rows(results):
    rows = []
    for set_name, h1 in results["h1"].items():
        for t in h1["tasks"]:
            task = t["task"]
            weakest = min(t["seeds"], key=lambda s: s["gap_ci95"][0])
            verdict = t["verdict"]
            if task in PREDICT_SEPARATES:
                outcome = "pass" if verdict == "separates" else "fail" if verdict == "does not separate" else "inconclusive"
                predicted = "separates"
            else:
                outcome = "pass" if verdict == "does not separate" else "fail" if verdict == "separates" else "inconclusive"
                predicted = "does not separate"
            ckpts = [s["earlier"] for s in t["seeds"]] + [s["later"] for s in t["seeds"]]
            rows.append({
                "hypothesis": "H1", "set": set_name, "item": NAMES.get(task, task) + " " + t["metric"],
                "test": "paired bootstrap gap per seed vs seed spread (range), max p over 3 seeds, Holm over {}".format(h1["family_size"]),
                "statistic": "Holm p (separates) = {:.4f}; gaps {}".format(
                    t["holm_p_separates"], ", ".join(fmt(s["gap"], task) for s in t["seeds"])),
                "interval": "weakest seed 95% CI [{}, {}]; spread {}".format(
                    fmt(weakest["gap_ci95"][0], task), fmt(weakest["gap_ci95"][1], task), fmt(t["spread_range"], task).lstrip("+")),
                "rule_verdict": verdict, "predicted": predicted, "outcome": outcome,
                "trace": batches(results, ckpts)})
    return rows


def h2_rows(results, plan):
    ladder = ["{}@{}".format(run, step) for sizes in plan["ladder"].values() for _, run, step in sizes]
    rows = []
    for r in results["h2"]:
        if r["status"] != "tested":
            rows.append({"hypothesis": "H2", "set": "ladder finals", "item": r["name"], "test": "not tested",
                         "statistic": "", "interval": "", "rule_verdict": "missing", "predicted": "ranking changes",
                         "outcome": "not tested", "trace": ""})
            continue
        verdict = r["verdict"]
        outcome = "pass" if verdict.startswith("supported") else "fail" if verdict == "not supported" else "inconclusive"
        low, high = r["tau_ci95"]
        rows.append({
            "hypothesis": "H2", "set": "8 ladder finals", "item": r["name"],
            "test": "Kendall tau-b between the two rankings, paired bootstrap; supported needs a reversal significant in both formats; not supported needs tau lower bound >= {}".format(plan["h2_tau_floor"]),
            "statistic": "tau-b = {}; significant reversals {}".format(
                "{:.3f}".format(r["kendall_tau_b"]) if r["kendall_tau_b"] is not None else "undefined (a format ties every model)",
                len(r["reversals"])),
            "interval": "95% CI [{}, {}]".format(*("{:.3f}".format(v) if v is not None else "n/a" for v in (low, high))),
            "rule_verdict": verdict, "predicted": "ranking changes", "outcome": outcome,
            "trace": batches(results, ladder)})
    return rows


def h3_rows(results):
    h3 = results["h3"]
    rows = h3["rows"]
    equivalent = sum(r["equivalent_to_chance"] for r in rows)
    below = sum(r["ci95"][1] < 0.25 for r in rows)
    accs = [r["acc"] for r in rows]
    lows, highs = [r["ci90"][0] for r in rows], [r["ci90"][1] for r in rows]
    return [{
        "hypothesis": "H3", "set": "{} sub-1B checkpoints".format(len(rows)), "item": "MMLU lettered acc",
        "test": "TOST at every checkpoint: 90% CI inside [{:.0f}%, {:.0f}%]".format(100 * h3["margin_interval"][0], 100 * h3["margin_interval"][1]),
        "statistic": "acc {:.2f}% to {:.2f}%; {} of {} equivalent; {} of {} significantly below 25%".format(
            100 * min(accs), 100 * max(accs), equivalent, len(rows), below, len(rows)),
        "interval": "90% CI lower ends {:.2f}% to {:.2f}%, upper ends {:.2f}% to {:.2f}%".format(
            100 * min(lows), 100 * max(lows), 100 * min(highs), 100 * max(highs)),
        "rule_verdict": "every checkpoint equivalent: {}".format("yes" if h3["every_checkpoint_equivalent"] else "no"),
        "predicted": "within 2 points of 25% at every checkpoint",
        "outcome": "pass" if h3["every_checkpoint_equivalent"] else "fail",
        "trace": batches(results, [r["checkpoint"] for r in rows])}]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis")
    ap.add_argument("--plan", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_plan_v1.json"))
    args = ap.parse_args(argv)
    with open(args.plan) as stream:
        plan = json.load(stream)
    with open(os.path.join(args.analysis, "results.json")) as stream:
        results = json.load(stream)
    rows = h1_rows(results) + h2_rows(results, plan) + h3_rows(results)
    csv_path, md_path = os.path.join(args.analysis, "verdicts.csv"), os.path.join(args.analysis, "verdicts.md")
    for path in (csv_path, md_path):
        if os.path.exists(path):
            sys.exit("{} exists; this script never overwrites".format(path))
    with open(csv_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# RQ4.1 verdicts (D8)", "",
             "From `{}`. Outcome = the result against the hypothesis as the playbook states it.".format(os.path.basename(os.path.abspath(args.analysis))),
             "Logged runs: per-question records under `rq41_outputs/<batch>/`; the batches behind each row are in verdicts.csv.", "",
             "| Hypothesis | Set | Item | Statistic | Interval | Rule verdict | Outcome |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append("| {hypothesis} | {set} | {item} | {statistic} | {interval} | {rule_verdict} | **{outcome}** |".format(**r))
    with open(md_path, "w") as stream:
        stream.write("\n".join(lines) + "\n")
    counts = {}
    for r in rows:
        counts.setdefault(r["hypothesis"], {}).setdefault(r["outcome"], 0)
        counts[r["hypothesis"]][r["outcome"]] += 1
    for hypothesis, c in sorted(counts.items()):
        print("{}: {}".format(hypothesis, ", ".join("{} {}".format(v, k) for k, v in sorted(c.items()))))
    print("wrote {} and {}".format(csv_path, md_path))


if __name__ == "__main__":
    main()
