"""Independent check of one RQ4.1 final analysis folder (standard library only, python 3.6+).

  python3 rq41/ops/verify_analysis.py ANALYSIS_FOLDER [--plan rq41/analysis_plan_v1.json]

Shares no code with rq41/final_analysis.py. From scores.csv (point scores per checkpoint) and the
plan it recomputes, and compares with results.json:
  coverage      every checkpoint the plan names has every planned task, on the full split sizes
  h1            later and earlier scores, seed spread (range and SD), per-seed point gaps, the Holm
                adjustment across the family, and that each verdict follows the stated rule
  ladder        point scores, Holm across steps, and the monotone flag
  optimizers    Muon minus AdamW points and the Holm adjustment across all comparisons
  h2            Kendall tau-b point values from the 8 models' scores, and the verdict rule
  h3            accuracy, and that each equivalence and difference flag follows its interval
  snr           signal (range over mean of the ladder finals) and noise (mean relative SD of each
                run's last three checkpoints)
It also lists comparisons that clear the seed spread in every seed before multiplicity correction
but not after it (borderline cases worth a sentence in the report).
The bootstrap draws themselves are not re-run here; their intervals are taken from results.json.
Prints PASS or FAIL per check and exits 1 on any FAIL.
"""
import argparse
import csv
import json
import math
import os
import sys

TOL = 1e-9
FULL = {"hellaswag": 10042, "arc_easy": 2376, "piqa": 1838, "arc_challenge": 1172, "winogrande": 1267,
        "lambada_openai": 5153, "mmlu": 14042, "mmlu_continuation": 14042, "bpb": 400,
        "rq41_hc_arc_easy_lettered": 2376, "rq41_hc_arc_challenge_lettered": 1172,
        "rq41_hc_piqa_lettered": 1838, "rq41_hc_hellaswag_lettered": 10042}


class Report:
    def __init__(self):
        self.failures, self.notes = [], []

    def check(self, name, ok, detail=""):
        print("{:<5} {}{}".format("PASS" if ok else "FAIL", name, " : " + detail if detail and not ok else ""))
        if not ok:
            self.failures.append(name)

    def note(self, text):
        self.notes.append(text)


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    out, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[i])
        out[i] = min(1.0, running)
    return out


def tau_b(x, y):
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denominator if denominator else None


def sd(values):
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def load(folder):
    scores, sizes = {}, {}
    with open(os.path.join(folder, "scores.csv"), newline="") as stream:
        for row in csv.DictReader(stream):
            key = ("{}@{}".format(row["run"], row["step"]), row["task"], row["metric"])
            scores[key] = float(row["estimate"])
            sizes[key] = int(row["n"])
    with open(os.path.join(folder, "results.json")) as stream:
        results = json.load(stream)
    return scores, sizes, results


def metric_key(task, metric):
    return "bits_per_byte" if task == "bpb" else metric


def check_coverage(report, plan, scores, sizes):
    wanted = set()
    for spec in plan["seed_sets"].values():
        for run in spec["runs"]:
            wanted.add("{}@{}".format(run, spec["later"]))
        for run in spec.get("earlier_runs", spec["runs"]):
            wanted.add("{}@{}".format(run, spec["earlier"]))
    for sizes_list in plan["ladder"].values():
        for _, run, step in sizes_list:
            wanted.add("{}@{}".format(run, step))
    missing = [(c, m["task"]) for c in sorted(wanted) for m in plan["h1_family"]
               if (c, m["task"], metric_key(m["task"], m["metric"])) not in scores]
    report.check("coverage: every planned checkpoint has every H1 measure ({} checkpoints)".format(len(wanted)),
                 not missing, "missing {}".format(missing[:5]))
    wrong = [(k, n) for k, n in sizes.items() if k[1] in FULL and n != FULL[k[1]]]
    report.check("coverage: every score uses the full split ({} rows)".format(len(sizes)), not wrong,
                 "short {}".format(wrong[:5]))


def check_h1(report, plan, scores, results, alpha):
    for name, spec in plan["seed_sets"].items():
        got = results["h1"][name]
        early = ["{}@{}".format(r, spec["earlier"]) for r in spec.get("earlier_runs", spec["runs"])]
        late = ["{}@{}".format(r, spec["later"]) for r in spec["runs"]]
        by_task = {t["task"]: t for t in got["tasks"]}
        complete = set(by_task) == {m["task"] for m in plan["h1_family"]} and not got["missing"]
        report.check("h1 {}: all {} measures tested".format(name, len(plan["h1_family"])), complete)
        if not complete:
            continue
        recomputed_holm = holm([by_task[m["task"]]["p_separates"] for m in plan["h1_family"]])
        for item, adjusted in zip(plan["h1_family"], recomputed_holm):
            task, metric = item["task"], metric_key(item["task"], item["metric"])
            t = by_task[task]
            better = -1.0 if task == "bpb" else 1.0
            late_scores = [scores[(c, task, metric)] for c in late]
            early_scores = [scores[(c, task, metric)] for c in early]
            spread = max(late_scores) - min(late_scores)
            ok = (all(close(a, b) for a, b in zip(late_scores, t["later_scores"])) and
                  all(close(a, b) for a, b in zip(early_scores, t["earlier_scores"])) and
                  close(spread, t["spread_range"]) and close(sd(late_scores), t["spread_sd"]))
            gaps = [better * (l - e) for e, l in zip(early_scores, late_scores)]
            ok = ok and all(close(g, s["gap"]) for g, s in zip(gaps, t["seeds"]))
            report.check("h1 {} {}: scores, spread and gaps match scores.csv".format(name, task), ok)
            report.check("h1 {} {}: Holm-adjusted p recomputes".format(name, task),
                         close(adjusted, t["holm_p_separates"], 1e-12))
            within = t.get("holm_p_within_spread", 1.0)
            expected = ("separates" if t["holm_p_separates"] <= alpha else
                        "does not separate" if within <= alpha else "inconclusive")
            report.check("h1 {} {}: verdict follows the rule ({})".format(name, task, t["verdict"]),
                         t["verdict"] == expected, "expected " + expected)
            lows = [s["gap_ci95"][0] for s in t["seeds"]]
            if t["verdict"] == "separates":
                report.check("h1 {} {}: every seed's 95% lower bound clears the spread".format(name, task),
                             all(low > spread for low in lows))
            elif all(low > spread for low in lows):
                report.note("{} {}: every seed's 95% lower bound clears the spread ({}), but not after Holm "
                            "across {} measures (adjusted p {:.3f})".format(
                                name, task, ", ".join("{:.4f}".format(v) for v in lows) + " vs " + "{:.4f}".format(spread),
                                len(plan["h1_family"]), t["holm_p_separates"]))


def check_ladder(report, plan, scores, results, alpha):
    for optimizer, sizes_list in plan["ladder"].items():
        tests = [t for t in results["ladder"][optimizer] if t["status"] == "tested"]
        flat = [s for t in tests for s in t["steps"]]
        recomputed = holm([s["p_two_sided"] for s in flat])
        report.check("ladder {}: Holm across {} steps recomputes".format(optimizer, len(flat)),
                     all(close(a, s["holm_p"], 1e-12) for a, s in zip(recomputed, flat)))
        for t in tests:
            task, metric = t["task"], metric_key(t["task"], t["metric"])
            points = [scores[("{}@{}".format(run, step), task, metric)] for _, run, step in sizes_list]
            report.check("ladder {} {}: scores match scores.csv".format(optimizer, task),
                         all(close(p, t["scores"][size]) for p, (size, _, _) in zip(points, sizes_list)))
            monotone = all(s["gap"] > 0 and s["holm_p"] <= alpha for s in t["steps"])
            report.check("ladder {} {}: monotone flag follows the rule".format(optimizer, task),
                         monotone == t["monotone_improvement"])


def check_optimizers(report, plan, scores, results):
    rows = results["optimizers"]
    recomputed = holm([r["p_two_sided"] for r in rows])
    report.check("optimizers: Holm across {} comparisons recomputes".format(len(rows)),
                 all(close(a, r["holm_p"], 1e-12) for a, r in zip(recomputed, rows)))
    runs = {opt: {size: "{}@{}".format(run, step) for size, run, step in sizes_list}
            for opt, sizes_list in plan["ladder"].items()}
    bad = []
    for r in rows:
        task, metric = r["task"], metric_key(r["task"], r["metric"])
        better = -1.0 if task == "bpb" else 1.0
        adamw = scores[(runs["adamw"][r["size"]], task, metric)]
        muon = scores[(runs["muon"][r["size"]], task, metric)]
        if not (close(adamw, r["adamw"]) and close(muon, r["muon"]) and close(better * (muon - adamw), r["muon_minus_adamw"])):
            bad.append((r["size"], task))
    report.check("optimizers: every Muon minus AdamW point matches scores.csv", not bad, str(bad[:5]))


def check_h2(report, plan, scores, results):
    models = ["{}@{}".format(run, step) for sizes_list in plan["ladder"].values() for _, run, step in sizes_list]
    by_name = {r["name"]: r for r in results["h2"]}
    floor = plan["h2_tau_floor"]
    for pair in plan["h2_format_pairs"]:
        r = by_name.get(pair["name"])
        if r is None or r["status"] != "tested":
            report.check("h2 {}: tested".format(pair["name"]), False, "status {}".format(r and r["status"]))
            continue
        (ta, ma), (tb, mb) = pair["a"], pair["b"]
        a = [scores[(c, ta, ma)] for c in models]
        b = [scores[(c, tb, mb)] for c in models]
        tau = tau_b(a, b)
        report.check("h2 {}: tau-b recomputes ({:.3f})".format(pair["name"], tau or float("nan")),
                     close(tau, r["kendall_tau_b"], 1e-9))
        low = r["tau_ci95"][0]
        expected = ("supported (significant reversal)" if r["reversals"] else
                    "not supported" if low is not None and low >= floor else "inconclusive")
        report.check("h2 {}: verdict follows the rule ({})".format(pair["name"], r["verdict"]), r["verdict"] == expected)


def check_h3(report, plan, scores, results):
    h3 = results["h3"]
    low_band, high_band = h3["margin_interval"]
    chance = plan["h3"]["chance"]
    report.check("h3: equivalence band is chance plus or minus the margin",
                 close(low_band, chance - plan["h3"]["margin"]) and close(high_band, chance + plan["h3"]["margin"]))
    bad = []
    for r in h3["rows"]:
        acc = scores.get((r["checkpoint"], "mmlu", "acc"))
        equivalent = low_band <= r["ci90"][0] and r["ci90"][1] <= high_band
        differs = r["ci95"][1] < chance or r["ci95"][0] > chance
        if acc is None or not close(acc, r["acc"]) or equivalent != r["equivalent_to_chance"] or differs != r["differs_from_chance"]:
            bad.append(r["checkpoint"])
    report.check("h3: {} checkpoints, accuracy and both flags follow their intervals".format(len(h3["rows"])), not bad,
                 str(bad[:3]))
    report.check("h3: 'every checkpoint equivalent' follows the rows",
                 h3["every_checkpoint_equivalent"] == all(r["equivalent_to_chance"] for r in h3["rows"]))
    all_mmlu = sorted(c for (c, t, m) in scores if t == "mmlu" and m == "acc")
    report.check("h3: every checkpoint with lettered MMLU is in the table ({})".format(len(all_mmlu)),
                 sorted(r["checkpoint"] for r in h3["rows"]) == all_mmlu)


def check_snr(report, plan, scores, results):
    finals = ["{}@{}".format(run, step) for sizes_list in plan["ladder"].values() for _, run, step in sizes_list]
    by_task = {s["task"]: s for s in results["snr"]}
    for item in plan["h1_family"]:
        task, metric = item["task"], metric_key(item["task"], item["metric"])
        values = [scores[(c, task, metric)] for c in finals if (c, task, metric) in scores]
        signal = (max(values) - min(values)) / (sum(values) / len(values))
        steps_by_run = {}
        for (c, t, m) in scores:
            if t == task and m == metric:
                run, step = c.rsplit("@", 1)
                steps_by_run.setdefault(run, []).append(int(step))
        noises = []
        for run, steps in steps_by_run.items():
            if len(steps) >= 3:
                last = [scores[("{}@{}".format(run, s), task, metric)] for s in sorted(steps)[-3:]]
                noises.append(sd(last) / (sum(last) / len(last)))
        noise = sum(noises) / len(noises) if noises else None
        s = by_task[task]
        report.check("snr {}: signal, noise ({} runs) and ratio recompute".format(task, len(noises)),
                     close(signal, s["signal_relative_dispersion"], 1e-9) and close(noise, s["noise_mean_relative_sd_last3"], 1e-9)
                     and len(noises) == s["runs_in_noise"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis")
    ap.add_argument("--plan", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_plan_v1.json"))
    args = ap.parse_args(argv)
    with open(args.plan) as stream:
        plan = json.load(stream)
    scores, sizes, results = load(args.analysis)
    report = Report()
    report.check("results.json was made with {} replicates, as the plan says".format(plan["replicates"]),
                 results["replicates"] == plan["replicates"])
    check_coverage(report, plan, scores, sizes)
    check_h1(report, plan, scores, results, plan["alpha"])
    check_ladder(report, plan, scores, results, plan["alpha"])
    check_optimizers(report, plan, scores, results)
    check_h2(report, plan, scores, results)
    check_h3(report, plan, scores, results)
    check_snr(report, plan, scores, results)
    print("\nborderline (descriptive):")
    for line in report.notes or ["none"]:
        print("  " + line)
    print("\n{} checks failed".format(len(report.failures)) if report.failures else "\nALL CHECKS PASS")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
