"""Figures for the RQ4.1 slides and report (D11), drawn from one rq41.final_analysis output folder.

  python -m rq41.figures ANALYSIS_FOLDER            # writes ANALYSIS_FOLDER/figures/
  bash rq41/ops/make_figures.sh                      # newest analysis folder on pegasus

Needs numpy and matplotlib only; reads results.json and scores.csv, never the raw bundles, so it can
run on a laptop after copying the analysis folder. Every figure is written as PNG (200 dpi, for
slides) and SVG (for the report), with captions in figures/captions.md. Figures whose data is not in
the analysis yet are skipped and listed.

  ladder           score vs model size, AdamW and Muon, 95% intervals (the ladder check)
  h1_<seed set>    earlier-to-later gap per seed with 95% intervals against the seed-spread band (H1)
  h2_tau           Kendall tau-b per format pair with 95% interval, tau floor 0.8 (H2)
  h2_formats       the 8 ladder models ranked under cloze and under lettered scoring (H2)
  h3_mmlu          lettered MMLU accuracy per checkpoint, 90% interval, equivalence band (H3)
  mmlu_letters     which letter each ladder model answers on lettered MMLU, vs the answer key (H3)
  gold_logprob     change in the correct answer's log-probability per seed (playbook phase 3, step 4)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# reference palette (dataviz skill, light mode): categorical slots in fixed order, text inks, recessive grid
TEXT, TEXT_2, GRID, BAND, SURFACE = "#191919", "#666666", "#e6e6e6", "#efefef", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
OPTIMIZER_COLOR = {"adamw": SERIES[0], "muon": SERIES[1]}
SIZES = ["50m", "100m", "200m", "350m"]
NAMES = {"hellaswag": "HellaSwag", "arc_easy": "ARC-Easy", "piqa": "PIQA", "lambada_openai": "LAMBADA",
         "bpb": "Bits per byte", "winogrande": "Winogrande", "arc_challenge": "ARC-Challenge",
         "mmlu_continuation": "MMLU (cloze)", "mmlu": "MMLU (lettered)",
         "rq41_hc_arc_easy_lettered": "ARC-Easy (lettered)", "rq41_hc_arc_challenge_lettered": "ARC-Challenge (lettered)",
         "rq41_hc_piqa_lettered": "PIQA (lettered)", "rq41_hc_hellaswag_lettered": "HellaSwag (lettered)"}
CHANCE = {"hellaswag": 0.25, "arc_easy": 0.25, "arc_challenge": 0.25, "piqa": 0.5, "winogrande": 0.5,
          "mmlu_continuation": 0.25, "mmlu": 0.25}


def name(task):
    return NAMES.get(task, task)


def short(ckpt):
    """team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0@7630 -> e6-100m-adamw-tok3B-s0 @7630"""
    text = re.sub(r"^team3-", "", ckpt)
    text = re.sub(r"-lr.*?-wd[0-9.]+", "", text)
    return text.replace("@", " @")


def err(center, low, high, scale=1.0):
    """asymmetric error bar lengths, never negative (intervals can round inside their point estimate)."""
    if low is None or high is None or not np.isfinite(low) or not np.isfinite(high):
        return None
    return [[max(0.0, scale * (center - low))], [max(0.0, scale * (high - center))]]


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "legend.frameon": False, "legend.labelcolor": TEXT, "svg.fonttype": "none"})
    return plt


class Figures:
    def __init__(self, folder, plan):
        self.folder = Path(folder)
        self.results = json.loads((self.folder / "results.json").read_text())
        self.plan = plan
        self.scores = {}
        with (self.folder / "scores.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = ("{}@{}".format(row["run"], row["step"]), row["task"], row["metric"])
                self.scores[key] = tuple(float(row[k]) if row[k] not in ("", "None") else np.nan
                                         for k in ("estimate", "ci95_low", "ci95_high"))
        self.out = self.folder / "figures"
        self.out.mkdir(exist_ok=True)
        self.plt = setup()
        self.captions, self.skipped = [], []

    def save(self, fig, stem, caption):
        for ext in ("png", "svg"):
            fig.savefig(self.out / "{}.{}".format(stem, ext), dpi=200, bbox_inches="tight")
        self.plt.close(fig)
        self.captions.append((stem, caption))

    def ladder_models(self):
        return {opt: [("{}@{}".format(run, step), size) for size, run, step in sizes]
                for opt, sizes in self.plan["ladder"].items()}

    # ----- ladder
    def ladder(self):
        measures = [(m["task"], m["metric"]) for m in self.plan["h1_family"]]
        models = self.ladder_models()
        present = [(t, m) for t, m in measures if any((c, t, m if t != "bpb" else "bits_per_byte") in self.scores
                                                      for opt in models.values() for c, _ in opt)]
        if not present:
            return self.skipped.append("ladder: no ladder scores yet")
        cols = 4
        rows = (len(present) + cols - 1) // cols
        fig, axes = self.plt.subplots(rows, cols, figsize=(12, 3.0 * rows), squeeze=False)
        for ax, (task, metric) in zip(axes.flat, present):
            metric_key = "bits_per_byte" if task == "bpb" else metric
            scale = 1 if task == "bpb" else 100
            for k, (opt, entries) in enumerate(models.items()):
                xs, ys, lo, hi = [], [], [], []
                for i, (ckpt, size) in enumerate(entries):
                    if (ckpt, task, metric_key) in self.scores:
                        est, low, high = self.scores[(ckpt, task, metric_key)]
                        xs.append(i + (k - 0.5) * 0.08)
                        ys.append(scale * est)
                        lo.append(max(0.0, scale * (est - low)))
                        hi.append(max(0.0, scale * (high - est)))
                if xs:
                    color = OPTIMIZER_COLOR.get(opt, SERIES[2 + k % 2])
                    ax.errorbar(xs, ys, yerr=[lo, hi], color=color, lw=2, marker="o", ms=5, capsize=0,
                                elinewidth=1, label="AdamW" if opt == "adamw" else "Muon" if opt == "muon" else opt)
            if task in CHANCE:
                ax.axhline(100 * CHANCE[task], color=TEXT_2, lw=0.8, ls=":")
                ax.annotate("chance", (0, 100 * CHANCE[task]), xytext=(2, 2), textcoords="offset points",
                            color=TEXT_2, fontsize=7)
            ax.set_xticks(range(len(SIZES)), [s.upper() for s in SIZES])
            ax.set_title("{} ({})".format(name(task), "lower is better" if task == "bpb" else metric), loc="left")
            ax.set_ylabel("bits per byte" if task == "bpb" else "score (%)")
        for ax in list(axes.flat)[len(present):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", ncol=len(labels), bbox_to_anchor=(1, 1.02))
        fig.suptitle("Ladder: score by model size (final checkpoints, 95% intervals)", x=0.01, ha="left", color=TEXT)
        fig.tight_layout()
        self.save(fig, "ladder", "Each benchmark's score for the 50M to 350M ladder finals, AdamW and Muon, with 95% "
                                 "bootstrap intervals over questions. Dotted line: chance.")

    # ----- h1
    def h1(self):
        for set_name, result in self.results.get("h1", {}).items():
            tasks = result.get("tasks", [])
            if not tasks:
                self.skipped.append("h1_{}: no tested measures yet".format(set_name))
                continue
            cols = 4
            rows = (len(tasks) + cols - 1) // cols
            fig, axes = self.plt.subplots(rows, cols, figsize=(12, 2.4 * rows), squeeze=False)
            for ax, t in zip(axes.flat, tasks):
                scale, unit = (1, "bits per byte") if t["task"] == "bpb" else (100, "points")
                tau = scale * t["spread_range"]
                ax.axvspan(0, tau, color=BAND, zorder=0)
                ax.axvline(0, color=TEXT_2, lw=0.8)
                for i, seed in enumerate(t["seeds"]):
                    gap, (low, high) = scale * seed["gap"], seed["gap_ci95"]
                    ax.errorbar([gap], [i], xerr=err(seed["gap"], low, high, scale), color=SERIES[0],
                                marker="o", ms=5, elinewidth=1.5, capsize=0)
                bounds = [0.0, tau] + [scale * v for seed in t["seeds"] for v in [seed["gap"]] + list(seed["gap_ci95"])
                                         if v is not None]
                low_x, high_x = min(bounds), max(bounds)
                pad = max(0.08 * (high_x - low_x), 0.5 if scale == 100 else 0.005)
                ax.set_xlim(low_x - pad, high_x + pad)
                ax.ticklabel_format(axis="x", useOffset=False)
                ax.set_yticks(range(len(t["seeds"])), ["seed {}".format(i) for i in range(len(t["seeds"]))])
                ax.set_ylim(-0.7, len(t["seeds"]) - 0.3)
                ax.invert_yaxis()
                ax.set_xlabel("improvement ({})".format(unit))
                ax.set_title("{}: {}".format(name(t["task"]), t["verdict"]), loc="left")
            for ax in list(axes.flat)[len(tasks):]:
                ax.set_visible(False)
            fig.suptitle("H1, {}: earlier-to-later improvement per seed (95% intervals); gray band = seed spread "
                         "(range of the three later scores)".format(set_name), x=0.01, ha="left", color=TEXT, fontsize=10)
            fig.tight_layout()
            self.save(fig, "h1_" + set_name,
                      "H1 ({}, step {} to {}): each dot is one seed's improvement with its 95% paired bootstrap "
                      "interval. A benchmark separates the checkpoints when every seed's interval clears the gray "
                      "seed-spread band (Holm-Bonferroni across the measures).".format(set_name, result["earlier"], result["later"]))

    # ----- h2
    def h2_tau(self):
        tested = [r for r in self.results.get("h2", []) if r.get("status") == "tested"]
        if not tested:
            return self.skipped.append("h2_tau: no format pair tested yet")
        fig, ax = self.plt.subplots(figsize=(8, 0.45 * len(tested) + 1.2))
        floor = self.plan.get("h2_tau_floor", 0.8)
        ax.axvline(0, color=TEXT_2, lw=0.8)
        ax.axvline(floor, color=TEXT_2, lw=0.8, ls="--")
        ax.annotate("tau floor {}".format(floor), (floor, -0.6), xytext=(3, 0), textcoords="offset points",
                    color=TEXT_2, fontsize=7, va="center")
        for i, r in enumerate(tested):
            tau = r["kendall_tau_b"]
            low, high = r["tau_ci95"]
            verdict = r["verdict"]
            if tau is None:
                verdict += " (tau undefined: one format gives every model the same score)"
            else:
                ax.errorbar([tau], [i], xerr=err(tau, low, high), color=SERIES[0], marker="o", ms=5, elinewidth=1.5, capsize=0)
            ax.annotate(verdict, (1.02, i), xycoords=("axes fraction", "data"), color=TEXT, fontsize=8, va="center")
        ax.set_yticks(range(len(tested)), [r["name"] for r in tested])
        ax.set_ylim(-0.9, len(tested) - 0.4)
        ax.invert_yaxis()
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel("Kendall tau-b between the two rankings of the 8 ladder models (1 = same order)")
        ax.set_title("H2: does the scoring format change which model ranks higher?", loc="left")
        self.save(fig, "h2_tau", "H2: agreement between the rankings of the 8 ladder finals under two scoring formats "
                                 "(Kendall tau-b, 95% paired bootstrap interval). The verdict also needs a significant "
                                 "reversal of some pair of models (supported) or a lower bound at or above the 0.8 floor "
                                 "(not supported).")

    def h2_formats(self):
        pairs = [p for p in self.plan["h2_format_pairs"] if "lettered" in p["name"]]
        models = self.ladder_models()
        ready = []
        for p in pairs:
            (ta, ma), (tb, mb) = p["a"], p["b"]
            if all((c, ta, ma) in self.scores and (c, tb, mb) in self.scores for opt in models.values() for c, _ in opt):
                ready.append(p)
        if not ready:
            return self.skipped.append("h2_formats: no lettered-vs-cloze pair has all 8 models yet")
        fig, axes = self.plt.subplots(1, len(ready), figsize=(2.6 * len(ready) + 0.6, 4.2), squeeze=False)
        for ax, p in zip(axes.flat, ready):
            (ta, ma), (tb, mb) = p["a"], p["b"]
            ends = []
            for opt, entries in models.items():
                color = OPTIMIZER_COLOR.get(opt, SERIES[2])
                for ckpt, size in entries:
                    cloze, lettered = 100 * self.scores[(ckpt, tb, mb)][0], 100 * self.scores[(ckpt, ta, ma)][0]
                    ax.plot([0, 1], [cloze, lettered], color=color, lw=1.5, marker="o", ms=4, alpha=0.9)
                    ends.append((cloze, "{} {}".format(size.upper(), "A" if opt == "adamw" else "M")))
            self._end_labels(ax, ends, x=0, side="left")
            ax.set_xticks([0, 1], ["cloze\n({})".format(mb), "lettered\n({})".format(ma)])
            ax.set_xlim(-0.75, 1.2)
            chance = CHANCE.get(tb)
            if chance:
                ax.axhline(100 * chance, color=TEXT_2, lw=0.8, ls=":")
            ax.set_title(name(tb).replace(" (cloze)", ""), loc="left")
            ax.set_ylabel("score (%)")
        handles = [self.plt.Line2D([], [], color=OPTIMIZER_COLOR[o], lw=1.5, marker="o", ms=4) for o in ("adamw", "muon")]
        fig.legend(handles, ["AdamW (A)", "Muon (M)"], loc="upper right", ncol=2, bbox_to_anchor=(1, 1.04))
        fig.suptitle("H2: the 8 ladder models under cloze and lettered scoring (dotted: chance)", x=0.01, ha="left", color=TEXT)
        fig.tight_layout()
        self.save(fig, "h2_formats", "Each line is one ladder model (A = AdamW, M = Muon): its score when answers are "
                                     "scored as text (cloze, left) and when the model picks a letter (lettered, right). "
                                     "Under lettered scoring every model lands at the same chance-level score, so the "
                                     "ranking information is lost; the H2 test is in h2_tau.")

    @staticmethod
    def _end_labels(ax, ends, x=1, side="right"):
        """labels at one end of a slopegraph, merged when models share a score and nudged apart so none overlap."""
        merged = []
        for y, label in sorted(ends):
            if merged and abs(merged[-1][0] - y) < 1e-9:
                merged[-1][1].append(label)
            else:
                merged.append([y, [label]])
        low, high = ax.get_ylim()
        gap = 0.045 * (high - low)
        placed = []
        for y, labels in merged:
            spot = y if not placed or y - placed[-1] >= gap else placed[-1] + gap
            placed.append(spot)
            text = ", ".join(labels) if len(labels) <= 2 else "{} models".format(len(labels))
            offset = 0.06 if side == "right" else -0.06
            ax.annotate(text, (x, y), xytext=(x + offset, spot), textcoords="data", color=TEXT_2, fontsize=6.5, va="center",
                        ha="left" if side == "right" else "right",
                        arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6) if spot != y else None)

    # ----- h3
    def h3_mmlu(self):
        h3 = self.results.get("h3", {})
        rows = h3.get("rows", [])
        if not rows:
            return self.skipped.append("h3_mmlu: no lettered MMLU results yet")
        low_band, high_band = h3["margin_interval"]
        fig, ax = self.plt.subplots(figsize=(7.5, 0.16 * len(rows) + 1.4))
        ax.axvspan(100 * low_band, 100 * high_band, color=BAND, zorder=0)
        ax.axvline(25, color=TEXT_2, lw=0.8)
        picked = [r["most_common_letter"] for r in rows]
        letter = max(set(picked), key=picked.count)
        baseline = 100 * h3["gold_letter_shares"][letter]
        ax.axvline(baseline, color=SERIES[1], lw=1.2, ls="--")
        ax.annotate("always answer {} = {:.1f}%".format(letter, baseline), (baseline, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom", color=TEXT, fontsize=7.5)
        ax.annotate("25% chance", (25, 1.0), xycoords=("data", "axes fraction"), xytext=(4, 4),
                    textcoords="offset points", ha="left", va="bottom", color=TEXT_2, fontsize=7.5)
        for i, r in enumerate(rows):
            acc, (low, high) = 100 * r["acc"], r["ci90"]
            ax.errorbar([acc], [i], xerr=err(r["acc"], low, high, 100), color=SERIES[0], marker="o",
                        ms=3.5, elinewidth=1.2, capsize=0)
        ax.set_yticks(range(len(rows)), [short(r["checkpoint"]) for r in rows], fontsize=6)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(min(22.0, baseline - 1.0), 100 * high_band + 0.5)
        ax.set_xlabel("lettered MMLU accuracy (%), 90% interval; gray: 23% to 27% equivalence band")
        ax.set_title("H3: lettered MMLU at every checkpoint", loc="left", pad=16)
        self.save(fig, "h3_mmlu", "H3: lettered MMLU accuracy at every checkpoint with 90% bootstrap intervals (within "
                                  "subject). Equivalence to chance needs the interval inside the gray 23% to 27% band. "
                                  "Every checkpoint sits on the dashed line instead: the score of always answering {}, "
                                  "the letter the models pick almost every time.".format(letter))

    def mmlu_letters(self):
        h3 = self.results.get("h3", {})
        by_ckpt = {r["checkpoint"]: r for r in h3.get("rows", [])}
        models = [(c, "{} {}".format(size.upper(), "AdamW" if opt == "adamw" else "Muon"))
                  for opt, entries in self.ladder_models().items() for c, size in entries if c in by_ckpt]
        if not models:
            return self.skipped.append("mmlu_letters: no ladder model has lettered MMLU yet")
        rows = [("answer key", h3["gold_letter_shares"])] + [(label, by_ckpt[c]["predicted_letter_shares"]) for c, label in models]
        fig, ax = self.plt.subplots(figsize=(8, 0.32 * len(rows) + 1.2))
        for i, (label, shares) in enumerate(rows):
            left = 0.0
            for k, letter in enumerate("ABCD"):
                width = 100 * shares.get(letter, 0.0)
                if width > 0:
                    ax.barh(i, width, left=left, color=SERIES[k], height=0.62, edgecolor=SURFACE, linewidth=1.5,
                            label=letter if i == 0 else None)
                    if width >= 7:
                        ax.annotate("{} {:.0f}%".format(letter, width), (left + width / 2, i), ha="center", va="center",
                                    color=SURFACE if k in (0, 1) else TEXT, fontsize=7)
                left += width
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of answers (%)")
        ax.grid(axis="y", visible=False)
        ax.legend(title=None, ncol=4, loc="lower right", bbox_to_anchor=(1, 1.0))
        ax.set_title("Lettered MMLU: which letter each ladder model answers", loc="left", pad=18)
        self.save(fig, "mmlu_letters", "Share of each predicted letter on lettered MMLU for the ladder finals, against the "
                                       "answer key (top). A model that always answers one letter scores exactly that "
                                       "letter's share of the key, which is why accuracy sits near 25%.")

    # ----- correct answer's probability share among the options
    def gold_logprob(self):
        gold = self.results.get("gold_logprob", {}).get("seed_sets", {})
        sets = [n for n in self.plan["seed_sets"] if gold.get(n)]
        if not sets:
            return self.skipped.append("gold_logprob: no seed set has log-probabilities yet")
        tasks = [r["task"] for r in gold[sets[0]] if any(s["share_change"] is not None for s in r["seeds"])]
        fig, axes = self.plt.subplots(1, len(sets), figsize=(3.6 * len(sets) + 1.2, 0.5 * len(tasks) + 1.6),
                                      sharey=True, sharex=True, squeeze=False)
        for ax, set_name in zip(axes.flat, sets):
            rows = {r["task"]: r for r in gold[set_name]}
            ax.axvline(0, color=TEXT_2, lw=0.8)
            for i, task in enumerate(tasks):
                for k, seed in enumerate(rows.get(task, {}).get("seeds", [])):
                    if seed["share_change"] is None:
                        continue
                    value = 100 * seed["share_change"]
                    low, high = seed["share_change_ci95"]
                    ax.errorbar([value], [i + (k - 1) * 0.2], xerr=err(seed["share_change"], low, high, 100),
                                color=SERIES[0], marker="o", ms=3.5, elinewidth=1.2, capsize=0)
            ax.set_title(set_name, loc="left", fontsize=9)
            ax.set_xlabel("change (points)")
        axes.flat[0].set_yticks(range(len(tasks)), [name(t) for t in tasks])
        axes.flat[0].set_ylim(len(tasks) - 0.4, -0.6)
        fig.suptitle("Is the correct answer gaining probability over the wrong options? Earlier to later checkpoint, "
                     "one dot per seed, 95% intervals", x=0.01, ha="left", color=TEXT, fontsize=10)
        fig.tight_layout()
        self.save(fig, "gold_logprob", "Change from the earlier to the later checkpoint in the correct answer's share of "
                                       "probability among the options (softmax over the options' log-likelihoods), per "
                                       "seed, with 95% bootstrap intervals against zero (not against seed spread, so a "
                                       "weaker bar than H1). Right of zero: the model prefers the right answer more, even "
                                       "where accuracy does not move. LAMBADA has a single target and is left out.")

    def run(self):
        for step in (self.ladder, self.h1, self.h2_tau, self.h2_formats, self.h3_mmlu, self.mmlu_letters, self.gold_logprob):
            step()
        lines = ["# RQ4.1 figures", "", "From `{}`. PNG for slides, SVG for the report.".format(self.folder), ""]
        lines += ["- **{}**: {}".format(stem, caption) for stem, caption in self.captions]
        if self.skipped:
            lines += ["", "Not drawn yet:", ""] + ["- " + s for s in self.skipped]
        (self.out / "captions.md").write_text("\n".join(lines) + "\n")
        return self.captions, self.skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", help="an rq41.final_analysis output folder (results.json, scores.csv)")
    ap.add_argument("--plan", default=str(ROOT / "rq41/analysis_plan_v1.json"))
    args = ap.parse_args(argv)
    figures = Figures(args.analysis, json.loads(Path(args.plan).read_text()))
    drawn, skipped = figures.run()
    for stem, _ in drawn:
        print("drew {}".format(stem))
    for line in skipped:
        print("skipped {}".format(line))
    print("figures in {}".format(figures.out))


if __name__ == "__main__":
    main()
