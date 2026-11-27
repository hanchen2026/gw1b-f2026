"""Final RQ4.1 analysis: scores, seed-noise table, H1, ladder, optimizer gaps, H2, H3 and signal to noise.

CPU only. Run on a Pegasus login node through rq41/ops/run_analysis.sh, or directly:
  python -m rq41.final_analysis --outputs /scratch/gw1b-class/users/$USER/rq41_outputs --out NEW_DIR

Steps
  1. find every finished, non-synthetic, full-split bundle under --outputs (three-task bundles from
     wave 1 and suite jobs, suite bundles, lettered bundles, bits-per-byte bundles), verify file hashes, and keep one
     aligned 0/1 vector per checkpoint, task and metric. The same task must have identical question
     ids and document hashes in every checkpoint, or the run stops.
  2. apply rq41/analysis_plan_v1.json (decision log d-02 to d-11) and write tables to --out.

Bootstrap: resampling questions with replacement (within MMLU subject; windows for bits per byte).
For 0/1 outcomes the resampled sums are drawn as multinomial counts over the distinct outcome
patterns of each stratum, which has exactly the same distribution as resampling rows and is much
faster. Paired comparisons resample the same questions for every model involved.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import zlib

import numpy as np

from gw1b.rq41_records import SCHEMA as CORE3_SCHEMA, digest, file_sha256, write_json
from rq41 import lettered, suite

ROOT = Path(__file__).resolve().parents[1]
CORE3_COUNTS = {"hellaswag": 10042, "arc_easy": 2376, "piqa": 1838}
CHI2_2DF = (0.050635616, 7.377758908)  # 2.5% and 97.5% quantiles of chi-square with 2 df


# ---------------------------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------------------------
class Store:
    """Aligned per-question outcomes for every checkpoint found."""

    def __init__(self):
        self.checkpoints = {}   # "run@step" -> model info and source folders
        self.questions = {}     # task -> {"keys", "hashes", "strata"}
        self.values = {}        # (ckpt, task, metric) -> int8 array aligned to questions[task]
        self.letters = {}       # ckpt -> (predicted index, gold index) for lettered mmlu
        self.picks = {}         # (ckpt, lettered task) -> (predicted index, gold index, option count)
        self.gold = {}          # (ckpt, task) -> float array (n, 2): correct answer's log-likelihood, its probability share
        self.bpb = {}           # ckpt -> (nats, bytes) arrays
        self.bpb_windows = None
        self.protocols = {}     # family -> {protocol digest: [ckpt, ...]}
        self.notes = []

    def ckpt(self, model, family, folder):
        key = "{}@{}".format(model["run_name"], model["loaded_step"])
        entry = self.checkpoints.setdefault(key, {"run": model["run_name"], "step": model["loaded_step"],
                                                  "tokens": model.get("training_tokens"),
                                                  "n_params": model.get("n_params"), "sources": {}})
        if family in entry["sources"]:
            self.notes.append("duplicate {} bundle for {}: kept {}, ignored {}".format(
                family, key, entry["sources"][family], folder))
            return None
        entry["sources"][family] = str(folder)
        return key

    def add_task(self, ckpt, task, rows, strata_of=None):
        """rows: list of (key, content hash, {metric: value}); aligned to the first checkpoint seen."""
        rows = sorted(rows, key=lambda r: sort_key(r[0]))
        keys, hashes = [r[0] for r in rows], [r[1] for r in rows]
        if task not in self.questions:
            self.questions[task] = {"keys": keys, "hashes": hashes,
                                    "strata": [strata_of(k) if strata_of else task for k in keys]}
        elif self.questions[task]["keys"] != keys or self.questions[task]["hashes"] != hashes:
            raise ValueError("question set for {} differs in {}; refusing to compare".format(task, ckpt))
        for metric in rows[0][2]:
            self.values[(ckpt, task, metric)] = np.array([r[2][metric] for r in rows], dtype=np.int8)

    def protocol(self, family, ckpt, protocol):
        self.protocols.setdefault(family, {}).setdefault(digest(protocol), []).append(ckpt)

    def add_gold(self, ckpt, task, by_key):
        """Correct-answer log-likelihoods aligned to the task's questions; skipped if any question lacks them."""
        keys = self.questions[task]["keys"]
        if all(by_key.get(k) is not None for k in keys):
            self.gold[(ckpt, task)] = np.array([by_key[k] for k in keys], dtype=float)

    def has(self, ckpt, task, metric):
        if task == "bpb":
            return ckpt in self.bpb
        return (ckpt, task, metric) in self.values


def gold_scores(record):
    """(log-likelihood of the correct answer, its probability share among the options) for one record.

    The log-likelihood is the summed log-probability of the correct answer's tokens (nats), exactly as
    the harness scored it. The share is softmax over the options' log-likelihoods, between 0 and 1;
    it is NaN for single-target tasks (LAMBADA), where there are no other options.
    """
    candidates = record.get("candidates")
    if not candidates or "gold" not in record:
        return None
    lls = [c.get("loglikelihood") for c in candidates]
    if any(v is None for v in lls):
        return None
    gold = record["gold"]["index"]
    if len(lls) == 1:
        return (float(lls[0]), float("nan"))
    top = max(lls)
    share = math.exp(lls[gold] - top) / sum(math.exp(v - top) for v in lls)
    return (float(lls[gold]), share)


def sort_key(key):
    head, _, tail = key.rpartition("/")
    return (head, int(tail)) if tail.isdigit() else (head, 0, tail)


def load_core3(store, folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("synthetic") or manifest.get("expected_counts") != CORE3_COUNTS:
        return False
    if file_sha256(folder / "records.jsonl") != manifest["files"]["records.jsonl"]:
        raise ValueError("{}: records.jsonl changed after it was written".format(folder))
    ckpt = store.ckpt(manifest["model"], "core3", folder)
    if ckpt is None:
        return True
    rows, gold = {}, {}
    with (folder / "records.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            metrics = {k.split(",")[0]: int(v) for k, v in record["metrics"].items()}
            rows.setdefault(record["task"], []).append((record["example_id"], record["content_hash"], metrics))
            gold.setdefault(record["task"], {})[record["example_id"]] = gold_scores(record)
    if {t: len(r) for t, r in rows.items()} != CORE3_COUNTS:
        raise ValueError("{}: three-task counts differ from full splits".format(folder))
    for task, task_rows in rows.items():
        store.add_task(ckpt, task, task_rows)
        store.add_gold(ckpt, task, gold[task])
    store.protocol("core3", ckpt, manifest["protocol"])
    return True


def load_suite(store, folder):
    """Suite bundles (ARC-Challenge, Winogrande, LAMBADA, MMLU) and lettered bundles (decision log d-22)."""
    manifest, records = suite.read_bundle(folder)
    if manifest.get("synthetic"):
        return False
    tasks = {v["group"] for v in manifest["layout"].values()}
    family = "lettered" if tasks <= set(lettered.LETTERED_TASKS) else "suite"
    if family == "suite" and tasks & set(lettered.LETTERED_TASKS):
        raise ValueError("{}: lettered and suite tasks mixed in one bundle".format(folder))
    ckpt = store.ckpt(manifest["model"], family, folder)
    if ckpt is None:
        return True
    groups, subjects, letters, gold = {}, {}, {}, {}
    for record in records:
        key = "{}/{}".format(record["task"], record["example_id"])
        metrics = {k: int(v) for k, v in record["metrics"].items()}
        groups.setdefault(record["group"], []).append((key, record["content_hash"], metrics))
        gold.setdefault(record["group"], {})[key] = gold_scores(record)
        subjects[key] = record["subject"] or record["group"]
        if record["group"] == "mmlu" or family == "lettered":
            letters[key] = (record["prediction"]["acc"], record["gold"]["index"], len(record.get("candidates", ())))
    for group, rows in groups.items():
        store.add_task(ckpt, group, rows, subjects.get)
        store.add_gold(ckpt, group, gold[group])
        if family == "lettered":
            order = store.questions[group]["keys"]
            store.picks[(ckpt, group)] = tuple(np.array([letters[k][i] for k in order], dtype=np.int8) for i in range(3))
    if "mmlu" in groups:
        order = store.questions["mmlu"]["keys"]
        store.letters[ckpt] = (np.array([letters[k][0] for k in order], dtype=np.int8),
                               np.array([letters[k][1] for k in order], dtype=np.int8))
    store.protocol(family, ckpt, manifest["protocol"])
    return True


def load_bpb(store, folder):
    summary = json.loads((folder / "summary.json").read_text())
    ckpt = store.ckpt(summary["model"], "bpb", folder)
    if ckpt is None:
        return
    with (folder / "records.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    windows = [r["tokens_sha256"] for r in rows]
    if store.bpb_windows is None:
        store.bpb_windows = windows
    elif windows != store.bpb_windows:
        raise ValueError("{}: bits-per-byte windows differ from other checkpoints".format(folder))
    store.bpb[ckpt] = (np.array([r["nats"] for r in rows]), np.array([r["bytes"] for r in rows], dtype=float))
    store.protocol("bpb", ckpt, {k: summary["protocol"][k] for k in summary["protocol"] if k != "batch_size"})


def extract(outputs):
    store, outputs = Store(), Path(outputs)
    for manifest in sorted(outputs.glob("**/manifest.json")):
        folder = manifest.parent
        if len(folder.relative_to(outputs).parts) > 3:
            continue
        schema = json.loads(manifest.read_text()).get("schema")
        if schema == CORE3_SCHEMA:
            load_core3(store, folder)
        elif schema == suite.SCHEMA:
            load_suite(store, folder)
    for summary in sorted(outputs.glob("*/*/bpb/summary.json")):
        load_bpb(store, summary.parent)
    for family, groups in store.protocols.items():
        if len(groups) > 1:
            store.notes.append("{} bundles use {} different protocols; comparisons across them are flagged".format(
                family, len(groups)))
    return store


# ---------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------
def rng_for(seed, label):
    return np.random.default_rng([seed, zlib.crc32(label.encode())])


def resampled_means(matrix, strata, replicates, rng):
    """Bootstrap means of every column, resampling rows within strata (multinomial over patterns)."""
    matrix = np.asarray(matrix, dtype=np.int8)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    strata = np.asarray(strata)
    totals = np.zeros((replicates, matrix.shape[1]))
    for stratum in sorted(set(strata.tolist())):
        rows = matrix[strata == stratum]
        patterns, counts = np.unique(rows, axis=0, return_counts=True)
        chunk = max(1, min(replicates, 20_000_000 // max(1, len(patterns))))  # bounds memory for many patterns
        for start in range(0, replicates, chunk):
            size = min(chunk, replicates - start)
            draws = rng.multinomial(len(rows), counts / counts.sum(), size=size)
            totals[start:start + size] += draws @ patterns.astype(np.int64)
    return totals / len(matrix)


def nan_column_means(matrix):
    """Column means ignoring NaN; an all-NaN column gives NaN without a warning."""
    matrix = np.asarray(matrix, dtype=float)
    present = np.isfinite(matrix)
    counts = present.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(present, matrix, 0.0).sum(axis=0) / counts


def resampled_float_means(matrix, strata, replicates, rng):
    """Bootstrap means of each column of a float matrix, resampling rows within strata (NaNs ignored)."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    strata = np.asarray(strata)
    sums = np.zeros((replicates, matrix.shape[1]))
    counts = np.zeros((replicates, matrix.shape[1]))
    for stratum in sorted(set(strata.tolist())):
        rows = matrix[strata == stratum]
        present = np.isfinite(rows)
        values = np.where(present, rows, 0.0)
        chunk = max(1, min(replicates, 20_000_000 // max(1, len(rows))))
        for start in range(0, replicates, chunk):
            size = min(chunk, replicates - start)
            idx = rng.integers(0, len(rows), size=(size, len(rows)), dtype=np.int32)
            sums[start:start + size] += values[idx].sum(axis=1)
            counts[start:start + size] += present[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / counts


def resampled_bpb(pairs, replicates, rng):
    """Bootstrap bits per byte for several checkpoints, resampling the same windows for each."""
    n = len(pairs[0][0])
    idx = rng.integers(0, n, size=(replicates, n))
    return np.stack([nats[idx].sum(1) / (math.log(2) * n_bytes[idx].sum(1)) for nats, n_bytes in pairs], axis=1)


def p_value(count, replicates):
    return (count + 1) / (replicates + 1)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, monotone, capped at 1."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def kendall_tau_b(x, y):
    """Kendall's tau-b for rows of x and y (shape replicates x models); handles ties."""
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    i, j = np.triu_indices(x.shape[1], k=1)
    sx, sy = np.sign(x[:, i] - x[:, j]), np.sign(y[:, i] - y[:, j])
    denominator = np.sqrt((sx != 0).sum(1) * (sy != 0).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (sx * sy).sum(1) / denominator


def interval(samples, level=0.95):
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return [None, None]
    tail = (1 - level) / 2 * 100
    return [float(v) for v in np.percentile(samples, [tail, 100 - tail])]


def finite(value):
    """Replace non-finite floats with None so results serialize as strict JSON."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------
class Analysis:
    def __init__(self, store, plan):
        self.store, self.plan = store, plan
        self.replicates, self.seed, self.alpha = plan["replicates"], plan["bootstrap_seed"], plan["alpha"]

    def ck(self, run, step):
        return "{}@{}".format(run, step)

    def strata(self, task):
        return self.store.questions[task]["strata"]

    def point(self, ckpt, task, metric):
        if task == "bpb":
            nats, n_bytes = self.store.bpb[ckpt]
            return float(nats.sum() / (math.log(2) * n_bytes.sum()))
        return float(self.store.values[(ckpt, task, metric)].mean())

    def joint(self, ckpts, task, metric, label):
        """Resampled scores (replicates x checkpoints) on shared questions."""
        rng = rng_for(self.seed, label)
        if task == "bpb":
            return resampled_bpb([self.store.bpb[c] for c in ckpts], self.replicates, rng)
        matrix = np.stack([self.store.values[(c, task, metric)] for c in ckpts], axis=1)
        return resampled_means(matrix, self.strata(task), self.replicates, rng)

    # ----- scores for every checkpoint
    def scores(self):
        rows = []
        for ckpt, info in sorted(self.store.checkpoints.items(), key=lambda kv: (kv[1]["run"], kv[1]["step"])):
            for (c, task, metric) in sorted(k for k in self.store.values if k[0] == ckpt):
                draws = self.joint([ckpt], task, metric, "score|" + ckpt + task + metric)[:, 0]
                rows.append(self._score_row(info, task, metric, self.point(ckpt, task, metric), draws))
            if ckpt in self.store.bpb:
                draws = self.joint([ckpt], "bpb", None, "score|" + ckpt + "bpb")[:, 0]
                rows.append(self._score_row(info, "bpb", "bits_per_byte", self.point(ckpt, "bpb", None), draws))
        return rows

    def _score_row(self, info, task, metric, estimate, draws):
        low, high = interval(draws)
        return {"run": info["run"], "step": info["step"], "tokens": info["tokens"], "n_params": info["n_params"],
                "task": task, "metric": metric, "n": len(self.store.questions[task]["keys"]) if task != "bpb" else 400,
                "estimate": estimate, "ci95_low": low, "ci95_high": high}

    # ----- seed noise and h1
    def seed_set(self, name):
        spec = self.plan["seed_sets"][name]
        result = {"name": name, "role": spec["role"], "earlier": spec["earlier"], "later": spec["later"],
                  "runs": spec["runs"], "tasks": [], "missing": []}
        tested = []
        for item in self.plan["h1_family"]:
            task, metric = item["task"], item["metric"]
            # a branch run starts from another run's checkpoint, so the earlier run can differ
            early = [self.ck(r, spec["earlier"]) for r in spec.get("earlier_runs", spec["runs"])]
            late = [self.ck(r, spec["later"]) for r in spec["runs"]]
            absent = [c for c in early + late if not self.store.has(c, task, metric)]
            if absent:
                result["missing"].append({"task": task, "checkpoints": absent})
                continue
            entry = self._h1_task(name, task, metric, early, late)
            result["tasks"].append(entry)
            tested.append(entry)
        if tested:
            sep = holm([t["p_separates"] for t in tested])
            eq = holm([t["p_within_spread"] for t in tested])
            for entry, ps, pe in zip(tested, sep, eq):
                entry["holm_p_separates"], entry["holm_p_within_spread"] = ps, pe
                if ps <= self.alpha:
                    entry["verdict"] = "separates"
                elif pe <= self.alpha:
                    entry["verdict"] = "does not separate"
                else:
                    entry["verdict"] = "inconclusive"
        result["family_size"] = len(tested)
        return result

    def _h1_task(self, set_name, task, metric, early, late):
        better = -1.0 if task == "bpb" else 1.0  # bits per byte improves downward
        late_scores = [self.point(c, task, metric) for c in late]
        early_scores = [self.point(c, task, metric) for c in early]
        tau = max(late_scores) - min(late_scores)
        sd = float(np.std(late_scores, ddof=1))
        seeds, p_sep, p_eq = [], [], []
        for e, l in zip(early, late):
            draws = self.joint([e, l], task, metric, "h1|{}|{}|{}".format(set_name, task, l))
            gap = better * (draws[:, 1] - draws[:, 0])
            point = better * (self.point(l, task, metric) - self.point(e, task, metric))
            n = len(gap)
            p_sep.append(p_value(int((gap <= tau).sum()), n))
            p_eq.append(max(p_value(int((gap >= tau).sum()), n), p_value(int((gap <= -tau).sum()), n)))
            seeds.append({"earlier": e, "later": l, "gap": point, "gap_ci95": interval(gap)})
        return {"task": task, "metric": metric, "direction": "lower is better" if task == "bpb" else "higher is better",
                "earlier_scores": early_scores, "later_scores": late_scores, "spread_range": tau,
                "spread_sd": sd, "spread_sd_ci95": [sd * math.sqrt(2 / CHI2_2DF[1]), sd * math.sqrt(2 / CHI2_2DF[0])],
                "seeds": seeds, "p_separates": max(p_sep), "p_within_spread": max(p_eq)}

    # ----- ladder and optimizer comparisons
    def ladder(self):
        out = {}
        for optimizer, sizes in self.plan["ladder"].items():
            tests = []
            for item in self.plan["h1_family"]:
                task, metric = item["task"], item["metric"]
                ckpts = [self.ck(run, step) for _, run, step in sizes]
                if not all(self.store.has(c, task, metric) for c in ckpts):
                    tests.append({"task": task, "metric": metric, "status": "missing",
                                  "absent": [c for c in ckpts if not self.store.has(c, task, metric)]})
                    continue
                draws = self.joint(ckpts, task, metric, "ladder|{}|{}".format(optimizer, task))
                better = -1.0 if task == "bpb" else 1.0
                points = [self.point(c, task, metric) for c in ckpts]
                steps = []
                for a in range(len(ckpts) - 1):
                    gap = better * (draws[:, a + 1] - draws[:, a])
                    n = len(gap)
                    two_sided = min(1.0, 2 * min(p_value(int((gap <= 0).sum()), n), p_value(int((gap >= 0).sum()), n)))
                    steps.append({"from": sizes[a][0], "to": sizes[a + 1][0], "gap": better * (points[a + 1] - points[a]),
                                  "gap_ci95": interval(gap), "p_two_sided": two_sided})
                tests.append({"task": task, "metric": metric, "scores": dict(zip([s[0] for s in sizes], points)),
                              "steps": steps, "status": "tested"})
            flat = [s for t in tests if t["status"] == "tested" for s in t["steps"]]
            for s, adjusted in zip(flat, holm([s["p_two_sided"] for s in flat])):
                s["holm_p"] = adjusted
            for t in tests:
                if t["status"] == "tested":
                    t["monotone_improvement"] = all(s["gap"] > 0 and s["holm_p"] <= self.alpha for s in t["steps"])
            out[optimizer] = tests
        return out

    def optimizers(self):
        tests = []
        adamw, muon = self.plan["ladder"]["adamw"], self.plan["ladder"]["muon"]
        for (size, run_a, step_a), (_, run_m, step_m) in zip(adamw, muon):
            for item in self.plan["h1_family"]:
                task, metric = item["task"], item["metric"]
                a, m = self.ck(run_a, step_a), self.ck(run_m, step_m)
                if not (self.store.has(a, task, metric) and self.store.has(m, task, metric)):
                    continue
                draws = self.joint([a, m], task, metric, "opt|{}|{}".format(size, task))
                better = -1.0 if task == "bpb" else 1.0
                gap = better * (draws[:, 1] - draws[:, 0])
                n = len(gap)
                tests.append({"size": size, "task": task, "metric": metric, "adamw": self.point(a, task, metric),
                              "muon": self.point(m, task, metric),
                              "muon_minus_adamw": better * (self.point(m, task, metric) - self.point(a, task, metric)),
                              "ci95": interval(gap),
                              "p_two_sided": min(1.0, 2 * min(p_value(int((gap <= 0).sum()), n),
                                                              p_value(int((gap >= 0).sum()), n)))})
        for t, adjusted in zip(tests, holm([t["p_two_sided"] for t in tests])):
            t["holm_p"] = adjusted
        return tests

    # ----- h2
    def h2(self):
        models = [(opt, size, self.ck(run, step)) for opt, sizes in self.plan["ladder"].items() for size, run, step in sizes]
        results = []
        for pair in self.plan["h2_format_pairs"]:
            (ta, ma), (tb, mb) = pair["a"], pair["b"]
            ckpts = [c for _, _, c in models]
            if not all(self.store.has(c, ta, ma) and self.store.has(c, tb, mb) for c in ckpts):
                results.append({"name": pair["name"], "status": "missing"})
                continue
            if ta == tb:
                matrix = np.stack([self.store.values[(c, ta, ma)] for c in ckpts] +
                                  [self.store.values[(c, tb, mb)] for c in ckpts], axis=1)
                strata = self.strata(ta)
            else:
                matrix, strata = self._aligned(ckpts, (ta, ma), (tb, mb))
            draws = resampled_means(matrix, strata, self.replicates, rng_for(self.seed, "h2|" + pair["name"]))
            k = len(ckpts)
            fa, fb = matrix[:, :k].mean(0), matrix[:, k:].mean(0)
            tau_point = float(kendall_tau_b(fa[None, :], fb[None, :])[0])
            tau_draws = kendall_tau_b(draws[:, :k], draws[:, k:])
            reversals = []
            for i, j in itertools.combinations(range(k), 2):
                da, db = draws[:, i] - draws[:, j], draws[:, k + i] - draws[:, k + j]
                ia, ib = interval(da), interval(db)
                if (ia[0] > 0 and ib[1] < 0) or (ia[1] < 0 and ib[0] > 0):
                    reversals.append({"models": [models[i][:2], models[j][:2]],
                                      "format_a_diff_ci95": ia, "format_b_diff_ci95": ib})
            low = interval(tau_draws)[0]
            if reversals:
                verdict = "supported (significant reversal)"
            elif low is not None and low >= self.plan["h2_tau_floor"]:
                verdict = "not supported"
            else:
                verdict = "inconclusive"
            results.append({"name": pair["name"], "status": "tested", "kendall_tau_b": tau_point,
                            "tau_ci95": interval(tau_draws),
                            "ranking_a": self._ranking(models, fa), "ranking_b": self._ranking(models, fb),
                            "reversals": reversals, "verdict": verdict})
        return results

    def _ranking(self, models, scores):
        order = np.argsort(-scores, kind="stable")
        return ["{} {} ({:.2f})".format(models[i][1], models[i][0], 100 * scores[i]) for i in order]

    def _aligned(self, ckpts, a, b):
        """Pair two tasks that ask the same questions (lettered vs cloze) on subject and question id.

        MMLU pairs on (subject, id); single-stratum tasks such as lettered and cloze ARC-Easy pair on id.
        Every pair must have the same document hash, and both tasks must have the same question count.
        """
        qa, qb = self.store.questions[a[0]], self.store.questions[b[0]]
        if len(qa["keys"]) != len(qb["keys"]):
            raise ValueError("{} has {} questions but {} has {}".format(a[0], len(qa["keys"]), b[0], len(qb["keys"])))

        def ident(key, stratum, task):
            return (None if stratum == task else stratum, key.rpartition("/")[2])
        index_b = {ident(k, s, b[0]): i for i, (k, s) in enumerate(zip(qb["keys"], qb["strata"]))}
        if len(index_b) != len(qb["keys"]):
            raise ValueError("{}: question ids are not unique within strata".format(b[0]))
        order_b = []
        for k, s, h in zip(qa["keys"], qa["strata"], qa["hashes"]):
            j = index_b.get(ident(k, s, a[0]))
            if j is None or qb["hashes"][j] != h:
                raise ValueError("{} and {} documents differ for {}".format(a[0], b[0], k))
            order_b.append(j)
        matrix = np.stack([self.store.values[(c, a[0], a[1])] for c in ckpts] +
                          [self.store.values[(c, b[0], b[1])][order_b] for c in ckpts], axis=1)
        return matrix, qa["strata"]

    # ----- correct answer's log-probability (playbook phase 3, step 4; descriptive, outside the H1 family)
    def gold_logprob(self):
        """Does the correct answer become more likely, even where accuracy looks flat?

        For each seed set and task: per seed, the paired change (later minus earlier) in the mean
        log-likelihood of the correct answer and in its probability share among the options, with 95%
        bootstrap intervals over questions (within MMLU subject). Plus ladder means per size.
        """
        tasks = [item["task"] for item in self.plan["h1_family"] if item["task"] != "bpb"]
        tasks += [t for t in ("mmlu",) if t not in tasks]
        out = {"seed_sets": {}, "ladder": {}}
        for name, spec in self.plan["seed_sets"].items():
            early = [self.ck(r, spec["earlier"]) for r in spec.get("earlier_runs", spec["runs"])]
            late = [self.ck(r, spec["later"]) for r in spec["runs"]]
            rows = []
            for task in tasks:
                if not all((c, task) in self.store.gold for c in early + late):
                    continue
                seeds = []
                for e, l in zip(early, late):
                    diff = self.store.gold[(l, task)] - self.store.gold[(e, task)]
                    draws = resampled_float_means(diff, self.strata(task), self.replicates,
                                                  rng_for(self.seed, "gold|{}|{}|{}".format(name, task, l)))
                    point = nan_column_means(diff)
                    seeds.append({"earlier": e, "later": l, "logprob_change": float(point[0]),
                                  "logprob_change_ci95": interval(draws[:, 0]),
                                  "share_change": float(point[1]) if np.isfinite(point[1]) else None,
                                  "share_change_ci95": interval(draws[:, 1])})
                acc = next((m["metric"] for m in self.plan["h1_family"] if m["task"] == task), "acc")
                acc_gaps = ([self.point(l, task, acc) - self.point(e, task, acc) for e, l in zip(early, late)]
                            if all(self.store.has(c, task, acc) for c in early + late) else None)
                rows.append({"task": task, "seeds": seeds, "accuracy_metric": acc, "accuracy_change": acc_gaps,
                             "logprob_rises_in_every_seed": all(s["logprob_change_ci95"][0] is not None and
                                                                s["logprob_change_ci95"][0] > 0 for s in seeds),
                             "share_rises_in_every_seed": None if any(s["share_change"] is None for s in seeds) else
                             all(s["share_change_ci95"][0] is not None and s["share_change_ci95"][0] > 0 for s in seeds)})
            out["seed_sets"][name] = rows
        for optimizer, sizes in self.plan["ladder"].items():
            rows = []
            for task in tasks:
                ckpts = [self.ck(run, step) for _, run, step in sizes]
                if not all((c, task) in self.store.gold for c in ckpts):
                    continue
                means = [nan_column_means(self.store.gold[(c, task)]) for c in ckpts]
                rows.append({"task": task, "mean_logprob": dict(zip([s[0] for s in sizes], [float(m[0]) for m in means])),
                             "mean_share": dict(zip([s[0] for s in sizes],
                                                    [float(m[1]) if np.isfinite(m[1]) else None for m in means]))})
            out["ladder"][optimizer] = rows
        return out

    def lettered_bias(self):
        """For each lettered task: does each ladder model just repeat one letter? (reading aid for H2)

        Compares accuracy with what always answering the model's favourite letter would score, and with
        chance (the mean of 1 / option count). Descriptive only; no test is attached.
        """
        models = [(opt, size, self.ck(run, step)) for opt, sizes in self.plan["ladder"].items() for size, run, step in sizes]
        out = []
        for task in lettered.LETTERED_TASKS:
            rows = []
            for opt, size, ckpt in models:
                if (ckpt, task) not in self.store.picks:
                    continue
                predicted, gold, options = self.store.picks[(ckpt, task)]
                shares = np.bincount(predicted, minlength=5) / len(predicted)
                top = int(shares.argmax())
                rows.append({"model": "{} {}".format(size, opt), "acc": float((predicted == gold).mean()),
                             "chance": float((1.0 / options).mean()), "most_common_letter": "ABCDE"[top],
                             "most_common_share": float(shares[top]),
                             "always_that_letter_acc": float((gold == top).mean())})
            if rows:
                out.append({"task": task, "cloze_twin": lettered.TWINS[task], "rows": rows})
        return out

    # ----- h3
    def h3(self):
        spec = self.plan["h3"]
        low_bound, high_bound = spec["chance"] - spec["margin"], spec["chance"] + spec["margin"]
        rows = []
        golds = None
        for ckpt, info in sorted(self.store.checkpoints.items(), key=lambda kv: (kv[1]["n_params"] or 0, kv[1]["run"], kv[1]["step"])):
            if not self.store.has(ckpt, spec["task"], spec["metric"]):
                continue
            if (info["n_params"] or 0) >= 1e9:
                continue
            draws = self.joint([ckpt], spec["task"], spec["metric"], "h3|" + ckpt)[:, 0]
            ci90, ci95 = interval(draws, spec["equivalence_interval"]), interval(draws, 0.95)
            predicted, gold = self.store.letters[ckpt]
            golds = gold
            shares = np.bincount(predicted, minlength=4) / len(predicted)
            rows.append({"checkpoint": ckpt, "n_params": info["n_params"], "tokens": info["tokens"],
                         "acc": self.point(ckpt, spec["task"], spec["metric"]), "ci90": ci90, "ci95": ci95,
                         "equivalent_to_chance": ci90[0] >= low_bound and ci90[1] <= high_bound,
                         "differs_from_chance": ci95[0] > spec["chance"] or ci95[1] < spec["chance"],
                         "predicted_letter_shares": dict(zip("ABCD", shares.round(4).tolist())),
                         "most_common_letter": "ABCD"[int(shares.argmax())], "most_common_share": float(shares.max())})
        gold_shares = (np.bincount(golds, minlength=4) / len(golds)) if golds is not None else np.zeros(4)
        return {"rows": rows, "margin_interval": [low_bound, high_bound],
                "gold_letter_shares": dict(zip("ABCD", gold_shares.round(4).tolist())),
                "every_checkpoint_equivalent": bool(rows) and all(r["equivalent_to_chance"] for r in rows),
                "note": "an always-same-letter model scores exactly that letter's gold share"}

    # ----- heineman signal to noise
    def snr(self):
        finals = [self.ck(run, step) for sizes in self.plan["ladder"].values() for _, run, step in sizes]
        runs = sorted({info["run"] for info in self.store.checkpoints.values()})
        out = []
        for item in self.plan["h1_family"]:
            task, metric = item["task"], item["metric"]
            present = [c for c in finals if self.store.has(c, task, metric)]
            if len(present) < 2:
                continue
            final_scores = np.array([self.point(c, task, metric) for c in present])
            signal = float((final_scores.max() - final_scores.min()) / final_scores.mean())
            noises = {}
            for run in runs:
                steps = sorted(info["step"] for c, info in self.store.checkpoints.items()
                               if info["run"] == run and self.store.has(c, task, metric))
                if len(steps) >= 3:
                    last = np.array([self.point(self.ck(run, s), task, metric) for s in steps[-3:]])
                    noises[run] = float(last.std(ddof=1) / last.mean())
            noise = float(np.mean(list(noises.values()))) if noises else None
            out.append({"task": task, "metric": metric, "signal_relative_dispersion": signal,
                        "models_in_signal": len(present), "noise_mean_relative_sd_last3": noise,
                        "runs_in_noise": len(noises), "snr": signal / noise if noise else None})
        return out


# ---------------------------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------------------------
def pct(value, task):
    return "{:.4f}".format(value) if task == "bpb" else "{:.2f}".format(100 * value)


def gap_text(value, ci, task):
    scale, unit = (1, "") if task == "bpb" else (100, " pp")
    return "{:+.{d}f} [{:+.{d}f}, {:+.{d}f}]{}".format(scale * value, scale * ci[0], scale * ci[1], unit,
                                                     d=4 if task == "bpb" else 2)


def markdown(results, store, plan):
    lines = ["# RQ4.1 final analysis", "",
             "Generated from {} checkpoints. Intervals: 95% percentile bootstrap, {:,} replicates, seed {}; "
             "MMLU resampled within subject, bits per byte by window. Plan: `rq41/analysis_plan_v1.json` "
             "(decision log d-02 to d-11).".format(len(store.checkpoints), plan["replicates"], plan["bootstrap_seed"]), ""]
    if store.notes:
        lines += ["**Notes from extraction**", ""] + ["- " + n for n in store.notes] + [""]
    for name, h1 in results["h1"].items():
        lines += ["## H1 and seed noise: {} ({})".format(name, h1["role"]), "",
                  "Earlier step {} vs later step {} within each seed; spread = range of the three later scores. "
                  "Holm-Bonferroni across the {} tested measures.".format(h1["earlier"], h1["later"], h1["family_size"]), "",
                  "| Measure | Later scores (s0, s1, s2) | Spread (range) | SD [95% CI] | Gap per seed [95% CI] | Holm p separates | Holm p within spread | Verdict |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for t in h1["tasks"]:
            scores = ", ".join(pct(v, t["task"]) for v in t["later_scores"])
            sd = "{} [{}, {}]".format(pct(t["spread_sd"], t["task"]), pct(t["spread_sd_ci95"][0], t["task"]),
                                      pct(t["spread_sd_ci95"][1], t["task"]))
            gaps = "<br>".join(gap_text(s["gap"], s["gap_ci95"], t["task"]) for s in t["seeds"])
            lines.append("| {} {} | {} | {} | {} | {} | {:.4f} | {:.4f} | **{}** |".format(
                t["task"], t["metric"], scores, pct(t["spread_range"], t["task"]), sd, gaps,
                t["holm_p_separates"], t["holm_p_within_spread"], t["verdict"]))
        for m in h1["missing"]:
            lines.append("| {} | not tested: missing {} | | | | | | |".format(m["task"], ", ".join(m["checkpoints"])))
        lines.append("")
    for optimizer, tests in results["ladder"].items():
        lines += ["## Ladder ({}, final checkpoints, Holm across all steps)".format(optimizer), "",
                  "| Measure | 50M | 100M | 200M | 350M | Monotone (all steps improve, Holm p <= 0.05) |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for t in tests:
            if t["status"] != "tested":
                lines.append("| {} | missing {} | | | | |".format(t["task"], ", ".join(t["absent"])))
                continue
            cells = [pct(t["scores"][s], t["task"]) for s in ("50m", "100m", "200m", "350m")]
            lines.append("| {} {} | {} | {} |".format(t["task"], t["metric"], " | ".join(cells),
                                                    "yes" if t["monotone_improvement"] else "no"))
        lines.append("")
    lines += ["## Muon minus AdamW at each size (paired, Holm across all)", "",
              "| Size | Measure | AdamW | Muon | Muon minus AdamW [95% CI] (positive = Muon better) | Holm p |",
              "| --- | --- | --- | --- | --- | --- |"]
    for t in results["optimizers"]:
        lines.append("| {} | {} {} | {} | {} | {} | {:.4f} |".format(
            t["size"], t["task"], t["metric"], pct(t["adamw"], t["task"]), pct(t["muon"], t["task"]),
            gap_text(t["muon_minus_adamw"], t["ci95"], t["task"]), t["holm_p"]))
    lines += ["", "## H2: do scoring formats change rankings? (8 ladder finals)", "",
              "| Format pair | Kendall tau-b [95% CI] | Significant reversals | Verdict |", "| --- | --- | --- | --- |"]
    for r in results["h2"]:
        if r["status"] != "tested":
            lines.append("| {} | missing data | | |".format(r["name"]))
            continue
        tau = "{:.3f} [{}, {}]".format(r["kendall_tau_b"], *("{:.3f}".format(v) if v is not None else "n/a" for v in r["tau_ci95"]))
        lines.append("| {} | {} | {} | **{}** |".format(r["name"], tau, len(r["reversals"]), r["verdict"]))
    if results.get("lettered_bias"):
        lines += ["", "Lettered tasks (d-22): does each model just repeat one letter? Descriptive, no test.", "",
                  "| Lettered task | Model | Acc | Chance | Most picked letter (share) | Always-that-letter acc |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for t in results["lettered_bias"]:
            for r in t["rows"]:
                lines.append("| {} | {} | {:.2f} | {:.2f} | {} ({:.1f}%) | {:.2f} |".format(
                    t["task"], r["model"], 100 * r["acc"], 100 * r["chance"], r["most_common_letter"],
                    100 * r["most_common_share"], 100 * r["always_that_letter_acc"]))
    h3 = results["h3"]
    lines += ["", "## H3: lettered MMLU vs 25% chance (TOST, margin 2 points, 90% interval)", "",
              "Gold letter shares: {}. {}.".format(
                  ", ".join("{} {:.1f}%".format(k, 100 * v) for k, v in h3["gold_letter_shares"].items()), h3["note"]), "",
              "| Checkpoint | Acc | 90% CI | Equivalent to chance | 95% CI excludes 25% | Most common predicted letter |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in h3["rows"]:
        lines.append("| {} | {:.2f} | [{:.2f}, {:.2f}] | {} | {} | {} ({:.1f}%) |".format(
            r["checkpoint"], 100 * r["acc"], 100 * r["ci90"][0], 100 * r["ci90"][1],
            "yes" if r["equivalent_to_chance"] else "no", "yes" if r["differs_from_chance"] else "no",
            r["most_common_letter"], 100 * r["most_common_share"]))
    lines += ["", "Every sub-1B checkpoint equivalent to chance: **{}**".format(
        "yes" if h3["every_checkpoint_equivalent"] else "no"), ""]
    gold = results.get("gold_logprob")
    if gold:
        lines += ["## Correct answer's log-probability (playbook phase 3, step 4; descriptive)", "",
                  "Change from the earlier to the later checkpoint within each seed, on identical questions. Share: the "
                  "correct answer's probability among the options (softmax over their log-likelihoods), the fairer "
                  "measure of preferring the right answer. Log-prob: mean log-likelihood of the correct answer (nats, "
                  "summed over its tokens), which also rises when text in general becomes more likely and is larger for "
                  "long answers. 95% bootstrap intervals against zero, not against seed spread; not part of the H1 family.", ""]
        for name, rows in gold["seed_sets"].items():
            if not rows:
                continue
            lines += ["**{}**".format(name), "",
                      "| Task | Accuracy change per seed (points) | Share change per seed [95% CI] (points) | Share rises in every seed | Log-prob change per seed [95% CI] |",
                      "| --- | --- | --- | --- | --- |"]
            for r in rows:
                acc = ", ".join("{:+.2f}".format(100 * v) for v in r["accuracy_change"]) if r["accuracy_change"] else "n/a"
                lp = "<br>".join("{:+.3f} [{}, {}]".format(s["logprob_change"], *("{:+.3f}".format(v) if v is not None else "n/a"
                                                                                  for v in s["logprob_change_ci95"])) for s in r["seeds"])
                sh = "<br>".join("{:+.2f} [{}, {}]".format(100 * s["share_change"], *("{:+.2f}".format(100 * v) if v is not None else "n/a"
                                                                                 for v in s["share_change_ci95"]))
                                 if s["share_change"] is not None else "n/a" for s in r["seeds"])
                rises = "n/a" if r["share_rises_in_every_seed"] is None else "yes" if r["share_rises_in_every_seed"] else "no"
                lines.append("| {} | {} | {} | {} | {} |".format(r["task"], acc, sh, rises, lp))
            lines.append("")
    lines += [
        "## Signal to noise (Heineman et al. 2025)", "",
        "Signal: relative dispersion of the ladder finals. Noise: mean relative SD over each run's last 3 evaluated checkpoints.", "",
        "| Measure | Signal | Noise (runs) | SNR |", "| --- | --- | --- | --- |"]
    for s in results["snr"]:
        noise = "{:.4f} ({})".format(s["noise_mean_relative_sd_last3"], s["runs_in_noise"]) if s["noise_mean_relative_sd_last3"] else "not available yet"
        lines.append("| {} {} | {:.4f} | {} | {} |".format(s["task"], s["metric"], s["signal_relative_dispersion"], noise,
                                                         "{:.1f}".format(s["snr"]) if s["snr"] else "-"))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True, help="folder holding the result batches")
    ap.add_argument("--out", required=True, help="new folder for the analysis")
    ap.add_argument("--plan", default=str(ROOT / "rq41/analysis_plan_v1.json"))
    ap.add_argument("--replicates", type=int, help="override for quick checks only; reported results use the plan")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path(args.plan).read_text())
    if args.replicates:
        plan["replicates"] = args.replicates
    store = extract(args.outputs)
    print("found {} checkpoints; notes: {}".format(len(store.checkpoints), len(store.notes)), flush=True)
    analysis = Analysis(store, plan)
    results = {"plan_file_sha256": file_sha256(args.plan), "replicates": plan["replicates"],
               "checkpoints": store.checkpoints, "notes": store.notes,
               "protocol_groups": {f: {d: sorted(c) for d, c in g.items()} for f, g in store.protocols.items()},
               "h1": {name: analysis.seed_set(name) for name in plan["seed_sets"]},
               "ladder": analysis.ladder(), "optimizers": analysis.optimizers(), "h2": analysis.h2(),
               "lettered_bias": analysis.lettered_bias(), "gold_logprob": analysis.gold_logprob(),
               "h3": analysis.h3(), "snr": analysis.snr()}
    rows = analysis.scores()
    with (out / "scores.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "results.json", finite(results))
    report = markdown(results, store, plan)
    (out / "summary.md").write_text(report)
    print(report, flush=True)
    print("wrote {}".format(out), flush=True)


if __name__ == "__main__":
    main()
