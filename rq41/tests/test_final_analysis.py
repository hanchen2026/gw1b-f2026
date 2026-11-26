"""Checks for rq41.final_analysis on a synthetic results tree with planted, known answers.

The tree mirrors the real layout: wave-1 pair folders (early/, late/), suite job folders (core3/,
suite/, bpb/), plus a synthetic dry run and a 500-question bundle that must both be ignored.
"""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from gw1b.rq41_records import SCHEMA as CORE3_SCHEMA, canonical, digest, file_sha256
from rq41 import final_analysis as fa
from rq41 import suite

COUNTS = {"hellaswag": 200, "arc_easy": 120, "piqa": 120}
SUITE_SIZES = {"arc_challenge": 100, "winogrande": 100, "lambada_openai": 120}
SUBJECTS = {"alpha": 60, "beta": 50, "gamma": 40}
E6 = ["team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s{}".format(s) for s in range(3)]
E1B = ["team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s{}".format(s) for s in range(3)]
PLAN = json.loads((Path(fa.ROOT) / "rq41/analysis_plan_v1.json").read_text())


def correct(n, share, offset=0):
    """deterministic 0/1 vector with round(share * n) ones, rotated by offset."""
    ones = int(round(share * n))
    vector = np.array([1] * ones + [0] * (n - ones), dtype=int)
    return np.roll(vector, offset)


def candidates(i, quality, options, gold):
    """planted answer log-likelihoods: the correct answer gets likelier as quality rises, others stay put."""
    lls = [-3.0 - 0.01 * ((i + k) % 5) for k in range(options)]
    lls[gold] = -4.0 + 2.0 * quality - 0.01 * (i % 7)
    return [{"loglikelihood": v} for v in lls]


def model(run, step, params=100_000_000):
    return {"run_name": run, "loaded_step": step, "training_tokens": step * 1000, "n_params": params}


def write_core3(folder, run, step, quality, params, flip=False):
    """three-task v1 bundle; hellaswag and arc_easy rise with quality, piqa is noisy."""
    folder.mkdir(parents=True)
    rows = []
    for task, n in COUNTS.items():
        if task == "piqa":
            acc = np.random.default_rng(abs(hash((run, step))) % 2**32).integers(0, 2, n)
            norm = acc
        else:
            acc = correct(n, 0.2 + 0.5 * quality)
            norm = correct(n, 0.25 + 0.5 * quality)
            if task == "arc_easy" and flip:
                acc, norm = correct(n, 0.9 - 0.5 * quality), correct(n, 0.25 + 0.5 * quality)
        for i in range(n):
            doc = {"task": task, "i": i}
            options = 2 if task == "piqa" else 4
            rows.append({"schema": CORE3_SCHEMA, "task": task, "example_id": str(i), "content_hash": digest(doc),
                         "metrics": {"acc,none": float(acc[i]), "acc_norm,none": float(norm[i])},
                         "gold": {"index": i % options}, "candidates": candidates(i, quality, options, i % options)})
    with (folder / "records.jsonl").open("w") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")
    (folder / "manifest.json").write_text(json.dumps({
        "schema": CORE3_SCHEMA, "synthetic": False, "expected_counts": COUNTS, "model": model(run, step, params),
        "protocol": {"batch_size": 2}, "files": {"records.jsonl": file_sha256(folder / "records.jsonl")}}))


def write_suite(folder, run, step, quality, params, synthetic=False):
    """suite bundle: lambada rises with quality, the rest stay flat; lettered mmlu always answers A."""
    folder.mkdir(parents=True)
    records, layout = [], {}
    for task, n in SUITE_SIZES.items():
        flat = task != "lambada_openai"
        acc = correct(n, 0.5 if task == "winogrande" else 0.22 if flat else 0.1 + 0.5 * quality)
        metrics = ["acc", "acc_norm"] if task == "arc_challenge" else ["acc"]
        layout[task] = {"group": task, "subject": None, "examples": n}
        for i in range(n):
            doc = {"task": task, "i": i}
            options = {"arc_challenge": 4, "winogrande": 2, "lambada_openai": 1}[task]
            records.append({"task": task, "group": task, "subject": None, "example_id": str(i), "doc": doc,
                            "content_hash": digest(doc), "metrics": {m: float(acc[i]) for m in metrics},
                            "prediction": {"acc": 0}, "gold": {"index": 0},
                            "candidates": candidates(i, quality, options, 0)})
    for group, leaf_suffix in (("mmlu", ""), ("mmlu_continuation", "_continuation")):
        for subject, n in SUBJECTS.items():
            leaf = "mmlu_{}{}".format(subject, leaf_suffix)
            layout[leaf] = {"group": group, "subject": subject, "examples": n}
            gold = np.array([0 if i % 9 < 2 else 1 + i % 3 for i in range(n)])  # about 22% of answers are A
            for i in range(n):
                doc = {"subject": subject, "i": i}
                if group == "mmlu":
                    metrics, prediction = {"acc": float(gold[i] == 0)}, {"acc": 0}
                else:
                    value = float((i + int(10 * quality)) % 4 == 0)
                    metrics, prediction = {"acc": value, "acc_norm": value}, {"acc": 0}
                records.append({"task": leaf, "group": group, "subject": subject, "example_id": str(i), "doc": doc,
                                "content_hash": digest(doc), "metrics": metrics, "prediction": prediction,
                                "gold": {"index": int(gold[i])}, "candidates": candidates(i, quality, 4, int(gold[i]))})
    suite.write_bundle(folder, {}, records, {"synthetic": synthetic, "model": model(run, step, params),
                                             "protocol": {"batch_size": 4}, "layout": layout})


def write_bpb(folder, run, step, quality, params):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(7)
    base = rng.uniform(2.0, 3.0, 400)
    with (folder / "records.jsonl").open("w") as stream:
        for i in range(400):
            nats = (1.4 - 0.4 * quality) * base[i] * 1000
            stream.write(json.dumps({"window": i, "nats": nats, "bytes": 1000 * base[i] / math.log(2) * 0 + 1000,
                                     "tokens_sha256": "w{}".format(i)}) + "\n")
    (folder / "summary.json").write_text(json.dumps({"model": model(run, step, params), "protocol": {"batch_size": 1}}))


def job(root, label, run, step, quality, params=100_000_000, core3=True, flip=False):
    folder = root / "suite-p1-core-test" / label
    if core3:
        write_core3(folder / "core3", run, step, quality, params, flip)
    write_suite(folder / "suite", run, step, quality, params)
    write_bpb(folder / "bpb", run, step, quality, params)


def build_tree(root):
    for s, run in enumerate(E6):
        job(root, "e6-s{}-7630".format(s), run, 7630, 0.3)
        job(root, "e6-s{}-11444".format(s), run, 11444, 0.6)
    for s, run in enumerate(E1B):
        for step, quality in ((2000, 0.2), (3814, 0.35)):
            write_core3(root / "full3-all-test" / "100m-s{}".format(s) / ("early" if step == 2000 else "late"),
                        run, step, quality, 100_000_000)
            job(root, "e1b-s{}-{}".format(s, step), run, step, quality, core3=False)
    sizes = {"50m": 50_000_000, "100m": 100_000_000, "200m": 200_000_000, "350m": 350_000_000}
    for optimizer, entries in PLAN["ladder"].items():
        for size, run, step in entries:
            if run in E1B:
                continue
            quality = {"50m": 0.1, "100m": 0.35, "200m": 0.5, "350m": 0.7}[size]
            job(root, "{}-{}".format(optimizer, size), run, step, quality, sizes[size], flip=(optimizer == "muon"))
    # these must be ignored: a synthetic dry run and a 500-question bundle
    write_suite(root / "suite-dryrun-test", "fake-lm-dry-run", 0, 0.5, 1, synthetic=True)
    with mock.patch.dict(COUNTS, {"hellaswag": 50}):
        write_core3(root / "three-seeds-500" / "seed0" / "early", E1B[0], 2000, 0.2, 100_000_000)


class FinalAnalysisTests(unittest.TestCase):
    def test_gold_logprob_shows_learning_where_accuracy_is_flat(self):
        gold = self.analysis.gold_logprob()
        rows = {r["task"]: r for r in gold["seed_sets"]["primary_e6_adamw"]}
        winogrande = rows["winogrande"]
        self.assertEqual(winogrande["accuracy_change"], [0.0, 0.0, 0.0])  # planted: accuracy flat
        self.assertTrue(winogrande["logprob_rises_in_every_seed"])      # planted: correct answer likelier
        for seed in winogrande["seeds"]:
            self.assertAlmostEqual(seed["logprob_change"], 2.0 * (0.6 - 0.3))
            self.assertGreater(seed["share_change"], 0)
        lambada = rows["lambada_openai"]
        self.assertIsNone(lambada["seeds"][0]["share_change"])  # single target: no option share
        self.assertIn("mmlu", rows)
        ladder = {r["task"]: r for r in gold["ladder"]["adamw"]}
        values = [ladder["hellaswag"]["mean_logprob"][s] for s in ("50m", "100m", "200m", "350m")]
        self.assertEqual(values, sorted(values))

    def test_gold_scores_of_one_record(self):
        self.assertIsNone(fa.gold_scores({"metrics": {}}))
        ll, share = fa.gold_scores({"gold": {"index": 1}, "candidates": [{"loglikelihood": math.log(0.25)},
                                                                         {"loglikelihood": math.log(0.75)}]})
        self.assertAlmostEqual(ll, math.log(0.75))
        self.assertAlmostEqual(share, 0.75)
        ll, share = fa.gold_scores({"gold": {"index": 0}, "candidates": [{"loglikelihood": -2.5}]})
        self.assertEqual(ll, -2.5)
        self.assertTrue(math.isnan(share))

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "rq41_outputs"
        build_tree(cls.root)
        cls.patch = mock.patch.object(fa, "CORE3_COUNTS", COUNTS)
        cls.patch.start()
        cls.store = fa.extract(cls.root)
        plan = dict(PLAN, replicates=2000)
        cls.analysis = fa.Analysis(cls.store, plan)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.tmp.cleanup()

    def test_extraction_ignores_dry_runs_and_partial_bundles(self):
        self.assertNotIn("fake-lm-dry-run@0", self.store.checkpoints)
        # e6 seeds 6, e1b seeds 6, adamw ladder 3 (its 100m model is e1b seed 0), muon ladder 4
        self.assertEqual(len(self.store.checkpoints), 6 + 6 + 3 + 4)
        e1b = self.store.checkpoints["{}@2000".format(E1B[0])]
        self.assertIn("full3-all-test", e1b["sources"]["core3"])
        self.assertEqual(set(self.store.questions), {"hellaswag", "arc_easy", "piqa", "arc_challenge", "winogrande",
                                                     "lambada_openai", "mmlu", "mmlu_continuation"})
        self.assertEqual(sorted(set(self.store.questions["mmlu"]["strata"])), ["alpha", "beta", "gamma"])

    def test_h1_verdicts_match_planted_effects(self):
        h1 = self.analysis.seed_set("primary_e6_adamw")
        verdicts = {t["task"]: t["verdict"] for t in h1["tasks"]}
        self.assertEqual(h1["family_size"], 8)
        for task in ("hellaswag", "arc_easy", "lambada_openai", "bpb"):
            self.assertEqual(verdicts[task], "separates", task)
        self.assertEqual(verdicts["winogrande"], "inconclusive")  # identical seeds: zero spread can never be "within"
        bpb = next(t for t in h1["tasks"] if t["task"] == "bpb")
        self.assertGreater(bpb["seeds"][0]["gap"], 0)  # improvement is reported as a positive gap

    def test_zero_gap_with_positive_spread_is_within_spread(self):
        store = self.store
        late = ["{}@11444".format(r) for r in E6]
        original = {c: store.values[(c, "winogrande", "acc")].copy() for c in late}
        try:
            for shift, c in enumerate(late):
                early = c.replace("@11444", "@7630")
                store.values[(c, "winogrande", "acc")] = np.roll(original[c], 0)
                store.values[(early, "winogrande", "acc")] = store.values[(c, "winogrande", "acc")].copy()
                n = len(original[c])
                store.values[(c, "winogrande", "acc")][n - shift * 5:n] = 1  # tail holds zeros; seeds now differ
                store.values[(early, "winogrande", "acc")][n - shift * 5:n] = 1
            entry = self.analysis._h1_task("t", "winogrande", "acc", [c.replace("@11444", "@7630") for c in late], late)
            self.assertGreater(entry["spread_range"], 0)
            self.assertLess(entry["p_within_spread"], 0.01)
        finally:
            for c in late:
                store.values[(c, "winogrande", "acc")] = original[c]
                store.values[(c.replace("@11444", "@7630"), "winogrande", "acc")] = original[c].copy()

    def test_ladder_monotone_and_h3_letter_bias(self):
        ladder = self.analysis.ladder()
        hellaswag = next(t for t in ladder["adamw"] if t["task"] == "hellaswag")
        self.assertTrue(hellaswag["monotone_improvement"])
        winogrande = next(t for t in ladder["adamw"] if t["task"] == "winogrande")
        self.assertFalse(winogrande["monotone_improvement"])
        h3 = self.analysis.h3()
        self.assertTrue(all(r["most_common_letter"] == "A" and r["most_common_share"] == 1.0 for r in h3["rows"]))
        self.assertAlmostEqual(h3["rows"][0]["acc"], h3["gold_letter_shares"]["A"], places=3)
        self.assertFalse(h3["every_checkpoint_equivalent"])

    def test_h2_detects_planted_reversal(self):
        results = {r["name"]: r for r in self.analysis.h2()}
        self.assertEqual(results["arc_easy raw vs normalized"]["verdict"], "supported (significant reversal)")
        self.assertEqual(results["hellaswag raw vs normalized"]["verdict"], "not supported")
        self.assertEqual(results["mmlu lettered vs cloze"]["status"], "tested")

    def test_end_to_end_writes_reports(self):
        out = Path(self.tmp.name) / "analysis"
        with contextlib.redirect_stdout(io.StringIO()):
            fa.main(["--outputs", str(self.root), "--out", str(out), "--replicates", "500"])
        report = (out / "summary.md").read_text()
        self.assertIn("## H1 and seed noise: primary_e6_adamw", report)
        self.assertIn("## H3", report)
        rows = (out / "scores.csv").read_text().splitlines()
        self.assertGreater(len(rows), 100)
        json.loads((out / "results.json").read_text())


class StatisticsTests(unittest.TestCase):
    def test_pattern_bootstrap_matches_row_resampling(self):
        rng = np.random.default_rng(3)
        matrix = rng.integers(0, 2, size=(300, 3))
        strata = np.array(["a"] * 100 + ["b"] * 200)
        fast = fa.resampled_means(matrix, strata, 20000, np.random.default_rng(1))
        slow = []
        idx_rng = np.random.default_rng(2)
        for _ in range(20000):
            rows = np.concatenate([idx_rng.integers(0, 100, 100), 100 + idx_rng.integers(0, 200, 200)])
            slow.append(matrix[rows].mean(0))
        slow = np.array(slow)
        np.testing.assert_allclose(fast.mean(0), slow.mean(0), atol=2e-3)
        np.testing.assert_allclose(fast.std(0), slow.std(0), rtol=0.05)

    def test_kendall_tau_b_matches_known_values(self):
        x = np.array([[1, 2, 3, 4, 5]], dtype=float)
        self.assertAlmostEqual(fa.kendall_tau_b(x, x)[0], 1.0)
        self.assertAlmostEqual(fa.kendall_tau_b(x, -x)[0], -1.0)
        # value from scipy.stats.kendalltau([1, 2, 2, 3], [1, 3, 2, 2]) (tau-b with ties) = 0.4
        self.assertAlmostEqual(fa.kendall_tau_b(np.array([[1, 2, 2, 3.0]]), np.array([[1, 3, 2, 2.0]]))[0], 0.4)

    def test_holm(self):
        self.assertEqual(fa.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(fa.holm([0.5, 0.9]), [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
