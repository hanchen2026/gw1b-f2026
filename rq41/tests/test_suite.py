"""Offline checks for suite records, dataset pinning, bundles, bootstrap and bits per byte.

The samples imitate lm-eval 0.4.13 logged samples (arguments, filtered_resps, per-question metrics,
target). Real harness structures are checked separately by the full-split fake-model dry run.
"""
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace

import numpy as np

from rq41 import suite, suite_analysis, bpb


def choice_task(name, delimiter=" "):
    config = SimpleNamespace(task=name, output_type="multiple_choice", target_delimiter=delimiter)
    return SimpleNamespace(config=config, multiple_input=False, multiple_target=False,
                           doc_to_choice=lambda doc: doc["choices"], doc_to_text=lambda doc: doc["q"])


def partial_task(name):
    config = SimpleNamespace(task=name, output_type="multiple_choice", target_delimiter=" ")
    return SimpleNamespace(config=config, multiple_input=True, multiple_target=False,
                           doc_to_choice=lambda doc: doc["options"], doc_to_text=lambda doc: doc["answer"])


def ll_task(name):
    config = SimpleNamespace(task=name, output_type="loglikelihood", target_delimiter="")
    return SimpleNamespace(config=config, multiple_input=False, multiple_target=False)


def choice_sample(i, choices, scores, gold, metrics=("acc", "acc_norm")):
    lls, norm = np.array(scores), np.array(scores) / np.array([float(len(c)) for c in choices])
    sample = {"doc_id": i, "doc": {"q": "question {}".format(i), "choices": choices}, "target": gold,
              "arguments": [["question {}\nAnswer:".format(i), " " + c] for c in choices],
              "filtered_resps": [[s, False] for s in scores], "filter": "none", "metrics": list(metrics),
              "doc_hash": "d", "prompt_hash": "p", "target_hash": "t"}
    if "acc" in metrics:
        sample["acc"] = float(int(np.argmax(lls)) == gold)
    if "acc_norm" in metrics:
        sample["acc_norm"] = float(int(np.argmax(norm)) == gold)
    return sample


def partial_sample(i, options, scores, gold):
    return {"doc_id": i, "doc": {"options": options, "answer": gold}, "target": "ends the sentence.",
            "arguments": [["The trophy did not fit because " + o, " was too big."] for o in options],
            "filtered_resps": [[s, False] for s in scores], "filter": "none", "metrics": ["acc"],
            "acc": float(int(np.argmax(scores)) == gold)}


def ll_sample(i, ll, greedy):
    return {"doc_id": i, "doc": {"text": "story {} ends with word".format(i)}, "target": " word",
            "arguments": [["story {} ends with".format(i), " word"]], "filtered_resps": [[ll, greedy]],
            "filter": "none", "metrics": ["perplexity", "acc"], "perplexity": ll, "acc": int(greedy)}


def layout_entry(group, kind, n, subject=None, delimiter=" "):
    return {"group": group, "subject": subject, "record_type": kind, "split": "test", "examples": n,
            "dataset_path": "x/y", "target_delimiter": delimiter}


def harness(samples):
    """raw result shaped like simple_evaluate(log_samples=True) for the given samples."""
    results, counts = {}, {}
    for task, rows in samples.items():
        counts[task] = {"original": len(rows), "effective": len(rows)}
        results[task] = {}
        for metric in rows[0]["metrics"]:
            if metric == "perplexity":
                results[task]["perplexity,none"] = math.exp(-sum(r["perplexity"] for r in rows) / len(rows))
            else:
                results[task][metric + ",none"] = sum(r[metric] for r in rows) / len(rows)
    return {"samples": samples, "results": results, "n-samples": counts}


def toy_suite(shift=0.0):
    """two mmlu subjects, one winogrande-like and one lambada-like task."""
    tasks = {"mmlu_a": choice_task("mmlu_a"), "mmlu_b": choice_task("mmlu_b"),
             "winogrande": partial_task("winogrande"), "lambada_openai": ll_task("lambada_openai")}
    letters = ["A", "B", "C", "D"]
    samples = {
        "mmlu_a": [choice_sample(i, letters, [-1.0 - ((i + k) % 4) - shift * (k == 1) for k in range(4)], i % 4, ("acc",)) for i in range(6)],
        "mmlu_b": [choice_sample(i, letters, [-2.0 - ((i * k) % 3) + shift * (k == 2) for k in range(4)], 2, ("acc",)) for i in range(5)],
        "winogrande": [partial_sample(i, ["Ann", "Bob"], [-3.0 - (i % 2), -3.5 + shift], i % 2) for i in range(4)],
        "lambada_openai": [ll_sample(i, -1.5 - i / 10, i % 2 == 0) for i in range(3)],
    }
    layout = {"mmlu_a": layout_entry("mmlu", "choice", 6, "a"), "mmlu_b": layout_entry("mmlu", "choice", 5, "b"),
              "winogrande": layout_entry("winogrande", "partial", 4),
              "lambada_openai": layout_entry("lambada_openai", "loglikelihood", 3, delimiter="")}
    return tasks, layout, harness(samples)


class ChoiceTests(unittest.TestCase):
    def test_character_normalization_uses_python_characters(self):
        sample = choice_sample(0, ["é", "long"], [-2.0, -3.0], 1)
        fields = suite.choice_fields(sample, ["é", "long"], " ", ["acc", "acc_norm"])
        self.assertEqual(fields["prediction"], {"acc": 0, "acc_norm": 1})
        self.assertEqual(fields["metrics"], {"acc": 0.0, "acc_norm": 1.0})

    def test_empty_choice_follows_numpy_division_and_does_not_crash(self):
        sample = choice_sample(0, ["", "xy"], [-1.0, -2.0], 1)
        fields = suite.choice_fields(sample, ["", "xy"], " ", ["acc", "acc_norm"])
        self.assertEqual(fields["prediction"]["acc_norm"], 1)
        self.assertIsNone(fields["candidates"][0]["character_normalized_score"])

    def test_harness_disagreement_is_an_error(self):
        sample = choice_sample(0, ["a", "bb"], [-1.0, -2.0], 0)
        sample["acc"] = 0.0
        with self.assertRaisesRegex(ValueError, "disagrees"):
            suite.choice_fields(sample, ["a", "bb"], " ", ["acc"])

    def test_request_text_must_match_choices(self):
        sample = choice_sample(0, ["a", "bb"], [-1.0, -2.0], 0)
        with self.assertRaisesRegex(ValueError, "layout"):
            suite.choice_fields(sample, ["a", "cc"], " ", ["acc"])

    def test_string_gold_is_mapped_to_its_index(self):
        sample = choice_sample(0, ["a", "bb"], [-1.0, -2.0], 0)
        sample["target"] = "a"
        self.assertEqual(suite.choice_fields(sample, ["a", "bb"], " ", ["acc"])["gold"]["index"], 0)


class OtherTypeTests(unittest.TestCase):
    def test_partial_evaluation_uses_context_scores_and_index_gold(self):
        fields = suite.partial_fields(partial_sample(0, ["Ann", "Bob"], [-4.0, -2.0], 1), ["Ann", "Bob"], 1, ["acc"])
        self.assertEqual(fields["metrics"], {"acc": 1.0})
        with self.assertRaisesRegex(ValueError, "layout"):
            bad = partial_sample(0, ["Ann", "Bob"], [-4.0, -2.0], 1)
            bad["arguments"][1][1] = " was small."
            suite.partial_fields(bad, ["Ann", "Bob"], 1, ["acc"])

    def test_loglikelihood_accuracy_is_the_greedy_flag(self):
        fields = suite.loglikelihood_fields(ll_sample(0, -1.25, True), ["perplexity", "acc"])
        self.assertEqual(fields["metrics"], {"acc": 1.0})
        bad = ll_sample(0, -1.25, True)
        bad["perplexity"] = -2.0
        with self.assertRaisesRegex(ValueError, "perplexity"):
            suite.loglikelihood_fields(bad, ["perplexity", "acc"])

    def test_record_type_rejects_generation(self):
        task = SimpleNamespace(config=SimpleNamespace(task="gsm8k", output_type="generate_until"),
                               multiple_input=False, multiple_target=False)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            suite.record_type(task)


class BundleTests(unittest.TestCase):
    def test_build_write_read_round_trip_and_tamper_detection(self):
        tasks, layout, raw = toy_suite()
        records = suite.build_records(raw, tasks, layout)
        self.assertEqual(len(records), 18)
        self.assertEqual({r["subject"] for r in records if r["group"] == "mmlu"}, {"a", "b"})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bundle"
            out.mkdir()
            suite.write_bundle(out, raw, records, {"synthetic": True, "model": {"run_name": "toy"},
                                                    "protocol": {"batch_size": 4}, "layout": layout})
            manifest, again = suite.read_bundle(out)
            self.assertEqual(len(again), 18)
            text = (out / "records.jsonl").read_text().replace("story 1", "story 9", 1)
            (out / "records.jsonl").write_text(text)
            with self.assertRaisesRegex(ValueError, "changed"):
                suite.read_bundle(out)

    def test_wrong_aggregate_and_duplicates_are_rejected(self):
        tasks, layout, raw = toy_suite()
        raw["results"]["mmlu_a"]["acc,none"] += 0.01
        with self.assertRaisesRegex(ValueError, "differs from harness"):
            suite.build_records(raw, tasks, layout)
        tasks, layout, raw = toy_suite()
        raw["samples"]["winogrande"][1]["doc_id"] = 0
        with self.assertRaisesRegex(ValueError, "duplicate"):
            suite.build_records(raw, tasks, layout)
        tasks, layout, raw = toy_suite()
        layout["lambada_openai"]["examples"] = 4
        with self.assertRaisesRegex(ValueError, "expected 4"):
            suite.build_records(raw, tasks, layout)


class PinningTests(unittest.TestCase):
    def test_every_download_is_pinned_and_unknown_repositories_fail(self):
        calls = []
        fake = types.ModuleType("datasets")
        fake.load_dataset = lambda path, name=None, **kw: calls.append((path, name, kw.get("revision"))) or "data"
        original = sys.modules.get("datasets")
        sys.modules["datasets"] = fake
        try:
            with suite.PinnedDatasets({"cais/mmlu": "c" * 40}) as pins:
                fake.load_dataset(path="cais/mmlu", name="anatomy")
                with self.assertRaisesRegex(ValueError, "no pinned commit"):
                    fake.load_dataset(path="other/repo", name=None)
                with self.assertRaisesRegex(ValueError, "requested revision"):
                    fake.load_dataset(path="cais/mmlu", name="anatomy", revision="main")
            self.assertEqual(calls, [("cais/mmlu", "anatomy", "c" * 40)])
            self.assertEqual(pins.calls[0]["revision"], "c" * 40)
            self.assertNotIn("pinned", fake.load_dataset.__name__)  # original restored after the block
        finally:
            if original is None:
                del sys.modules["datasets"]
            else:
                sys.modules["datasets"] = original


class StatisticsTests(unittest.TestCase):
    def test_stratified_bootstrap_estimate_and_determinism(self):
        strata = [np.array([1, 0, 1, 1]), np.array([0, 0, 1])]
        a = suite_analysis.stratified_mean_bootstrap(strata, replicates=2000)
        b = suite_analysis.stratified_mean_bootstrap(strata, replicates=2000)
        self.assertAlmostEqual(a["estimate"], 4 / 7)
        self.assertEqual(a, b)
        self.assertLessEqual(a["ci95"][0], a["estimate"])
        self.assertGreaterEqual(a["ci95"][1], a["estimate"])
        constant = suite_analysis.stratified_mean_bootstrap([np.ones(5), np.ones(3)], replicates=500)
        self.assertEqual(constant["ci95"], [1.0, 1.0])

    def test_ratio_bootstrap_bits_per_byte(self):
        nats = np.full(10, 2 * math.log(2))
        n_bytes = np.full(10, 2)
        result = suite_analysis.ratio_bootstrap(nats, n_bytes, nats * 0.5, n_bytes, replicates=300)
        self.assertAlmostEqual(result["a"]["estimate"], 1.0)
        self.assertAlmostEqual(result["difference_b_minus_a"]["estimate"], -0.5)
        self.assertAlmostEqual(bpb.bits_per_byte(nats, n_bytes), 1.0)

    def test_paired_compare_requires_same_questions_and_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders = []
            for name, shift in (("early", 0.0), ("late", 1.0)):
                tasks, layout, raw = toy_suite(shift)
                out = Path(tmp) / name / "suite"
                out.mkdir(parents=True)
                suite.write_bundle(out, raw, suite.build_records(raw, tasks, layout),
                                   {"synthetic": True, "model": {"run_name": name, "loaded_step": 1},
                                    "protocol": {"batch_size": 4}, "layout": layout})
                folders.append(Path(tmp) / name)
            with unittest.mock.patch("builtins.print"):
                report = suite_analysis.compare(folders[0], folders[1])
            groups = {(r["task"], r["metric"]) for r in report["results"]}
            self.assertEqual(groups, {("mmlu", "acc"), ("winogrande", "acc"), ("lambada_openai", "acc")})
            manifest = json.loads((folders[1] / "suite/manifest.json").read_text())
            manifest["protocol"]["batch_size"] = 2
            (folders[1] / "suite/manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "protocols differ"):
                suite_analysis.compare(folders[0], folders[1])


class BytesTests(unittest.TestCase):
    def test_piece_bytes_rules(self):
        pieces = ["<unk>", "<s>", "</s>", "<0x41>", "▁the", "é", "ing"]
        sp = SimpleNamespace(get_piece_size=lambda: len(pieces), id_to_piece=lambda i: pieces[i],
                             is_control=lambda i: i in (1, 2), is_unknown=lambda i: i == 0, is_byte=lambda i: i == 3)
        self.assertEqual(bpb.piece_bytes(sp).tolist(), [0, 0, 0, 1, 4, 2, 3])


class StageTests(unittest.TestCase):
    def test_stage_selection_for_reruns(self):
        from rq41.suite_job import parse_stages
        self.assertEqual(parse_stages("restore,core3,suite,bpb", True), ["restore", "core3", "suite", "bpb"])
        self.assertEqual(parse_stages("restore,core3,suite,bpb", False), ["restore", "suite", "bpb"])
        self.assertEqual(parse_stages("restore,suite", False), ["restore", "suite"])
        for bad, core3 in (("suite", False), ("restore,suite,suite", False), ("restore,eval", False), ("restore,suite", True)):
            with self.assertRaises(ValueError):
                parse_stages(bad, core3)


import unittest.mock  # noqa: E402  used by the compare test

if __name__ == "__main__":
    unittest.main()
