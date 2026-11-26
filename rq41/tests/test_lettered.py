"""Checks for the lettered h2 tasks (decision log d-22): prompts, the cloze-twin check, the job stage,
and the analysis pairing lettered answers with cloze answers on a synthetic tree with planted answers.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from gw1b.rq41_records import digest
from rq41 import final_analysis as fa
from rq41 import lettered, suite
from rq41.tests import test_final_analysis as tfa

spec = importlib.util.spec_from_file_location("lettered_utils", str(lettered.TASK_DIR / "utils.py"))
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)


class PromptTests(unittest.TestCase):
    def test_arc_uses_position_letters_even_with_numeric_labels(self):
        doc = {"question": " Which is a gas? ", "choices": {"text": ["ice", "steam", "rock"], "label": ["1", "2", "3"]},
               "answerKey": "2"}
        self.assertEqual(utils.arc_text(doc), "Which is a gas?\nA. ice\nB. steam\nC. rock\nAnswer:")
        self.assertEqual(utils.arc_letters(doc), ["A", "B", "C"])
        self.assertEqual(utils.arc_gold(doc), 1)
        five = {"question": "q", "choices": {"text": list("vwxyz"), "label": list("ABCDE")}, "answerKey": "E"}
        self.assertEqual(utils.arc_letters(five), list("ABCDE"))
        self.assertEqual(utils.arc_gold(five), 4)
        with self.assertRaises(ValueError):
            utils.arc_letters({"question": "q", "choices": {"text": list("uvwxyz"), "label": list("ABCDEF")}})

    def test_piqa_and_hellaswag_layout(self):
        piqa = {"goal": "Open a jar", "sol1": "twist the lid", "sol2": "lick the lid", "label": 0}
        self.assertEqual(utils.piqa_text(piqa), "Goal: Open a jar\nWhich solution is better?\nA. twist the lid\n"
                                                "B. lick the lid\nAnswer:")
        self.assertEqual((utils.piqa_letters(piqa), utils.piqa_gold(piqa)), (["A", "B"], 0))
        hs = {"query": "Cooking: a man stirs", "choices": ["a.", "b.", "c.", "d."], "gold": 3}
        self.assertTrue(utils.hellaswag_text(hs).startswith("Context: Cooking: a man stirs\nWhich ending is most plausible?\nA. a."))
        self.assertEqual((utils.hellaswag_letters(hs), utils.hellaswag_gold(hs)), (list("ABCD"), 3))

    def test_files_are_marked_as_hans(self):
        self.assertEqual(lettered.TASK_DIR.name, "lettered_tasks_hc")
        for name in lettered.LETTERED_TASKS:
            self.assertTrue(name.startswith("rq41_hc_") and name.endswith("_lettered"), name)
        for path in lettered.task_files():
            text = path.read_text()
            self.assertIn("Han Chen", text, path.name)
            self.assertIn("not Robel's lettered task files", text.replace("NOT", "not"), path.name)
        revisions = json.loads((Path(fa.ROOT) / "rq41/lettered_revisions.json").read_text())
        self.assertIn("Han Chen", revisions["author"])
        with self.assertRaises(ValueError):  # names outside Han's set are refused before anything loads
            lettered.prepare(["arc_easy_mc"], {}, {})

    def test_task_files_and_revisions_agree(self):
        names = sorted(p.stem for p in lettered.TASK_DIR.glob("*.yaml"))
        self.assertEqual(names, sorted(lettered.LETTERED_TASKS))
        revisions = json.loads((Path(fa.ROOT) / "rq41/lettered_revisions.json").read_text())
        self.assertEqual(set(revisions["expected_examples"]), set(lettered.LETTERED_TASKS))
        pilot = json.loads((Path(fa.ROOT) / "rq41/pilot_revisions.json").read_text())
        v1 = json.loads((Path(fa.ROOT) / "rq41/suite_v1_revisions.json").read_text())
        commits = revisions["dataset_commits"]
        self.assertEqual(commits["Rowan/hellaswag"], pilot["hellaswag"])  # same data as the cloze scores
        self.assertEqual(commits["baber/piqa"], pilot["piqa"])
        self.assertEqual(commits["allenai/ai2_arc"], pilot["arc_easy"])
        self.assertEqual(commits["allenai/ai2_arc"], v1["dataset_commits"]["allenai/ai2_arc"])
        for name, n in revisions["expected_examples"].items():
            twin = lettered.TWINS[name]
            self.assertEqual(n, fa.CORE3_COUNTS.get(twin, v1["expected_examples"].get(twin)))
        for name in lettered.LETTERED_TASKS:
            text = (lettered.TASK_DIR / (name + ".yaml")).read_text()
            self.assertIn("task: " + name, text)
            self.assertIn('description: "The following are multiple choice questions (with answers).\\n\\n"', text)


def fake_task(docs, **config):
    base = {"dataset_path": "allenai/ai2_arc", "dataset_name": "ARC-Easy", "dataset_kwargs": None,
            "test_split": "test", "validation_split": "validation"}
    base.update(config)
    return types.SimpleNamespace(config=types.SimpleNamespace(**base), eval_docs=docs, has_test_docs=lambda: True)


class TwinTests(unittest.TestCase):
    docs = [{"question": "q{}".format(i), "answerKey": "A"} for i in range(5)]

    def test_identical_documents_pass(self):
        self.assertEqual(lettered.check_twin("rq41_hc_arc_easy_lettered", fake_task(self.docs), fake_task(list(self.docs))),
                         digest([digest(d) for d in self.docs]))

    def test_any_difference_stops_the_run(self):
        name = "rq41_hc_arc_easy_lettered"
        with self.assertRaisesRegex(ValueError, "dataset_name"):
            lettered.check_twin(name, fake_task(self.docs, dataset_name="ARC-Challenge"), fake_task(self.docs))
        changed = self.docs[:4] + [{"question": "other", "answerKey": "A"}]
        with self.assertRaisesRegex(ValueError, "1 of 5 documents differ"):
            lettered.check_twin(name, fake_task(changed), fake_task(self.docs))
        with self.assertRaisesRegex(ValueError, "documents differ"):
            lettered.check_twin(name, fake_task(self.docs[::-1]), fake_task(self.docs))
        with self.assertRaisesRegex(ValueError, "documents differ"):
            lettered.check_twin(name, fake_task(self.docs[:4]), fake_task(self.docs))


class StageTests(unittest.TestCase):
    def test_lettered_stage_only_when_listed(self):
        from rq41.suite_job import DEFAULT_STAGES, parse_stages
        self.assertEqual(parse_stages(DEFAULT_STAGES, True), ["restore", "core3", "suite", "bpb"])
        self.assertEqual(parse_stages("restore,lettered", False), ["restore", "lettered"])
        self.assertEqual(parse_stages("restore,bpb,lettered", False), ["restore", "lettered", "bpb"])

    def test_plan_matches_ladder(self):
        plan = json.loads((Path(fa.ROOT) / "rq41/analysis_plan_v1.json").read_text())
        rows = [line.split() for line in (Path(fa.ROOT) / "rq41/ops/plans/suite-p5-lettered.tsv").read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        self.assertEqual({(r[1], int(r[2])) for r in rows}, {(r, s) for v in plan["ladder"].values() for _, r, s in v})
        self.assertTrue(all(r[3] == "no" and r[5] == "restore,lettered" for r in rows))


LETTERED_SOURCES = {"rq41_hc_arc_easy_lettered": ("arc_easy", tfa.COUNTS["arc_easy"]),
                    "rq41_hc_piqa_lettered": ("piqa", tfa.COUNTS["piqa"]),
                    "rq41_hc_hellaswag_lettered": ("hellaswag", tfa.COUNTS["hellaswag"]),
                    "rq41_hc_arc_challenge_lettered": ("arc_challenge", tfa.SUITE_SIZES["arc_challenge"])}


def write_lettered(folder, run, step, quality, params, doc_task=None):
    """lettered bundle on the same synthetic documents as the cloze bundles.

    hellaswag lettered falls as quality rises (a planted ranking reversal); arc_easy lettered follows
    the cloze ranking; piqa and arc_challenge always answer A.
    """
    Path(folder).mkdir(parents=True)
    records, layout = [], {}
    for task, (twin, n) in LETTERED_SOURCES.items():
        gold = np.array([i % 4 for i in range(n)]) if twin != "piqa" else np.array([i % 2 for i in range(n)])
        if twin == "hellaswag":
            right = tfa.correct(n, 0.9 - 0.5 * quality).astype(bool)
        elif twin == "arc_easy":
            right = tfa.correct(n, 0.25 + 0.5 * quality).astype(bool)
        else:
            right = gold == 0
        options = 2 if twin == "piqa" else 4
        layout[task] = {"group": task, "subject": None, "examples": n}
        for i in range(n):
            doc = {"task": doc_task or twin, "i": i}
            predicted = int(gold[i]) if right[i] else (int(gold[i]) + 1) % options
            if twin in ("piqa", "arc_challenge"):
                predicted = 0
            records.append({"task": task, "group": task, "subject": None, "example_id": str(i), "doc": doc,
                            "content_hash": digest(doc), "metrics": {"acc": float(predicted == gold[i])},
                            "prediction": {"acc": predicted}, "gold": {"index": int(gold[i])},
                            "candidates": [{}] * options})
    suite.write_bundle(folder, {}, records, {"synthetic": False, "model": tfa.model(run, step, params),
                                             "protocol": {"batch_size": 4, "format": "lettered"}, "layout": layout})


def ladder_quality():
    sizes = {"50m": (0.1, 50_000_000), "100m": (0.35, 100_000_000), "200m": (0.5, 200_000_000), "350m": (0.7, 350_000_000)}
    for optimizer, entries in tfa.PLAN["ladder"].items():
        for size, run, step in entries:
            yield optimizer, size, run, step, sizes[size]


class LetteredAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "rq41_outputs"
        tfa.build_tree(cls.root)
        for optimizer, size, run, step, (quality, params) in ladder_quality():
            write_lettered(cls.root / "suite-p5-lettered-test" / "let-{}-{}".format(optimizer, size) / "lettered",
                           run, step, quality, params)
        cls.patch = mock.patch.object(fa, "CORE3_COUNTS", tfa.COUNTS)
        cls.patch.start()
        cls.store = fa.extract(cls.root)
        cls.analysis = fa.Analysis(cls.store, dict(tfa.PLAN, replicates=2000))

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.tmp.cleanup()

    def test_lettered_bundles_attach_to_existing_checkpoints(self):
        self.assertEqual(len(self.store.checkpoints), 6 + 6 + 3 + 4)  # no new checkpoints, only a new family
        for name in lettered.LETTERED_TASKS:
            self.assertIn(name, self.store.questions)
        with_lettered = [c for c, v in self.store.checkpoints.items() if "lettered" in v["sources"]]
        self.assertEqual(len(with_lettered), 8)
        self.assertNotIn("lettered", self.store.protocols.get("suite", {}))
        self.assertEqual(len(self.store.protocols["lettered"]), 1)

    def test_h2_lettered_pairs(self):
        results = {r["name"]: r for r in self.analysis.h2()}
        self.assertEqual(len(results), 10)
        for task in ("arc_easy", "arc_challenge", "piqa", "hellaswag"):
            self.assertEqual(results[task + " lettered vs cloze"]["status"], "tested", task)
        hellaswag = results["hellaswag lettered vs cloze"]
        self.assertEqual(hellaswag["verdict"], "supported (significant reversal)")
        self.assertLess(hellaswag["kendall_tau_b"], 0)
        self.assertGreater(results["arc_easy lettered vs cloze"]["kendall_tau_b"], 0)
        self.assertNotEqual(results["piqa lettered vs cloze"]["verdict"], "supported (significant reversal)")

    def test_letter_bias_reading_aid(self):
        bias = {t["task"]: t for t in self.analysis.lettered_bias()}
        self.assertEqual(set(bias), set(lettered.LETTERED_TASKS))
        piqa = bias["rq41_hc_piqa_lettered"]["rows"]
        self.assertEqual(len(piqa), 8)
        for row in piqa:
            self.assertEqual((row["most_common_letter"], row["most_common_share"]), ("A", 1.0))
            self.assertAlmostEqual(row["acc"], row["always_that_letter_acc"])
            self.assertAlmostEqual(row["chance"], 0.5)
        report = fa.markdown({**self.full_results(), "lettered_bias": self.analysis.lettered_bias()}, self.store, tfa.PLAN)
        self.assertIn("hellaswag lettered vs cloze", report)
        self.assertIn("Always-that-letter acc", report)

    def full_results(self):
        a = self.analysis
        return {"h1": {n: a.seed_set(n) for n in tfa.PLAN["seed_sets"] if n != "secondary_e6_2b_branches"},
                "ladder": a.ladder(), "optimizers": a.optimizers(), "h2": a.h2(), "h3": a.h3(), "snr": a.snr()}

    def test_documents_that_differ_from_cloze_stop_the_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            tfa.build_tree(root)
            for optimizer, size, run, step, (quality, params) in ladder_quality():
                write_lettered(root / "p5" / "let-{}-{}".format(optimizer, size) / "lettered", run, step, quality, params,
                               doc_task="something else")
            analysis = fa.Analysis(fa.extract(root), dict(tfa.PLAN, replicates=200))
            with self.assertRaisesRegex(ValueError, "documents differ"):
                analysis.h2()


if __name__ == "__main__":
    unittest.main()
