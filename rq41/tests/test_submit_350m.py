"""Offline checks for checkpoint selection before a 350M job is submitted."""
import json
from pathlib import Path
import tempfile
import unittest
import copy
from unittest.mock import patch

from rq41.submit_350m import inspect_run, match_intervals, main


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        (self.run / "config.yaml").write_text("synthetic test configuration")
        self.summary = {"finished": True, "n_params": 354000000, "step": 6500, "tokens": 65000}
        self.save_summary()
        for step in (6000, 6250, 6500):
            path = self.run / "checkpoints" / str(step) / "meta"
            path.mkdir(parents=True)
            (path / "metadata").write_text(json.dumps({"step": step, "tokens_seen": step * 10}))

    def save_summary(self):
        (self.run / "summary.json").write_text(json.dumps(self.summary))

    def test_retained_interval(self):
        plan = inspect_run(self.run)
        self.assertEqual(plan["early"]["step"], 6000)
        self.assertEqual(plan["late"]["step"], 6500)

    def test_incomplete_training(self):
        self.summary["finished"] = False
        self.save_summary()
        with self.assertRaisesRegex(ValueError, "finished"):
            inspect_run(self.run)

    def test_wrong_model_size(self):
        self.summary["n_params"] = 100092672
        self.save_summary()
        with self.assertRaisesRegex(ValueError, "350M"):
            inspect_run(self.run)

    def test_final_metadata_missing(self):
        (self.run / "checkpoints/6500/meta/metadata").unlink()
        with self.assertRaisesRegex(ValueError, "Final retained"):
            inspect_run(self.run)

    def test_token_mismatch(self):
        self.summary["tokens"] = 123
        self.save_summary()
        with self.assertRaisesRegex(ValueError, "Final retained"):
            inspect_run(self.run)

    def test_shared_interval_skips_unmatched_earliest(self):
        adamw = inspect_run(self.run)
        muon = copy.deepcopy(adamw)
        muon["retained_checkpoints"] = muon["retained_checkpoints"][1:]
        match_intervals([adamw, muon])
        self.assertEqual(adamw["early"], {"step": 6250, "tokens": 62500})
        self.assertEqual(adamw["early"], muon["early"])

    def test_different_final_tokens_rejected(self):
        adamw = inspect_run(self.run)
        muon = copy.deepcopy(adamw)
        muon["late"]["tokens"] += 1
        with self.assertRaisesRegex(ValueError, "shared final"):
            match_intervals([adamw, muon])

    def test_one_common_checkpoint_rejected(self):
        adamw = inspect_run(self.run)
        muon = copy.deepcopy(adamw)
        muon["retained_checkpoints"] = [muon["late"]]
        with self.assertRaisesRegex(ValueError, "earlier matching"):
            match_intervals([adamw, muon])

    def test_invalid_second_run_prevents_submission(self):
        with patch("rq41.submit_350m.inspect_run", side_effect=[inspect_run(self.run), ValueError("unfinished muon")]), \
                patch("rq41.submit_350m.subprocess.check_output") as submit:
            with self.assertRaises(SystemExit) as result:
                main(["--optimizer", "both", "--submit"])
            self.assertEqual(result.exception.code, 2)
            submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
