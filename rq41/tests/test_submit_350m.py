"""Offline checks for checkpoint selection before a 350M job is submitted."""
import json
from pathlib import Path
import tempfile
import unittest

from rq41.submit_350m import inspect_run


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


if __name__ == "__main__":
    unittest.main()
