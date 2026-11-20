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

    def test_run_alias_survives_selection_and_submission(self):
        alias = self.run / "scratch-alias"
        alias.symlink_to(self.run, target_is_directory=True)
        plan = inspect_run(alias)
        self.assertEqual(plan["run"], str(alias))
        with patch("rq41.submit_350m.inspect_run", return_value=plan), \
                patch("rq41.submit_350m.subprocess.check_output", side_effect=["", "123\n"]) as submit, \
                patch("rq41.submit_350m.tempfile.mkdtemp", return_value=str(self.run)), \
                patch("rq41.submit_350m.Path.mkdir"), patch("builtins.print"), \
                patch.dict("os.environ", {"USER": "synthetic-test"}):
            main(["--submit"])
        self.assertIn(str(alias), submit.call_args_list[-1].args[0])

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

    def test_submission_records_both_jobs_with_compatible_subprocess_options(self):
        plan = inspect_run(self.run)
        with patch("rq41.submit_350m.inspect_run", side_effect=[copy.deepcopy(plan), copy.deepcopy(plan)]), \
                patch("rq41.submit_350m.subprocess.check_output", side_effect=["", "123\n", "124\n"]) as submit, \
                patch("rq41.submit_350m.tempfile.mkdtemp", return_value=str(self.run)), \
                patch("rq41.submit_350m.Path.mkdir"), patch("builtins.print"), \
                patch.dict("os.environ", {"USER": "synthetic-test"}):
            main(["--optimizer", "both", "--submit"])
        self.assertEqual((self.run / "adamw-job_id.txt").read_text(), "123\n")
        self.assertEqual((self.run / "muon-job_id.txt").read_text(), "124\n")
        self.assertEqual(len(submit.call_args_list), 3)
        for call in submit.call_args_list:
            self.assertEqual(call.kwargs, {"universal_newlines": True})
        self.assertIn("--job-name=rq41-350m-muon", (self.run / "muon-command.txt").read_text())


if __name__ == "__main__":
    unittest.main()
