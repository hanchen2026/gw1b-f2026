"""Checks for rq41/ops/cost_table.py with a fake sacct and a fake outputs folder."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("cost_table", str(Path(__file__).resolve().parents[1] / "ops/cost_table.py"))
cost_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cost_table)

RUN = "team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s0"


def fake_sacct(ids):
    table = {
        "101": ("COMPLETED", 7200, "billing=2,cpu=2,gres/gpu:v100=1,gres/gpu=1,mem=32G,node=1"),
        "102": ("FAILED", 1800, "cpu=2,gres/gpu:v100=1,gres/gpu=1,mem=32G"),
        "103": ("RUNNING", 3600, "cpu=2,gres/gpu=1,gres/gpu:v100=1"),
    }
    return [{"JobID": i, "JobName": "x", "State": table[i][0], "ElapsedRaw": str(table[i][1]),
             "AllocTRES": table[i][2], "Start": "", "End": ""} for i in ids if i in table]


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


class CostTableTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.outputs = Path(self.tmp.name) / "rq41_outputs"
        batch = self.outputs / "suite-p1-core-x"
        model = {"run_name": RUN, "loaded_step": 7630, "n_params": 100_000_000, "training_tokens": 1_000_000_000}
        for job, label in (("101", "e6-s0-7630"), ("102", "e6-s0-11444")):
            (batch).mkdir(parents=True, exist_ok=True)
            (batch / "{}-job_id.txt".format(label)).write_text(job + "\n")
        write(batch / "e6-s0-7630" / "suite" / "manifest.json", {"model": model})
        write(batch / "e6-s0-7630" / "core3" / "manifest.json", {"model": model})
        write(batch / "e6-s0-11444" / "plan.json", {"run": "/scratch/runs/" + RUN, "step": 11444})
        pairs = self.outputs / "full3-all-x"
        pairs.mkdir(parents=True)
        (pairs / "100m-s1-job_id.txt").write_text("103\n")
        write(pairs / "100m-s1" / "early" / "manifest.json", {"model": dict(model, loaded_step=2000)})
        write(pairs / "100m-s1" / "late" / "manifest.json", {"model": dict(model, loaded_step=3814)})

    def tearDown(self):
        self.tmp.cleanup()

    def test_gpu_parsing(self):
        self.assertEqual(cost_table.gpus("cpu=2,gres/gpu:v100=1,gres/gpu=1,mem=32G"), (1, "v100"))
        self.assertEqual(cost_table.gpus("cpu=2,mem=4G"), (0, None))
        self.assertEqual(cost_table.gpus("gres/gpu:a100=2"), (2, "a100"))

    def test_ledger(self):
        jobs, checkpoints = cost_table.build(str(self.outputs), rate=2.0, sacct=fake_sacct)
        by_job = {j["job_id"]: j for j in jobs}
        self.assertEqual(by_job["101"]["gpu_hours"], 2.0)
        self.assertEqual(by_job["101"]["usd"], 4.0)
        self.assertEqual(by_job["102"]["state"], "FAILED")
        self.assertEqual(by_job["102"]["checkpoints"], RUN + "@11444")  # failed job: checkpoint from its plan
        self.assertEqual(by_job["103"]["checkpoints"], ";".join(sorted([RUN + "@2000", RUN + "@3814"])))
        rows = {c["checkpoint"]: c for c in checkpoints}
        self.assertEqual(rows[RUN + "@7630"]["eval_gpu_hours"], 2.0)   # core3 and suite of one job: one checkpoint
        self.assertEqual(rows[RUN + "@2000"]["eval_gpu_hours"], 0.5)   # pair job split across its two checkpoints
        self.assertEqual(rows[RUN + "@7630"]["training_flops_6nd"], "6.000e+17")
        self.assertEqual(rows[RUN + "@11444"]["training_flops_6nd"], "")
        report = cost_table.summary(jobs, checkpoints, str(self.outputs), 2.0, 40)
        self.assertIn("GPU-hours, all jobs: **3.5**", report)
        self.assertIn("not mark completed (failed, cancelled, timed out, still running): 1.5", report)

    def test_main_writes_a_new_folder(self):
        out = Path(self.tmp.name) / "cost"
        with contextlib.redirect_stdout(io.StringIO()):
            cost_table.main(["--outputs", str(self.outputs), "--out", str(out)], sacct=fake_sacct)
        self.assertTrue((out / "jobs.csv").is_file() and (out / "checkpoints.csv").is_file())
        self.assertIn("not computed", (out / "summary.md").read_text())
        with self.assertRaises(FileExistsError):
            cost_table.main(["--outputs", str(self.outputs), "--out", str(out)], sacct=fake_sacct)


if __name__ == "__main__":
    unittest.main()
