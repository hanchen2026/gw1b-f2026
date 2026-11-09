"""Small local checks for command generation, inventory, and evaluation orchestration."""
import argparse
import json
from pathlib import Path
import shlex
from unittest.mock import patch

import pytest

from rq41.handoff import inventory, seed_plan
from rq41.pair import run_pair


def test_seed_commands_are_matched_and_quote_paths(tmp_path):
    root = tmp_path / "runs with spaces"
    plans = seed_plan(tmp_path / "checkout with spaces", root, 0.0003)
    assert len(plans) == 3
    for seed, plan in enumerate(plans):
        command = shlex.split(plan["submit"])
        assert command[0] == str(tmp_path / "checkout with spaces/bin/gw1b")
        for expected in (f"run.seed={seed}", f"data.seed={seed}", f"run.out_dir={root}",
                         "run.total_tokens=2000000000", "run.ckpt_keep_every=1000", "optim.lr=0.0003"):
            assert expected in command
        assert shlex.split(plan["dry_run"])[-1] == "--dry-run"


@pytest.mark.parametrize("lr", [0, -1, float("nan"), float("inf")])
def test_bad_learning_rate_rejected(tmp_path, lr):
    with pytest.raises(ValueError, match="learning rate"):
        seed_plan(tmp_path, tmp_path / "runs", lr)


def test_existing_seed_requires_review(tmp_path):
    (tmp_path / "team4-seeds-100m-s1").mkdir()
    with pytest.raises(ValueError, match="Existing run"):
        seed_plan(tmp_path, tmp_path, 0.0003)


def test_inventory_preserves_missing_and_partial_evidence(tmp_path):
    run = tmp_path / "seed0"
    checkpoint = run / "checkpoints/1000/meta"
    checkpoint.mkdir(parents=True)
    (run / "config.yaml").write_text("run:\n  name: seed0\n  seed: 0\n")
    (checkpoint / "metadata").write_text('{"tokens_seen": 262144000}')
    (run / "checkpoints/2000").mkdir()
    result = inventory([tmp_path, run, tmp_path / "missing"])
    assert len(result["runs"]) == 1
    assert len(result["issues"]) == 1
    assert result["runs"][0]["summary"] is None
    assert result["runs"][0]["checkpoints"] == [
        {"step": 1000, "tokens": 262144000, "metadata_present": True},
        {"step": 2000, "tokens": None, "metadata_present": False}]


def arguments(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text("synthetic config for subprocess test")
    return argparse.Namespace(checkout=str(Path(__file__).resolve().parents[2]), run=str(run),
                              early=1000, late=2000, out=str(tmp_path / "out"), limit=50)


def test_pair_requires_slurm(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="Slurm"):
        run_pair(arguments(tmp_path))


def test_pair_order_and_completion(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic-test")
    args = arguments(tmp_path)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[3] == "gw1b.rq41_analysis":
            Path(command[command.index("--out") + 1]).write_text('{}')

    # substitute inference only; this exercises the real plan, logs, output reservation, and marker.
    with patch("rq41.pair.subprocess.run", side_effect=fake_run), patch("rq41.pair.check_repeat", return_value={"synthetic": True}):
        run_pair(args)
    assert [c[3] for c in calls] == ["gw1b.rq41_checkpoint"] * 2 + ["gw1b.lm_eval_adapter"] * 4 + ["gw1b.rq41_analysis"]
    assert json.loads((Path(args.out) / "complete.json").read_text())["status"] == "complete"
    assert all("--task-revisions" in c for c in calls if c[3] == "gw1b.lm_eval_adapter")


def test_failed_restore_keeps_logs_without_completion(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic-test")
    args = arguments(tmp_path)
    with patch("rq41.pair.subprocess.run", side_effect=RuntimeError("restore failed")):
        with pytest.raises(RuntimeError, match="restore failed"):
            run_pair(args)
    assert (Path(args.out) / "restore-1000.log").exists()
    assert not (Path(args.out) / "complete.json").exists()
