"""Read small run metadata or print proposed three-seed training commands.

Use `gw1b python -m rq41.handoff ...` on Pegasus to use the class Python runtime.
`inventory ROOT...` prints resolved configs, summaries and candidate checkpoint IDs.
`seed-plan --run-root PATH --lr RATE` prints dry-run and commented submission commands.
The user reviews the plan before issuing training submissions. Model loading and
benchmark evaluation belong to the separate Slurm drivers documented in README.md.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex


def inventory(roots):
    """Read saved configs and small metadata files for candidate training runs."""
    from gw1b.config import load_config

    rows, issues = [], []
    seen = set()
    for root in roots:
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            issues.append(f"Missing/inaccessible directory: {root}")
            continue
        # inspect only the supplied run or its immediate children to bound filesystem work.
        paths = [root / "config.yaml"] if (root / "config.yaml").is_file() else sorted(root.glob("*/config.yaml"))
        for path in paths:
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            try:
                cfg = load_config(str(path))
                run = path.parent
                steps = []
                # directory names identify candidates; the evaluation job verifies Orbax restores.
                for checkpoint in sorted((run / "checkpoints").glob("[0-9]*")):
                    if not checkpoint.is_dir() or not checkpoint.name.isdecimal():
                        continue
                    meta_path = checkpoint / "meta/metadata"
                    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
                    steps.append({"step": int(checkpoint.name), "tokens": meta.get("tokens_seen"),
                                  "metadata_present": meta_path.is_file()})
                summary_path = run / "summary.json"
                rows.append({"run": str(run), "n_params": cfg.model.n_params,
                             "initialization_seed": cfg.run.seed, "data_seed": cfg.data.seed,
                             "learning_rate": cfg.optim.lr, "optimizer": cfg.optim.name,
                             "dtype": cfg.model.dtype, "target_tokens": cfg.run.total_tokens,
                             "tokens_per_step": cfg.tokens_per_step,
                             "planned_last_step": cfg.resolved_total_steps(),
                             "checkpoints": sorted(steps, key=lambda x: x["step"]),
                             "config": cfg.to_dict(),
                             "summary": json.loads(summary_path.read_text()) if summary_path.is_file() else None})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issues.append(f"{path}: {exc}")
    return {"status": "filesystem inventory; restoration and completion require verification",
            "runs": rows, "issues": issues}


def seed_plan(checkout, run_root, lr):
    """Build reviewable commands for three matched 100M, approximately 2B-token runs."""
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Supply Team 3's confirmed positive finite learning rate")
    checkout, run_root = Path(checkout).resolve(), Path(run_root)
    if not run_root.is_absolute():
        raise ValueError("Run root must be absolute")
    commands = []
    for seed in range(3):
        name = f"team4-seeds-100m-s{seed}"
        if (run_root / name).exists():
            raise ValueError(f"Existing run requires review before resuming: {run_root / name}")
        args = ["--config", str(checkout / "configs/100m.yaml")]
        # keep every scheduled checkpoint so the same earlier/later interval survives for each seed.
        # the shared config supplies the architecture and optimizer; only the two seeds vary.
        for value in [f"optim.lr={lr}", "run.total_tokens=2000000000", "run.ckpt_every=1000",
                      "run.ckpt_keep_every=1000", f"run.seed={seed}", f"data.seed={seed}",
                      f"run.name={name}", f"run.out_dir={run_root}"]:
            args += ["--set", value]
        commands.append({"seed": seed, "run": str(run_root / name),
                         "dry_run": shlex.join([str(checkout / "bin/gw1b"), "python", "-m", "gw1b.train", *args, "--dry-run"]),
                         "submit": shlex.join([str(checkout / "bin/gw1b"), "train", "--gpus", "1", "--gpu-type", "a100",
                                                "--time", "8:00:00", *args])})
    return commands


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory")
    inv.add_argument("roots", nargs="+")
    plan = sub.add_parser("seed-plan")
    plan.add_argument("--checkout", default=str(Path(__file__).resolve().parents[1]))
    plan.add_argument("--run-root", required=True)
    plan.add_argument("--lr", type=float, required=True)
    args = ap.parse_args(argv)
    try:
        if args.command == "inventory":
            print(json.dumps(inventory(args.roots), indent=2, allow_nan=False))
        else:
            print("# review these commands; run dry-runs before submitting")
            print("# source this checkout's activate.sh first")
            for item in seed_plan(args.checkout, args.run_root, args.lr):
                # comment out submissions so saving and running this text performs dry-runs only.
                print(f"\n# seed {item['seed']}\n{item['dry_run']}\n# {item['submit']}")
    except (OSError, ValueError) as exc:
        ap.exit(2, f"rq41_handoff: {exc}\n")


if __name__ == "__main__":
    main()
