#!/usr/bin/env python3
"""Summarize saved training runs from small metadata files. Never loads weights or changes files.

Runs with the Pegasus login-node system Python (3.6), standard library only.

usage:
  python3 rq41/ops/inspect_runs.py RUN_DIR [RUN_DIR ...]

For each run: training completion, final step and tokens, parameter count, the config
lines that matter for a seed or ladder comparison, and every retained checkpoint with
its token count. Runs after the first are diffed against the first; lines that only
change a name or seed are labelled as expected for a seed study.
"""
import difflib
import json
import os
import re
import sys

KEYS = re.compile(r"^\s*(name|seed|lr|total_tokens|batch_size|warmup_steps|weight_decay|"
                  r"\w*schedule\w*|\w*decay\w*|optimizer|d_model|n_layers|n_heads|dtype|"
                  r"ckpt_\w+|\w*branch\w*|init_\w+|resume\w*|tokenizer|train_dir|val_dir)\s*:")
EXPECTED = re.compile(r"^\s*(name|seed)\s*:")


def load_json(path):
    try:
        with open(path) as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def read_lines(path):
    try:
        with open(path) as stream:
            return stream.read().splitlines()
    except OSError:
        return None


def checkpoints(run):
    """return (step, tokens) for every numeric checkpoint folder with metadata."""
    root = os.path.join(run, "checkpoints")
    if not os.path.isdir(root):
        return None
    rows = []
    for name in os.listdir(root):
        if not name.isdigit():
            continue
        meta = load_json(os.path.join(root, name, "meta", "metadata")) or {}
        rows.append((int(name), meta.get("tokens_seen")))
    return sorted(rows)


def describe(run):
    print("== {}".format(run))
    if not os.path.isdir(run):
        print("  missing directory")
        return None
    print("  top level: {}".format(" ".join(sorted(os.listdir(run)))))
    summary = load_json(os.path.join(run, "summary.json"))
    if summary is None:
        print("  summary.json: missing or unreadable")
    else:
        print("  finished={} step={} tokens={} n_params={}".format(
            summary.get("finished"), summary.get("step"), summary.get("tokens"), summary.get("n_params")))
    config = read_lines(os.path.join(run, "config.yaml"))
    if config is None:
        print("  config.yaml: missing")
    else:
        print("  config: " + " | ".join(line.strip() for line in config if KEYS.match(line)))
    rows = checkpoints(run)
    if rows is None:
        print("  checkpoints/: missing")
    else:
        shown = ["{}({})".format(step, "{:.3f}B".format(tokens / 1e9) if tokens else "no meta") for step, tokens in rows]
        print("  {} retained checkpoints: {}".format(len(rows), " ".join(shown)))
    return config


def main(runs):
    if not runs:
        print(__doc__, file=sys.stderr)
        return 2
    first = None
    for run in runs:
        config = describe(run.rstrip("/"))
        if config is None:
            continue
        if first is None:
            first = (run, config)
            continue
        changed = [line for line in difflib.unified_diff(first[1], config, lineterm="", n=0)
                   if line[:1] in "+-" and not line.startswith(("+++", "---"))]
        unexpected = [line for line in changed if not EXPECTED.match(line[1:])]
        print("  config vs {}: {} changed lines, {} beyond name/seed".format(
            os.path.basename(first[0].rstrip("/")), len(changed), len(unexpected)))
        for line in unexpected:
            print("    " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
