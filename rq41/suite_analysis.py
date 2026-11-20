"""Scores and paired comparisons for RQ4.1 suite bundles (CPU only).

  python -m rq41.suite_analysis summary JOB_OR_BUNDLE [...]
  python -m rq41.suite_analysis compare EARLIER LATER [--out NEW_JSON]

JOB_OR_BUNDLE is a suite_job output folder (with suite/ and bpb/) or a suite/ bundle itself.
Scores are question-weighted per requested task; MMLU is resampled within subject so the subject
mix stays fixed. BPB is resampled by window as a ratio of summed nats to summed bytes.
A comparison requires identical questions (content and request text) and identical protocols.
Intervals are individual 95% percentile bootstrap intervals (10,000 replicates, seed 0) with no
multiplicity adjustment; the planned H1 to H3 tests are applied separately.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from rq41 import suite

REPLICATES, SEED = 10_000, 0


def locate(folder):
    folder = Path(folder)
    suite_dir = folder / "suite" if (folder / "suite" / "manifest.json").is_file() else folder
    bpb_dir = folder / "bpb" if (folder / "bpb" / "records.jsonl").is_file() else None
    return suite_dir, bpb_dir


def stratified_mean_bootstrap(strata, replicates=REPLICATES, seed=SEED):
    """Mean over all values, resampling with replacement inside each stratum independently."""
    rng = np.random.default_rng(seed)
    total = sum(len(v) for v in strata)
    sums = np.zeros(replicates)
    for values in strata:
        values = np.asarray(values, dtype=np.float64)
        chunk = max(1, min(replicates, 2_000_000 // max(1, len(values))))
        for start in range(0, replicates, chunk):
            size = min(chunk, replicates - start)
            sums[start:start + size] += values[rng.integers(0, len(values), size=(size, len(values)))].sum(axis=1)
    estimate = float(sum(np.sum(v) for v in strata) / total)
    return {"estimate": estimate, "ci95": np.percentile(sums / total, [2.5, 97.5]).tolist(), "n": total}


def ratio_bootstrap(nats_a, bytes_a, nats_b=None, bytes_b=None, replicates=REPLICATES, seed=SEED):
    """Bits per byte (and the paired difference b minus a) resampling windows."""
    rng = np.random.default_rng(seed)
    n = len(nats_a)
    idx = rng.integers(0, n, size=(replicates, n))
    scale = math.log(2)
    a = np.asarray(nats_a)[idx].sum(1) / (scale * np.asarray(bytes_a)[idx].sum(1))
    out = {"a": {"estimate": float(np.sum(nats_a) / (scale * np.sum(bytes_a))), "ci95": np.percentile(a, [2.5, 97.5]).tolist()}}
    if nats_b is not None:
        b = np.asarray(nats_b)[idx].sum(1) / (scale * np.asarray(bytes_b)[idx].sum(1))
        point = float(np.sum(nats_b) / (scale * np.sum(bytes_b))) - out["a"]["estimate"]
        out["b"] = {"estimate": out["a"]["estimate"] + point, "ci95": np.percentile(b, [2.5, 97.5]).tolist()}
        out["difference_b_minus_a"] = {"estimate": point, "ci95": np.percentile(b - a, [2.5, 97.5]).tolist(),
                                       "direction": "negative is better (fewer bits per byte)"}
    return out


def by_group(records):
    """group -> metric -> {subject or task: [0/1 values in example order]}."""
    table = {}
    for record in sorted(records, key=lambda r: (r["group"], r["task"], int(r["example_id"]))):
        stratum = record["subject"] or record["task"]
        for metric, value in record["metrics"].items():
            table.setdefault(record["group"], {}).setdefault(metric, {}).setdefault(stratum, []).append(value)
    return table


def read_bpb(folder):
    with (Path(folder) / "records.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    return np.array([r["nats"] for r in rows]), np.array([r["bytes"] for r in rows]), [r["tokens_sha256"] for r in rows]


def summary(folders):
    for folder in folders:
        suite_dir, bpb_dir = locate(folder)
        manifest, records = suite.read_bundle(suite_dir)
        model = manifest["model"]
        print("== {}  {} step {} ({} tokens){}".format(folder, model.get("run_name"), model.get("loaded_step"),
              model.get("training_tokens"), "  [SYNTHETIC DRY RUN]" if manifest.get("synthetic") else ""))
        for group, metrics in by_group(records).items():
            for metric, strata in sorted(metrics.items()):
                result = stratified_mean_bootstrap(list(strata.values()))
                print("  {:<18} {:<9} n={:<6} {:6.2f}%  [{:6.2f}, {:6.2f}]".format(
                    group, metric, result["n"], 100 * result["estimate"], 100 * result["ci95"][0], 100 * result["ci95"][1]))
        if bpb_dir:
            nats, n_bytes, _ = read_bpb(bpb_dir)
            result = ratio_bootstrap(nats, n_bytes)["a"]
            print("  {:<18} {:<9} n={:<6} {:8.4f}  [{:.4f}, {:.4f}]".format("bpb", "bits/byte", len(nats),
                  result["estimate"], result["ci95"][0], result["ci95"][1]))


def compare(earlier, later, out=None):
    (sa, ba), (sb, bb) = locate(earlier), locate(later)
    ma, ra = suite.read_bundle(sa)
    mb, rb = suite.read_bundle(sb)
    if ma.get("synthetic") != mb.get("synthetic"):
        raise ValueError("cannot compare a synthetic dry run with a real evaluation")
    differing = sorted(k for k in set(ma["protocol"]) | set(mb["protocol"]) if ma["protocol"].get(k) != mb["protocol"].get(k))
    if differing:
        raise ValueError("protocols differ in {}; compare only bundles scored the same way".format(differing))
    index_a = {(r["task"], r["example_id"]): r for r in ra}
    index_b = {(r["task"], r["example_id"]): r for r in rb}
    if set(index_a) != set(index_b):
        raise ValueError("question sets differ: {} only in earlier, {} only in later".format(
            len(set(index_a) - set(index_b)), len(set(index_b) - set(index_a))))
    for key, a in index_a.items():
        b = index_b[key]
        for field in ("content_hash", "arguments", "gold", "split", "record_type"):
            if a[field] != b[field]:
                raise ValueError("{} differs for {}".format(field, key))
    report = {"earlier": ma["model"], "later": mb["model"], "replicates": REPLICATES, "bootstrap_seed": SEED,
              "interval": "individual unadjusted 95% percentile bootstrap; paired on identical questions",
              "results": []}
    print("earlier: {} step {}   later: {} step {}".format(ma["model"].get("run_name"), ma["model"].get("loaded_step"),
          mb["model"].get("run_name"), mb["model"].get("loaded_step")))
    groups_a, groups_b = by_group(ra), by_group(rb)
    for group in sorted(groups_a):
        for metric in sorted(groups_a[group]):
            strata = sorted(groups_a[group][metric])
            av = [np.asarray(groups_a[group][metric][s]) for s in strata]
            bv = [np.asarray(groups_b[group][metric][s]) for s in strata]
            item = {"task": group, "metric": metric, "n": int(sum(len(v) for v in av)),
                    "earlier": stratified_mean_bootstrap(av), "later": stratified_mean_bootstrap(bv),
                    "difference_later_minus_earlier": stratified_mean_bootstrap([b - a for a, b in zip(av, bv)])}
            report["results"].append(item)
            d = item["difference_later_minus_earlier"]
            print("  {:<18} {:<9} n={:<6} {:6.2f}% -> {:6.2f}%  change {:+6.2f} pp [{:+6.2f}, {:+6.2f}]".format(
                group, metric, item["n"], 100 * item["earlier"]["estimate"], 100 * item["later"]["estimate"],
                100 * d["estimate"], 100 * d["ci95"][0], 100 * d["ci95"][1]))
    if ba and bb:
        na, ya, ha = read_bpb(ba)
        nb, yb, hb = read_bpb(bb)
        if ha != hb:
            raise ValueError("bpb windows differ between the two checkpoints")
        result = ratio_bootstrap(na, ya, nb, yb)
        report["results"].append({"task": "bpb", "metric": "bits_per_byte", "n": len(na), **result})
        d = result["difference_b_minus_a"]
        print("  {:<18} {:<9} n={:<6} {:.4f} -> {:.4f}  change {:+.4f} [{:+.4f}, {:+.4f}] (negative is better)".format(
            "bpb", "bits/byte", len(na), result["a"]["estimate"], result["b"]["estimate"], d["estimate"], d["ci95"][0], d["ci95"][1]))
    if out:
        suite.write_json(out, report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("summary")
    s.add_argument("folders", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("earlier")
    c.add_argument("later")
    c.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        summary(args.folders) if args.command == "summary" else compare(args.earlier, args.later, args.out)
    except (OSError, ValueError, KeyError) as exc:
        ap.exit(2, "suite_analysis: {}\n".format(exc))


if __name__ == "__main__":
    main()
