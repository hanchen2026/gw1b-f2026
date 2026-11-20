"""Per-question records for the RQ4.1 suite tasks beyond HellaSwag, ARC-Easy and PIQA.

Covers arc_challenge, winogrande, lambada_openai, mmlu (lettered) and mmlu_continuation (cloze).
The validated three-task path (gw1b/rq41_records.py, gw1b/rq41_evaluation.py) is left unchanged;
this module only imports its hashing helpers, so existing bundles keep their protocol identity.

Three record types, chosen from each harness task's own configuration:
  choice         one context, one continuation per answer (arc_challenge, mmlu subjects)
  partial        one context per answer, shared continuation (winogrande)
  loglikelihood  one context, one target continuation scored for exact greedy match (lambada_openai)

Every record's prediction and metric is recomputed from the saved candidate log-likelihoods
with the harness's own rules and must equal the harness's per-question metric; every task mean
must equal the harness aggregate. Any disagreement stops the run before a bundle is accepted.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from gw1b.rq41_records import canonical, digest, file_sha256, jsonable, write_json

SCHEMA = "gw1b.rq41.suite.v1"
SUITE_TASKS = ("arc_challenge", "winogrande", "lambada_openai", "mmlu", "mmlu_continuation")
GROUPS = ("mmlu", "mmlu_continuation")
CHOICE_METRICS = ("acc", "acc_norm")


class PinnedDatasets:
    """Route every datasets.load_dataset call made while loading tasks to a pinned commit.

    lm-eval 0.4.13 downloads through datasets.load_dataset(path=..., name=..., **dataset_kwargs).
    A repository without a pinned commit, or a conflicting revision, is an error. The recorded
    calls go into the manifest, so the bundle shows which commit each question set came from.
    """

    def __init__(self, commits):
        self.commits = dict(commits)
        self.calls = []

    def __enter__(self):
        import datasets
        self._module, self._original = datasets, datasets.load_dataset

        def pinned(path=None, name=None, *args, **kwargs):
            if path not in self.commits:
                raise ValueError("dataset {} has no pinned commit in the suite revisions file".format(path))
            requested = kwargs.get("revision")
            if requested not in (None, self.commits[path]):
                raise ValueError("dataset {} requested revision {} but the suite pins {}".format(
                    path, requested, self.commits[path]))
            kwargs["revision"] = self.commits[path]
            self.calls.append({"path": path, "name": name, "revision": kwargs["revision"]})
            return self._original(path, name, *args, **kwargs)

        datasets.load_dataset = pinned
        return self

    def __exit__(self, *exc):
        self._module.load_dataset = self._original
        return False


def record_type(task):
    """Classify a harness task; anything outside the three supported shapes is rejected."""
    config = task.config
    if getattr(task, "multiple_target", False):
        raise ValueError("{}: multiple gold targets are unsupported".format(config.task))
    if config.output_type == "multiple_choice":
        return "partial" if task.multiple_input else "choice"
    if config.output_type == "loglikelihood":
        return "loglikelihood"
    raise ValueError("{}: output type {} is unsupported".format(config.task, config.output_type))


def prepare(names, commits, expected_examples):
    """Load each requested task or group with pinned data and describe every leaf task.

    Returns (manager, tasks, layout, dataset_calls). layout maps each leaf task name to its
    requested name ("group"), MMLU subject, record type, split and full example count.
    """
    import importlib.metadata
    if importlib.metadata.version("lm-eval") != "0.4.13":
        raise ValueError("suite records require the inspected lm-eval==0.4.13 interface")
    unknown = [n for n in names if n not in SUITE_TASKS]
    if unknown or len(set(names)) != len(names):
        raise ValueError("suite tasks are {}; got {}".format(", ".join(SUITE_TASKS), names))
    from lm_eval.tasks import TaskManager
    manager, tasks, layout, calls = TaskManager(), {}, {}, []
    for name in names:
        with PinnedDatasets(commits) as pins:
            loaded = manager.load([name])
        if not pins.calls:
            raise ValueError("no dataset download was routed through the pinned commits for " + name)
        calls.extend(pins.calls)
        leaves = loaded["tasks"]
        if name not in GROUPS and set(leaves) != {name}:
            raise ValueError("{} unexpectedly expanded to {}".format(name, sorted(leaves)))
        total = 0
        for leaf, task in leaves.items():
            if leaf in tasks:
                raise ValueError("task {} requested twice".format(leaf))
            kind = record_type(task)
            split = task.config.test_split if task.has_test_docs() else task.config.validation_split
            count = len(task.eval_docs)
            if count < 1:
                raise ValueError("{} has an empty evaluation split".format(leaf))
            tasks[leaf] = task
            layout[leaf] = {"group": name, "subject": task.config.dataset_name if name in GROUPS else None,
                            "record_type": kind, "split": split, "examples": count,
                            "dataset_path": task.config.dataset_path,
                            "target_delimiter": task.config.target_delimiter}
            total += count
        if total != expected_examples[name]:
            raise ValueError("{}: {} examples, the frozen suite expects {}".format(name, total, expected_examples[name]))
    return manager, tasks, layout, calls


def _scores(responses):
    scores = [float(r[0]) for r in responses]
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("non-finite candidate log-likelihood")
    return scores


def _gold_index(target, choices):
    if isinstance(target, str) and target in choices:
        target = choices.index(target)
    if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < len(choices):
        raise ValueError("unsupported gold target {!r}".format(target))
    return target


def _check_metric(sample, metric, derived):
    observed = sample[metric]  # an absent per-question metric is an error, never treated as zero
    if isinstance(observed, bool) or not isinstance(observed, (int, float)) or float(observed) != float(derived):
        raise ValueError("{} disagrees with the harness: derived {}, harness {}".format(metric, derived, observed))
    return float(derived)


def choice_fields(sample, choices, delimiter, metrics):
    """Shared-context multiple choice, using lm-eval's argmax and character-length normalization."""
    args, responses = sample["arguments"], sample["filtered_resps"]
    if not choices or len(args) != len(choices) or len(responses) != len(choices):
        raise ValueError("choice count differs between task, requests and responses")
    if any(len(a) != 2 or a[0] != args[0][0] or a[1] != delimiter + c for a, c in zip(args, choices)):
        raise ValueError("unexpected request layout for shared-context multiple choice")
    scores = _scores(responses)
    lls = np.array(scores)
    lengths = np.array([float(len(c)) for c in choices])
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = lls / lengths  # same expression and tie breaking as lm-eval's acc_norm
    prediction = {"acc": int(np.argmax(lls)), "acc_norm": int(np.argmax(normalized))}
    gold = _gold_index(sample["target"], choices)
    values = {}
    for metric in metrics:
        if metric not in CHOICE_METRICS:
            raise ValueError("unsupported per-question metric {}".format(metric))
        values[metric] = _check_metric(sample, metric, prediction[metric] == gold)
    candidates = [{"text": c, "continuation": a[1], "loglikelihood": s, "characters": len(c),
                   "character_normalized_score": float(n) if math.isfinite(n) else None}
                  for c, a, s, n in zip(choices, args, scores, normalized)]
    return {"gold": {"index": gold, "text": choices[gold], "target": sample["target"]},
            "candidates": candidates, "prediction": prediction, "metrics": values}


def partial_fields(sample, choices, gold, metrics):
    """Winogrande-style partial evaluation: the answer fills the context, the ending is shared."""
    args, responses = sample["arguments"], sample["filtered_resps"]
    if not choices or len(args) != len(choices) or len(responses) != len(choices):
        raise ValueError("choice count differs between task, requests and responses")
    if any(len(a) != 2 or a[1] != args[0][1] or not a[0].endswith(c) for a, c in zip(args, choices)):
        raise ValueError("unexpected request layout for partial evaluation")
    scores = _scores(responses)
    prediction = {"acc": int(np.argmax(np.array(scores)))}
    gold = _gold_index(gold, choices)
    values = {}
    for metric in metrics:
        if metric != "acc":
            raise ValueError("unsupported per-question metric {} for partial evaluation".format(metric))
        values[metric] = _check_metric(sample, metric, prediction["acc"] == gold)
    candidates = [{"text": c, "context_ending": a[0][-200:], "loglikelihood": s}
                  for c, a, s in zip(choices, args, scores)]
    return {"gold": {"index": gold, "text": choices[gold], "target": sample["target"]},
            "shared_continuation": args[0][1], "candidates": candidates,
            "prediction": prediction, "metrics": values}


def loglikelihood_fields(sample, metrics):
    """LAMBADA-style target scoring: acc is an exact greedy match of every target token."""
    args, responses = sample["arguments"], sample["filtered_resps"]
    if len(args) != 1 or len(responses) != 1 or len(args[0]) != 2:
        raise ValueError("expected one context/continuation request")
    ll, greedy = float(responses[0][0]), responses[0][1]
    if not math.isfinite(ll) or not isinstance(greedy, bool):
        raise ValueError("unexpected loglikelihood response {!r}".format(responses[0]))
    values = {}
    for metric in metrics:
        if metric == "acc":
            values[metric] = _check_metric(sample, metric, greedy)
        elif metric == "perplexity":
            if not math.isclose(float(sample[metric]), ll, rel_tol=0, abs_tol=1e-9):
                raise ValueError("per-question perplexity input differs from the response log-likelihood")
        else:
            raise ValueError("unsupported per-question metric {}".format(metric))
    return {"gold": {"index": 0, "text": args[0][1], "target": sample["target"]},
            "candidates": [{"continuation": args[0][1], "loglikelihood": ll, "is_greedy": greedy,
                            "characters": len(args[0][1])}],
            "prediction": {"greedy_match": greedy}, "metrics": values}


def build_records(raw, tasks, layout):
    """Turn the harness's logged samples into checked records, task by task."""
    raw = jsonable(raw)
    if set(raw["samples"]) != set(layout):
        raise ValueError("logged tasks differ from requested tasks")
    records = []
    for leaf, info in layout.items():
        task, samples = tasks[leaf], raw["samples"][leaf]
        if len(samples) != info["examples"] or raw["n-samples"][leaf]["effective"] != info["examples"]:
            raise ValueError("{}: expected {} questions, harness logged {}".format(leaf, info["examples"], len(samples)))
        seen, rows = set(), []
        for sample in samples:
            eid = str(sample["doc_id"])
            if eid in seen:
                raise ValueError("duplicate question id {}/{}".format(leaf, eid))
            seen.add(eid)
            if sample["filter"] != "none":
                raise ValueError("only the unmodified 'none' response filter is supported")
            try:
                kind = info["record_type"]
                if kind == "choice":
                    fields = choice_fields(sample, task.doc_to_choice(sample["doc"]),
                                           info["target_delimiter"], sample["metrics"])
                elif kind == "partial":
                    fields = partial_fields(sample, task.doc_to_choice(sample["doc"]),
                                            task.doc_to_text(sample["doc"]), sample["metrics"])
                else:
                    fields = loglikelihood_fields(sample, sample["metrics"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("{}/{}: {}".format(leaf, eid, exc)) from exc
            rows.append({"schema": SCHEMA, "record_type": info["record_type"], "task": leaf,
                         "group": info["group"], "subject": info["subject"], "split": info["split"],
                         "example_id": eid, "content_hash": digest(sample["doc"]), "doc": sample["doc"],
                         "harness_hashes": {k: sample.get(k) for k in ("doc_hash", "prompt_hash", "target_hash")},
                         "arguments": sample["arguments"], **fields})
        check_aggregates(leaf, rows, raw["results"][leaf])
        records.extend(rows)
    return records


def check_aggregates(leaf, rows, results):
    """Each task mean recomputed from records must equal the harness aggregate."""
    for metric in rows[0]["metrics"]:
        mean = sum(r["metrics"][metric] for r in rows) / len(rows)
        if not math.isclose(mean, results[metric + ",none"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("{}/{}: record mean {} differs from harness {}".format(
                leaf, metric, mean, results[metric + ",none"]))
    if "perplexity,none" in results:
        lls = [r["candidates"][0]["loglikelihood"] for r in rows]
        if not math.isclose(math.exp(-sum(lls) / len(lls)), results["perplexity,none"], rel_tol=1e-9):
            raise ValueError("{}: perplexity from records differs from harness".format(leaf))


def write_bundle(out, raw, records, manifest):
    """Raw harness evidence first, then records, then a manifest with file hashes."""
    out = Path(out)
    write_json(out / "raw_harness.json", raw)
    with (out / "records.jsonl").open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(canonical(record) + "\n")
    counts = {}
    for record in records:
        counts[record["task"]] = counts.get(record["task"], 0) + 1
    write_json(out / "manifest.json", {**manifest, "schema": SCHEMA, "saved_counts": counts,
                                      "files": {p: file_sha256(out / p) for p in ("raw_harness.json", "records.jsonl")}})
    return counts


def read_bundle(folder):
    """Load a suite bundle and re-verify its file hashes and counts."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if file_sha256(folder / name) != expected:
            raise ValueError("{}: {} changed after it was written".format(folder, name))
    with (folder / "records.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    counts = {}
    keys = set()
    for record in records:
        key = (record["task"], record["example_id"])
        if key in keys:
            raise ValueError("{}: duplicate record {}".format(folder, key))
        keys.add(key)
        if record["content_hash"] != digest(record["doc"]):
            raise ValueError("{}: content hash mismatch for {}".format(folder, key))
        counts[record["task"]] = counts.get(record["task"], 0) + 1
    if counts != manifest["saved_counts"] or counts != {t: v["examples"] for t, v in manifest["layout"].items()}:
        raise ValueError("{}: record counts differ from the manifest".format(folder))
    return manifest, records
