"""Resolve and cache immutable dataset commits for the remaining RQ4.1 suite tasks.

Run on a Pegasus login node inside the class runtime (needs network; loads no model, no GPU):
  bin/gw1b-exec python rq41/ops/resolve_task_revisions.py --out NEW_JSON_PATH

For each task: load it through lm-eval 0.4.13 (this downloads and caches the data), read the
dataset repository and split from the task config, look up the repository's current commit,
cache that exact commit, and record split sizes. The output is a candidate for the frozen
rq41/suite_v1_revisions.json; it never overwrites an existing file.
"""
import argparse
import datetime
import importlib.metadata
import json
import sys

TASKS = ["arc_challenge", "winogrande", "lambada_openai", "mmlu", "mmlu_continuation"]
# published full split sizes, used only to flag surprises for review.
PUBLISHED = {"arc_challenge": 1172, "winogrande": 1267, "lambada_openai": 5153,
             "mmlu": 14042, "mmlu_continuation": 14042}


def resolve(manager, api, datasets, name):
    loaded = manager.load([name])
    tasks = loaded["tasks"]
    repos, splits, total = {}, set(), 0
    for task in tasks.values():
        config = task.config
        repos.setdefault(config.dataset_path, set()).add(config.dataset_name)
        splits.add(config.test_split if task.has_test_docs() else config.validation_split)
        total += len(task.eval_docs)
    commits = {}
    for repo, names in repos.items():
        commits[repo] = api.dataset_info(repo).sha
        # cache the exact commit so jobs that pin it do not need the network.
        for config_name in sorted(n for n in names if n is not None) or [None]:
            datasets.load_dataset(repo, config_name, revision=commits[repo])
    return {"subtasks": len(tasks), "splits": sorted(splits), "examples": total,
            "published_examples": PUBLISHED.get(name),
            "dataset_commits": commits,
            "dataset_configs": {repo: sorted(str(n) for n in names) for repo, names in repos.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="new json path; an existing file is never replaced")
    ap.add_argument("--tasks", default=",".join(TASKS))
    args = ap.parse_args()
    version = importlib.metadata.version("lm-eval")
    if version != "0.4.13":
        sys.exit("expected lm-eval 0.4.13, found {}".format(version))
    import datasets
    from huggingface_hub import HfApi
    from lm_eval.tasks import TaskManager

    manager, api = TaskManager(), HfApi()
    report = {"generated": datetime.datetime.now().isoformat(timespec="seconds"),
              "lm_eval": version, "datasets": importlib.metadata.version("datasets"),
              "status": "candidate; freeze by copying to rq41/suite_v1_revisions.json", "tasks": {}}
    failed = False
    for name in args.tasks.split(","):
        print("resolving {} ...".format(name), flush=True)
        try:
            entry = resolve(manager, api, datasets, name)
        except Exception as exc:  # keep going so one task cannot hide the others' results
            entry, failed = {"error": "{}: {}".format(type(exc).__name__, exc)}, True
        report["tasks"][name] = entry
        print(json.dumps({name: entry}, indent=2), flush=True)
        if "examples" in entry and entry["examples"] != entry["published_examples"]:
            print("NOTE: {} has {} examples, published size is {}".format(
                name, entry["examples"], entry["published_examples"]), flush=True)
    with open(args.out, "x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print("wrote {}".format(args.out))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
