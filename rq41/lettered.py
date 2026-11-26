"""Lettered (pick-a-letter) versions of ARC-Easy, ARC-Challenge, PIQA and HellaSwag for H2 (decision log d-22).

Written by Han Chen for RQ4.1 (November 26, 2026); not Robel's lettered task files. Han's tasks are
named rq41_hc_<task>_lettered, live in rq41/lettered_tasks_hc/, and their sha256 hashes are in the
decision log. Only those names are accepted here, so another set of lettered files cannot be mixed in.

lm-eval 0.4.13 scores these four only in cloze form. The task files in rq41/lettered_tasks_hc/ ask the
same questions in lm-eval's lettered MMLU layout ("A. option" lines, then "Answer:", each letter
scored as a continuation). Records, checks and bundles reuse rq41/suite.py unchanged, so a lettered
bundle has the suite schema; this module only loads the tasks.

Before anything is scored, each lettered task is loaded next to its built-in cloze twin and must
match it exactly: same dataset settings, same split, and the same documents in the same order
(content hashes, as stored in every record). That is what lets the analysis pair each lettered
answer with the cloze answer to the same question.
"""
from __future__ import annotations

from pathlib import Path

from gw1b.rq41_records import digest, jsonable
from rq41 import suite

TASK_DIR = Path(__file__).resolve().parent / "lettered_tasks_hc"
AUTHOR = "Han Chen (RQ4.1, decision log d-22); not Robel's lettered task files"
TWINS = {"rq41_hc_arc_easy_lettered": "arc_easy", "rq41_hc_arc_challenge_lettered": "arc_challenge",
         "rq41_hc_piqa_lettered": "piqa", "rq41_hc_hellaswag_lettered": "hellaswag"}
LETTERED_TASKS = tuple(TWINS)
SAME_SETTINGS = ("dataset_path", "dataset_name", "dataset_kwargs", "test_split", "validation_split")


def task_files():
    """Every file that defines the lettered tasks, for provenance hashes."""
    return sorted(p for p in TASK_DIR.iterdir() if p.suffix in (".yaml", ".py"))


def document_hashes(task):
    return [digest(jsonable(doc)) for doc in task.eval_docs]


def check_twin(name, task, twin):
    """The lettered task must use exactly the cloze task's data, split and documents."""
    for field in SAME_SETTINGS:
        mine, theirs = getattr(task.config, field, None), getattr(twin.config, field, None)
        if mine != theirs:
            raise ValueError("{}: {} is {!r} but cloze {} uses {!r}".format(name, field, mine, TWINS[name], theirs))
    if task.has_test_docs() != twin.has_test_docs():
        raise ValueError("{}: evaluation split differs from cloze {}".format(name, TWINS[name]))
    mine, theirs = document_hashes(task), document_hashes(twin)
    if mine != theirs:
        differing = sum(a != b for a, b in zip(mine, theirs)) + abs(len(mine) - len(theirs))
        raise ValueError("{}: {} of {} documents differ from cloze {}".format(name, differing, len(theirs), TWINS[name]))
    return digest(mine)


def prepare(names, commits, expected_examples):
    """Load lettered tasks with pinned data, check each against its cloze twin, describe each task.

    Returns (manager, tasks, layout, dataset_calls) in the shape rq41.suite.build_records expects.
    """
    unknown = [n for n in names if n not in TWINS]
    if not names or unknown or len(set(names)) != len(names):
        raise ValueError("Han's lettered tasks are {}; got {}".format(", ".join(LETTERED_TASKS), names))
    import importlib.metadata
    if importlib.metadata.version("lm-eval") != "0.4.13":
        raise ValueError("lettered tasks were written for lm-eval==0.4.13")
    from lm_eval.tasks import TaskManager
    manager, tasks, layout, calls = TaskManager(include_path=str(TASK_DIR)), {}, {}, []
    for name in names:
        with suite.PinnedDatasets(commits) as pins:
            task = manager.load([name])["tasks"]
            twin = manager.load([TWINS[name]])["tasks"]
        if set(task) != {name} or set(twin) != {TWINS[name]}:
            raise ValueError("{} or its twin unexpectedly expanded to {} / {}".format(name, sorted(task), sorted(twin)))
        task, twin = task[name], twin[TWINS[name]]
        if not pins.calls:
            raise ValueError("no dataset download was routed through the pinned commits for " + name)
        calls.extend(pins.calls)
        if suite.record_type(task) != "choice":
            raise ValueError("{} should be shared-context multiple choice".format(name))
        documents = check_twin(name, task, twin)
        split = task.config.test_split if task.has_test_docs() else task.config.validation_split
        count = len(task.eval_docs)
        if count != expected_examples[name]:
            raise ValueError("{}: {} examples, the frozen lettered suite expects {}".format(name, count, expected_examples[name]))
        tasks[name] = task
        layout[name] = {"group": name, "subject": None, "record_type": "choice", "split": split, "examples": count,
                        "dataset_path": task.config.dataset_path, "target_delimiter": task.config.target_delimiter,
                        "cloze_twin": TWINS[name], "cloze_twin_documents_sha256": documents}
    return manager, tasks, layout, calls
