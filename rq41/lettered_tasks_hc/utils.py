"""Prompt helpers for Han Chen's RQ4.1 lettered tasks (decision log d-22). Pure Python, no lm-eval import at load.

Written by Han Chen for RQ4.1 on November 26, 2026. These are not Robel's lettered task files: every task
here is named rq41_hc_<task>_lettered and lives only in rq41/lettered_tasks_hc/.

The lettered format copies lm-eval 0.4.13's own lettered MMLU template, which H2 and H3 already use:
a one-line description, the question, one option per line as "A. text", then "Answer:", and each
option scored as the single continuation " A", " B", ... Only the prompt and the scored options
change. Data, split, question order and documents are the cloze task's own (arc_easy,
arc_challenge, piqa, hellaswag), so every question pairs one to one with its cloze score;
rq41/lettered.py checks that before any scoring.
"""
import importlib.util
from pathlib import Path

LETTERS = "ABCDE"


def _options(texts):
    if not 2 <= len(texts) <= len(LETTERS):
        raise ValueError("expected 2 to {} options, got {}".format(len(LETTERS), len(texts)))
    return "".join("\n{}. {}".format(LETTERS[i], text.strip()) for i, text in enumerate(texts))


def _letters(texts):
    _options(texts)
    return list(LETTERS[:len(texts)])


# arc_easy and arc_challenge: 3 to 5 options; some questions label them 1-4, letters follow position.
def arc_text(doc):
    return doc["question"].strip() + _options(doc["choices"]["text"]) + "\nAnswer:"


def arc_letters(doc):
    return _letters(doc["choices"]["text"])


def arc_gold(doc):
    return doc["choices"]["label"].index(doc["answerKey"])  # same gold rule as lm-eval's arc tasks


# piqa: a goal and two candidate solutions.
def piqa_text(doc):
    return "Goal: " + doc["goal"].strip() + "\nWhich solution is better?" + _options([doc["sol1"], doc["sol2"]]) + "\nAnswer:"


def piqa_letters(doc):
    return ["A", "B"]


def piqa_gold(doc):
    return int(doc["label"])


# hellaswag: lm-eval's own document cleaning (query, choices, gold), so documents match the cloze task.
def _lm_eval_hellaswag_utils():
    import lm_eval.tasks
    path = Path(lm_eval.tasks.__file__).resolve().parent / "hellaswag" / "utils.py"
    spec = importlib.util.spec_from_file_location("rq41_lm_eval_hellaswag_utils", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hellaswag_process_docs(dataset):
    return _lm_eval_hellaswag_utils().process_docs(dataset)


def hellaswag_text(doc):
    return "Context: " + doc["query"].strip() + "\nWhich ending is most plausible?" + _options(doc["choices"]) + "\nAnswer:"


def hellaswag_letters(doc):
    return _letters(doc["choices"])


def hellaswag_gold(doc):
    return int(doc["gold"])
