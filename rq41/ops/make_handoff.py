"""Build the RQ4.1 hand-off files from one final analysis folder (standard library only, python 3.6+).

  python3 rq41/ops/make_handoff.py ANALYSIS_FOLDER

Writes ANALYSIS_FOLDER/handoff/ (refuses to overwrite it):
  rq41_scores_all.csv    every checkpoint, task and metric (for Team 3)
  rq41_scores_350m.csv   the 350M (E8) rows only, AdamW and Muon, every saved step (for RQ4.2)
  README.md              what the columns mean and where the numbers come from
Nothing is sent anywhere; attach the files yourself.
"""
import csv
import os
import sys

README = """# RQ4.1 scores: hand-off

From the RQ4.1 final analysis `{source}` (Team 4, RQ4.1, Han Chen). Models trained by Team 3.

- `rq41_scores_all.csv`: {all_rows} rows, every scored checkpoint, task and metric.
- `rq41_scores_350m.csv`: {rows_350m} rows, the 350M (E8) runs only, AdamW and Muon.

Columns: `run` and `step` name the Team 3 checkpoint; `tokens` = training tokens at that step;
`n_params` = parameters; `task`, `metric`; `n` = questions (400 windows for bits per byte);
`estimate` = the score, as a fraction from 0 to 1 (bits per byte: bits, lower is better);
`ci95_low`, `ci95_high` = 95% percentile bootstrap interval over questions, 10,000 replicates.

Every task is zero-shot on its complete evaluation split with lm-eval 0.4.13 and pinned dataset
commits. Primary metrics: `acc_norm` (length-normalized) for HellaSwag, ARC-Easy, ARC-Challenge,
PIQA and MMLU cloze (`mmlu_continuation`); `acc` for Winogrande and LAMBADA. Lettered MMLU (`mmlu`)
and the lettered `rq41_hc_*` tasks sit at an always-answer-A baseline below 1B and do not rank models.
Protocol and rules: `rq41/PROTOCOL.md` and `rq41/DECISION_LOG.md` on the `rq41-hc` branch of
hanchen2026/gw1b-f2026.
"""


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python3 rq41/ops/make_handoff.py ANALYSIS_FOLDER")
    folder = sys.argv[1].rstrip("/")
    with open(os.path.join(folder, "scores.csv"), newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    if not rows or "run" not in fields:
        sys.exit("{}: scores.csv is empty or has no run column".format(folder))
    rows_350m = [r for r in rows if "-e8-" in "-" + r["run"].replace("team3-", "") or r["run"].startswith("team3-e8-")]
    if not rows_350m:
        sys.exit("no 350M (E8) rows found")
    out = os.path.join(folder, "handoff")
    os.makedirs(out)
    for name, subset in (("rq41_scores_all.csv", rows), ("rq41_scores_350m.csv", rows_350m)):
        with open(os.path.join(out, name), "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(subset)
    with open(os.path.join(out, "README.md"), "w") as stream:
        stream.write(README.format(source=os.path.basename(folder), all_rows=len(rows), rows_350m=len(rows_350m)))
    print("wrote {} ({} rows, {} of them 350M)".format(out, len(rows), len(rows_350m)))


if __name__ == "__main__":
    main()
