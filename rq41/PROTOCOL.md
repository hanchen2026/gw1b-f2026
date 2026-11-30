# RQ4.1 evaluation protocol and frozen suite (playbook D1 and D4)

How every RQ4.1 number was produced, and how to produce one again without asking anyone.
Decisions and their dates are in `rq41/DECISION_LOG.md` (cited below as D-xx); this file does not
repeat their reasons.

Credit: Team 3 trained every model scored here. Omar supplied the RQ4.1 evaluation and
statistical foundation (per-question records, pinned data, the paired bootstrap design) that this
code builds on. Han Chen prepared, ran, verified and analysed the experiments, and from November 26
carries RQ4.1 alone (D-23).

## 1. Suite v1 (D1, frozen)

Zero-shot, complete evaluation splits, lm-eval 0.4.13 (checked at run time), one record per
question. Dataset commits are pinned; a job stops if any download is not routed to a pinned commit.

| Benchmark | Split | Questions | Format | Primary metric | Also reported | Dataset commit |
| --- | --- | --- | --- | --- | --- | --- |
| HellaSwag | validation | 10,042 | cloze | `acc_norm` | `acc` | Rowan/hellaswag 218ec52e |
| ARC-Easy | test | 2,376 | cloze | `acc_norm` | `acc` | allenai/ai2_arc 210d026f |
| PIQA | validation | 1,838 | cloze | `acc_norm` | `acc` | baber/piqa 142f6d73 |
| ARC-Challenge | test | 1,172 | cloze | `acc_norm` | `acc` | allenai/ai2_arc 210d026f |
| Winogrande (xl) | validation | 1,267 | partial scoring | `acc` | | allenai/winogrande 01e74176 |
| LAMBADA (OpenAI) | test | 5,153 | last word, exact greedy match | `acc` | | EleutherAI/lambada_openai 900124bf |
| MMLU, cloze (`mmlu_continuation`) | test | 14,042 | cloze | `acc_norm` | `acc` | cais/mmlu c30699e8 |
| MMLU, lettered (`mmlu`) | test | 14,042 | lettered | `acc` (H3) | letter shares | cais/mmlu c30699e8 |
| ARC-Easy, ARC-Challenge, PIQA, HellaSwag, lettered (`rq41_hc_*_lettered`, D-22) | as cloze | as cloze | lettered | `acc` (H2) | letter shares | as cloze |
| Bits per byte | first 400 windows of `fineweb-edu-10B/val` | 400 windows | held-out text | bits per byte (lower is better) | | class data |

- `acc_norm` divides an answer's summed log-likelihood by its length in characters (lm-eval's rule).
- Lettered format (MMLU and D-22): question, options as "A. text", then "Answer:", each letter
  scored as a continuation. The four `rq41_hc_*` tasks were written by Han Chen and hold the
  same documents as their cloze versions (checked in every job). Files and sha256 hashes: D-22.
- Bits per byte: 50 batches of 8 windows; bytes are the UTF-8 length of each target piece (D-14, D-19).
- Every question keeps every answer's log-likelihood, so the correct answer's log-probability is
  available for every multiple-choice question (playbook D2 and phase 3, step 4).
- Pins and sizes live in `rq41/pilot_revisions.json` (first three tasks), `rq41/suite_v1_revisions.json`
  (ARC-Challenge to MMLU) and `rq41/lettered_revisions.json` (lettered tasks). They are never edited.
  `rq41/suite_v1.yaml` restates the whole suite in one file.

**Statistics (D-05, D-09 to D-11).** Paired percentile bootstrap over questions, 10,000
replicates, seed 0, within subject for MMLU and by window for bits per byte. H1: a benchmark
separates two checkpoints when every seed's paired gap clears the seed spread (range of the three
later scores), Holm-Bonferroni across 8 measures. H2: Kendall tau-b between the rankings of the 8
ladder finals under two formats, supported by a significant reversal, not supported when the
tau lower bound is at least 0.8. H3: lettered MMLU is equivalent to 25% when the 90% interval lies
inside [23%, 27%]. All settings are in `rq41/analysis_plan_v1.json`.

**Models (D-01 to D-07).** Team 3 runs only. Seed noise: E6 100M AdamW trunks, seeds 0 to 2,
step 7630 (2.0B tokens) to 11444 (3.0B); replications in E1b (1B tokens) and the E6 2B-token
branches (D-20). Ladder: E1 50M, E1b 100M, E5 200M, E8 350M, AdamW and Muon, seed 0. The 100M seed
spread stands in for the noise of the other sizes (D-12), which is untested.

## 2. Score a checkpoint (D4)

Everything runs from the checkout on Pegasus; model loading and scoring happen only inside Slurm
GPU jobs. Run each command from the checkout root, for example
`cd /scratch/gw1b-class/users/$USER/rq41-hc`.

1. **List the checkpoints** in a plan file, one per line: `label run step core3 hours [stages]`.
   Example: `rq41/ops/plans/suite-p1-core.tsv`. `core3` is `yes` to score HellaSwag, ARC-Easy and
   PIQA; `stages` picks parts (default `restore,core3,suite,bpb`; add `lettered` for H2).
2. **Check, then submit** (the preview submits nothing; submit copies the code to a frozen
   snapshot first, so later edits never change a queued job):
   ```
   bash rq41/ops/submit_suite.sh preview rq41/ops/plans/PLAN.tsv
   bash rq41/ops/submit_suite.sh submit  rq41/ops/plans/PLAN.tsv
   ```
   Job script: `rq41/suite.sbatch` (1 V100, 2 CPUs, 32 GB), which runs `rq41/suite_job.py`.
3. **Watch it**: `squeue -u $USER`, then
   `bash rq41/ops/check_suite.sh /scratch/gw1b-class/users/$USER/rq41_outputs/BATCH` for each
   stage's exit code and the scores with 95% intervals.
4. **Analyse everything finished**: `bash rq41/ops/run_analysis.sh`. It writes a new dated folder
   under `rq41_analysis/` with `summary.md` (all tables), `scores.csv` and `results.json`.
5. **Figures**: `bash rq41/ops/make_figures.sh` (or `python -m rq41.figures FOLDER` on a laptop).
6. **Cost**: `python3 rq41/ops/cost_table.py` (Slurm accounting for every job).
7. **Check the analysis** (CPU, seconds to minutes):
   `python3 rq41/ops/verify_analysis.py FOLDER` recomputes every number and verdict rule with code
   that shares nothing with the analysis.
8. **Verdicts and hand-offs**: `python3 rq41/ops/verdict_table.py FOLDER` (D8, each row traced to its
   batches); `python3 rq41/ops/make_handoff.py FOLDER` (score files for RQ4.2 and Team 3).

A new task file or code path is first run as a full-split dry run with a fake model
(`bash rq41/ops/dryrun_suite.sh --offline`, `bash rq41/ops/dryrun_lettered.sh`), never as a GPU smoke test.

## 3. Results template

`scores.csv`, one row per checkpoint, task and metric:

| run | step | tokens | n_params | task | metric | n | estimate | ci95_low | ci95_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Cost columns come from `rq41/ops/cost_table.py`: `checkpoints.csv` adds training tokens, training
FLOPs (6 x parameters x tokens), evaluation GPU-hours and, given a rate, dollars per checkpoint;
`jobs.csv` has GPU-hours per Slurm job, failed jobs included.

**Noise table (D5).** The H1 tables in `summary.md`: for each benchmark, the three seeds' scores,
the seed spread (range, and SD with its interval) and each seed's gap with its 95% interval. The
spread is the minimum gap that counts as real at 100M.

## 4. Reproduce one number

The playbook asks someone outside RQ4.1 to follow this file cold. Under D-23 this is done by Han
from a fresh copy and reported as a deviation. Anyone can repeat it:

1. Fresh clone on scratch: `git clone https://github.com/hanchen2026/gw1b-f2026 -b rq41-hc /scratch/gw1b-class/users/$USER/rq41-repro`
   (the class container `bin/gw1b-exec` is part of the repository).
2. From that clone, follow section 2 with `rq41/ops/plans/suite-p6-reproduce.tsv`. It rescores
   HellaSwag, ARC-Easy and PIQA for E6 seed 0 at step 11444 (about 1 GPU-hour).
3. Compare with the original bundle, question by question:
   ```
   python3 rq41/ops/compare_repro.py ORIGINAL/e6a-s0-11444/core3 NEW/repro-e6a-s0-11444/core3
   ```
   `REPRODUCED` means the same questions, the same right or wrong outcome on every question,
   and every answer's log-likelihood within 1e-5.

## 5. Where things are

| What | Where |
| --- | --- |
| Per-question records, logs, receipts | `/scratch/gw1b-class/users/hanc26/rq41_outputs/<batch>/<label>/` |
| Frozen code used by each batch | `/scratch/gw1b-class/users/hanc26/rq41-snapshots/<batch>/` |
| Analysis folders | `/scratch/gw1b-class/users/hanc26/rq41_analysis/<time>/` |
| Decisions | `rq41/DECISION_LOG.md` |
| Plans per batch | `rq41/ops/plans/` |
