# RQ 4.1 Benchmark reliability: progress update

**Han Chen · Team 4 · November 20, 2026, 02:40 ET**
**Status: full evaluations running; complete benchmark suite implemented and queued; analysis plan awaiting agreement**

Team 3 trained every model used here. Omar built the RQ 4.1 evaluation and statistical foundation
(`gw1b/lm_eval_adapter.py`, `gw1b/rq41_*.py`). My work covers experiment design, the
suite extension described below, job preparation and execution, verification and analysis.

## Summary

- **No full-split result exists yet, but 33 GPU jobs are queued or running.** Together they produce
  full-split, per-question results for all seven benchmarks plus bits per byte. They cover the
  three-seed noise models, a seed replication, and Team 3's complete 50M to 350M ladder for both
  optimizers. The first jobs started at about 02:20 ET.
- **The 350M path fix works.** Both corrected 350M check jobs (138803273, 138803274) completed with
  exact repeatability.
- **Matched three-seed models already exist.** Team 3's E6 100M runs (seeds 0 to 2) differ only in
  seed, keep every checkpoint, and pass through 2B tokens. The playbook's Team 4 seeds were never
  trained, and no training is needed now.
- **The rest of the suite is implemented and validated without GPU time.** ARC-Challenge,
  Winogrande, LAMBADA, MMLU (lettered and cloze) and bits per byte now save checked per-question
  records. They passed 15 new unit tests and a full-split dry run over all 35,676 real questions.
- **No production (1.15B) checkpoints exist yet.** Only 100 to 200 step speed tests are in Team 3's
  folder.

## What changed since the November 15 report

| Item | November 15 | November 20 |
| --- | --- | --- |
| 350M check jobs | Submitted, outcome unknown | Both completed, repeatability exact, checks passed |
| Full-split evaluation | Code prepared on my laptop | Code found missing on Pegasus, copied, jobs running |
| Benchmarks with per-question records | 3 (HellaSwag, ARC-Easy, PIQA) | 7 plus bits per byte |
| Dataset versions | Pinned for 3 tasks | Pinned and cached for all tasks |
| Seed models | Team 3 E1b, 1B tokens only | Team 3 E6 three-seed runs found: all 8 checkpoints, through 3B tokens |
| Analysis plan | Not written | Drafted in `rq41/DECISION_LOG.md`, before any full-split result |

## Running and queued work

All jobs use one V100 each and run from frozen copies of the code under
`/scratch/gw1b-class/users/hanc26/rq41-snapshots/`, so later code changes cannot affect them.

### Wave 1: HellaSwag, ARC-Easy, PIQA on full splits (7 jobs)

Batch: `/scratch/gw1b-class/users/hanc26/rq41_outputs/full3-all-20261120-014704/`

Each job scores every question (HellaSwag validation 10,042; ARC-Easy test 2,376; PIQA validation
1,838) at an earlier and a later checkpoint, and computes the paired change with 95% intervals.

| Job | Model (Team 3) | Checkpoints | Replaces |
| --- | --- | --- | --- |
| 138855270 to 72 | E1b 100M AdamW, seeds 0, 1, 2 | step 2000 to 3814 (0.52B to 1.0B tokens) | 500-question runs |
| 138855273 / 74 | E5 200M AdamW / Muon | step 3000 to 3814 (1.57B to 2.0B) | 50-question checks |
| 138855275 / 76 | E8 350M AdamW / Muon | step 6250 to 6675 (3.28B to 3.5B) | 50-question checks |

At 02:35, six were running and the 350M Muon job was waiting for a GPU.

### Suite priority 1: all benchmarks plus bits per byte (26 jobs, 138855346 to 371)

Batch: `/scratch/gw1b-class/users/hanc26/rq41_outputs/suite-p1-core-20261120-023353/`

One job per checkpoint runs these stages:
1. a restore check;
2. HellaSwag, ARC-Easy and PIQA, where wave 1 does not already cover them;
3. ARC-Challenge (1,172), Winogrande (1,267), LAMBADA (5,153), MMLU lettered and cloze (14,042 each);
4. bits per byte.

| Models | Checkpoints | Purpose |
| --- | --- | --- |
| E6 100M AdamW seeds 0, 1, 2 | 2.0B and 3.0B tokens | Seed noise and the primary H1 comparison |
| E1b 100M AdamW seeds 0, 1, 2 | 0.52B and 1.0B | Seed replication under a second schedule |
| E1 50M, E1b 100M, E5 200M, E8 350M, AdamW and Muon | earlier and final retained | Ladder, optimizer comparison, H2, H3 |

### Planned next (plan files ready, not yet submitted)

- `rq41/ops/plans/suite-p2-rest.tsv` (25 jobs): the other six E6 AdamW checkpoints per seed and the
  middle retained checkpoints of E1b, E5 and E8.
- `rq41/ops/plans/suite-p3-e6-muon.tsv` (24 jobs): E6 Muon seeds 0 to 2, all eight checkpoints.

Both go in after the first priority-1 jobs are checked, and before Thanksgiving (November 24).

## Verified so far

- **Evaluation history** (Slurm accounting):
  - completed: 100M seeds at 500 questions per task; 200M AdamW and Muon at 50; 350M AdamW and
    Muon at 50 (corrected jobs);
  - failed: the original 350M jobs, both from the `/gpfs` path problem. The original Muon log
    confirms the same cause.
- **Dataset versions** for the new tasks, resolved on November 20. Every question count matches the
  published split size:

  | Dataset | Commit |
  | --- | --- |
  | ARC | `210d026f` (the same commit as the existing ARC-Easy pin) |
  | Winogrande | `01e74176` |
  | LAMBADA | `900124bf` |
  | MMLU | `c30699e8` |

  Both MMLU formats use the same 14,042 questions, so they can be compared question by question.
  Frozen in `rq41/suite_v1_revisions.json`.
- **Suite dry run** (real lm-eval 0.4.13, real data, a stand-in model with made-up scores). All
  35,676 questions converted into records whose predictions and metrics match the harness exactly.
  The stand-in scores land where chance predicts (about 25% on four-option tasks, 49% on
  Winogrande), which confirms the record checks read the right fields. These numbers say nothing
  about any model.
- **Seed models.** The E6 configs differ only in seed and run name (checked with a config diff).
  The E1b seed configs differ only in seed and run name as well.
- **Team 3 ladder (E1, E1b, E5, E8)** has a consistent schedule, learning rate and weight decay
  across sizes, scaled by design. The one exception: the 50M Muon run uses weight decay 0.3 instead
  of 0.1.

No full-split benchmark finding is reported here; the first results are expected this morning.

## Findings about available models

- **Team 4 seeds:** `/scratch/gw1b-class/teams/team4` is empty; the playbook's
  `team4-seeds-100m-s{0,1,2}` runs were never trained. Team 3's E6 runs satisfy the same
  requirement (three matched 100M seeds, intermediate checkpoints, a 2B-token checkpoint).
- **E6 schedule caveat:** the learning rate decays only over the last 20% of training (2.4B to 3.0B
  tokens). Gaps between checkpoints during the decay will look different from earlier gaps. This
  goes in Methods.
- **Ladder:** I propose using Team 3's ladder. Team 2's 200M and 350M runs at 20 tokens per
  parameter, and its 200M run at 10, had not finished on November 20, and its 350M runs use bf16
  while the smaller sizes use fp32.
- **Production:** Team 3's spreadsheet expected production checkpoints from November 17. Only the
  E7 speed tests (1.15B, 100 to 200 steps) exist so far.
- **Omar's runs:** I saw that Omar evaluated all three 350M checkpoints for both optimizers on
  November 19. We should agree which 350M numbers go into the report so the class sees one set.

## Proposed analysis plan (needs Omar's agreement)

Full text in `rq41/DECISION_LOG.md`, written before any full-split result was opened. Main points:

1. **Noise models:** E6 100M AdamW seeds 0 to 2. E1b seeds and E6 Muon seeds are replications.
2. **Primary H1 comparison:** 2.0B to 3.0B tokens within each seed. All adjacent checkpoint pairs
   form a separate secondary analysis.
3. **Seed spread:** the range across the three seeds at 3.0B. The SD and its interval are a
   sensitivity check.
4. **H1 test:** a paired bootstrap on identical questions, requiring all three seeds to clear the
   spread, with Holm-Bonferroni correction across the eight measures. Each benchmark gets
   "separates", "does not separate" or "inconclusive".
5. **H2:** Kendall's tau-b across the eight ladder finals, comparing cloze vs lettered and raw vs
   normalized scoring, with a pre-stated reversal rule.
6. **H3:** TOST for lettered MMLU against 25% with a 2-point margin, at every sub-1B checkpoint.
7. **Bootstrap:** 10,000 resamples (the playbook says 1,000; more are needed for Holm's smallest
   threshold). Resampling is within subject for MMLU and by window for bits per byte.
8. **Ladder:** Team 3 E1 to E8, as above.

## Requests

| To | Request | Why |
| --- | --- | --- |
| Omar | Agree to or change `rq41/DECISION_LOG.md` before results are opened; align 350M results | Pre-registration; avoid two sets of numbers |
| Rania / Team 3 | Production run name, start date, first checkpoint date | Production scoring (D7) is otherwise impossible before December 1 |
| Robel | Lettered ARC, PIQA and HellaSwag task files (frozen by November 22); GW held-out task files | H2 scope; GW held-out benchmark |
| Yusra | Per-question overlap flags, keyed by task, split and question text | Clean vs overlapping comparison (D9) |
| RQ 4.2 | Which model needs base scores | Overdue base-score handoff |

## Next steps

| When | Work |
| --- | --- |
| November 20 | Verify the first wave 1 and suite jobs. Submit priority 2 and 3 if clean. Agree the analysis plan |
| November 21 to 23 | H1 statistics and noise table, H2/H3 tests, evidence audit, cost ledger, using the first results |
| November 24 | Everything still needing GPU time queued before Thanksgiving |
| November 25 to 30 | Remaining jobs finish; verdict tables, figures, compact-suite recommendation |
| December 1 | Results frozen |

Contamination and GW held-out results are included if their inputs arrive by November 27.
Otherwise they are reported as not available.

## Where things are

| What | Location |
| --- | --- |
| My Pegasus checkout | `/scratch/gw1b-class/users/hanc26/rq41-hc` |
| Results | `/scratch/gw1b-class/users/hanc26/rq41_outputs/` (one folder per batch) |
| Logs of every check and submission | `/scratch/gw1b-class/users/hanc26/rq41_logs/` |
| Frozen code used by each batch | `/scratch/gw1b-class/users/hanc26/rq41-snapshots/` |
| Analysis plan | `rq41/DECISION_LOG.md` |
| Suite code | `rq41/suite.py`, `suite_eval.py`, `suite_job.py`, `suite_analysis.py`, `bpb.py`, `suite.sbatch` |
| Operations scripts and plans | `rq41/ops/` (submission, checks, inventories), `rq41/ops/plans/` |

To check progress, run from the checkout:

```bash
squeue -u hanc26
bash rq41/ops/check_wave.sh /scratch/gw1b-class/users/hanc26/rq41_outputs/full3-all-20261120-014704
bash rq41/ops/check_suite.sh /scratch/gw1b-class/users/hanc26/rq41_outputs/suite-p1-core-20261120-023353
```

## Compute so far

Completed jobs before November 20: about 0.53 V100-hours (six jobs), plus about 0.2 for the two
corrected 350M checks. Queued work: 7 wave 1 jobs (estimated 5 to 10 V100-hours) and 26 suite
jobs (estimated 25 to 40 V100-hours; their wall-time limits add up to 108). Final figures come from
Slurm accounting and go into the cost ledger.
