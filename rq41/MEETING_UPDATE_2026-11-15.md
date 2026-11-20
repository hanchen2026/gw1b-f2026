# RQ 4.1 — Benchmark reliability progress report

**Han Chen · Team 4 · November 15, 2026**  
**Status: preliminary evaluations completed; full-suite evaluation pending**

## Where my work stands

I have completed a three-seed evaluation of the available 100M AdamW models on
HellaSwag, ARC-Easy, and PIQA, using 500 examples per benchmark at two training
checkpoints. I have also completed 50-example evaluations of the 200M AdamW and
Muon models. All five experiments passed their repeatability checks and saved
per-question results and paired confidence intervals.

The clearest preliminary pattern is an increase in ARC-Easy raw accuracy across
all three 100M seeds. The normalized scores provide weaker evidence of improvement.
The 200M samples are small, and their intervals leave checkpoint improvements
uncertain. I have submitted corrected 350M jobs for both optimizers; their outcomes
are still pending verification in this report.

My next step is full evaluation, following the RQ 4.1 playbook. The current
three-task pipeline is a working foundation. Completing the broader suite and
its analyses is still substantial remaining work.

## What I am trying to establish

RQ 4.1 asks how reliably our benchmarks detect progress in models below one billion
parameters. A score can vary with the questions evaluated, the training seed, and
the scoring format. My work is to measure those sources of variation and establish
when a checkpoint difference is large enough to support a conclusion.

The playbook sets out three hypotheses:

- **H1 — sensitivity to learning:** HellaSwag, ARC-Easy, PIQA, LAMBADA, and bits per
  byte should separate neighboring checkpoints beyond training-seed noise, while
  Winogrande, ARC-Challenge, and MMLU are expected to be less sensitive.
- **H2 — scoring sensitivity:** cloze versus lettered multiple-choice prompts and
  length normalization can change model rankings.
- **H3 — MMLU near chance:** MMLU should stay within two percentage points of 25%
  chance performance at every sub-1B checkpoint, assessed with an equivalence test.

The completed experiments address part of H1 and provide preliminary observations
about normalization. The cloze-versus-lettered ranking analysis and MMLU equivalence
tests are still outstanding.

## My contribution and the existing work I used

I used Team 3's saved models and built on Omar's existing RQ 4.1 logging,
checkpoint-validation, and paired-analysis code. My work so far has covered
preparing the experiments, selecting checkpoint pairs, submitting jobs on Pegasus,
checking their execution and saved outputs, and interpreting the preliminary results.
Team 3 supplied the trained weights used here.

I have kept my work in the `rq41/` area of the private `rq41-hc` checkout. On Pegasus,
that checkout is `/scratch/gw1b-class/users/hanc26/rq41-hc`. Results are stored in my
personal scratch area. This report documents work verified from the supplied job
accounting and result files; publication of the branch to a shared remote has not
been confirmed.

## How the evaluation works

A checkpoint is a saved set of model weights from a particular training step.
For each run, I evaluate an earlier and a later checkpoint on the same selected
questions. The evaluator scores the candidate answers, selects an answer under
the task's scoring rule, and records whether that answer is correct.

The current tasks are HellaSwag validation, ARC-Easy test, and PIQA validation.
HellaSwag tests plausible continuations, ARC-Easy tests science questions, and
PIQA tests practical physical reasoning. The runs use zero-shot continuation
prompts, fixed dataset revisions, an evaluation seed of zero, and an inference
batch size of two. The pilot selects the first N eligible examples.

I report both raw accuracy and character-normalized accuracy. Raw scoring uses
summed candidate log-likelihood. Normalized scoring divides that value by the
answer's length in characters before choosing an answer. The playbook treats
normalized accuracy as primary where the task defines it.

The analysis pairs each question's earlier and later outcomes. It uses 10,000
bootstrap resamples with a fixed seed to calculate individual 95% percentile
intervals. Resampling operates on saved results. These intervals describe question
uncertainty conditional on the selected checkpoints. Training-seed variation is
measured separately. The intervals currently have no multiple-testing adjustment.

A change of +4 percentage points means, for example, accuracy increasing from
40% to 44%. An interval spanning zero leaves the direction of improvement uncertain.
A positive interval is preliminary evidence of improvement under this analysis;
formal H1 conclusions also require the playbook's seed-spread criterion and
Holm–Bonferroni correction.

## Execution record

| Experiment | Job ID | Sample per task | Verified state | Elapsed |
| --- | --- | ---: | --- | ---: |
| 100M seed-0 initial check | 138705780 | 50 | Completed, exit 0:0 | 3m 37s |
| 100M seed 0 | 138706852 | 500 | Completed, exit 0:0 | 5m 21s |
| 100M seed 1 | 138706853 | 500 | Completed, exit 0:0 | 7m 22s |
| 100M seed 2 | 138706854 | 500 | Completed, exit 0:0 | 5m 38s |
| 200M AdamW | 138747490 | 50 | Completed, exit 0:0 | 5m 12s |
| 200M Muon | 138747491 | 50 | Completed, exit 0:0 | 4m 47s |
| 350M AdamW, original attempt | 138803267 | Planned 50 | Failed, exit 2:0 | Not recorded here |
| 350M Muon, original attempt | 138803268 | Planned 50 | Failed, exit 2:0 | Not recorded here |
| 350M AdamW, corrected submission | 138803273 | Planned 50 | Submitted; outcome unverified | Pending verification |
| 350M Muon, corrected submission | 138803274 | Planned 50 | Submitted; outcome unverified | Pending verification |

The six completed jobs total 31 minutes 57 seconds of recorded job elapsed time.
With the requested one V100 per job, this corresponds to approximately 0.5325
V100-hours. Final cost accounting should retain Slurm's allocated-resource fields.
This subtotal excludes the failed and resubmitted 350M jobs. A100-equivalent cost
and dollar figures have not been calculated.

The three 100M expanded runs cover 9,000 main model-question evaluations:
three seeds × two checkpoints × three tasks × 500 questions. Their repeated
validation passes add 900. Each 200M experiment covers 300 main evaluations and
300 repeated validation evaluations. Scoring several candidate answers requires
multiple likelihood calculations per question.

## Repeatability and saved evidence

Each of the five expanded-100M and 200M experiments repeated the later checkpoint
on 150 examples, comprising 50 from each task. Every check reported identical
predictions and metrics, with maximum absolute candidate log-likelihood difference
of 0.0. This establishes repeatability on those tested subsets.

All three 100M runs have completion markers reporting success, comparison files,
and earlier/later question records. The 200M runs completed successfully in Slurm
and have the expected completion, comparison, and question-record files. The
comparison reports identify real restored checkpoints, their parameter counts,
training seeds, steps, and token totals.

## 100M results across three training seeds

These models have **100,092,672 parameters**. Initialization and data-order seeds
are 0, 1, and 2. Each comparison covers **step 2000 to step 3814**, or
**524,288,000 to 999,817,216 training tokens**, with 500 questions per task.

The following tables preserve both scoring rules. Changes and interval endpoints
are in percentage points, rounded to one decimal place.


### Seed 0

| Benchmark | Scoring | Earlier | Later | Change | 95% paired interval |
| --- | --- | ---: | ---: | ---: | ---: |
| ARC-Easy | Raw | 43.0% | 49.6% | +6.6 pp | [+3.2, +10.0] pp |
| ARC-Easy | Normalized | 40.6% | 42.8% | +2.2 pp | [-0.4, +4.8] pp |
| HellaSwag | Raw | 32.8% | 32.8% | +0.0 pp | [-2.2, +2.2] pp |
| HellaSwag | Normalized | 38.6% | 38.0% | -0.6 pp | [-3.2, +2.0] pp |
| PIQA | Raw | 59.6% | 60.8% | +1.2 pp | [-1.6, +4.0] pp |
| PIQA | Normalized | 57.6% | 60.2% | +2.6 pp | [-0.6, +5.8] pp |


### Seed 1

| Benchmark | Scoring | Earlier | Later | Change | 95% paired interval |
| --- | --- | ---: | ---: | ---: | ---: |
| ARC-Easy | Raw | 46.0% | 49.8% | +3.8 pp | [+0.2, +7.2] pp |
| ARC-Easy | Normalized | 42.6% | 46.0% | +3.4 pp | [+0.4, +6.4] pp |
| HellaSwag | Raw | 33.4% | 34.2% | +0.8 pp | [-1.0, +2.6] pp |
| HellaSwag | Normalized | 37.2% | 38.4% | +1.2 pp | [-1.6, +4.0] pp |
| PIQA | Raw | 58.0% | 62.2% | +4.2 pp | [+1.6, +6.8] pp |
| PIQA | Normalized | 58.0% | 60.0% | +2.0 pp | [-0.8, +4.8] pp |


### Seed 2

| Benchmark | Scoring | Earlier | Later | Change | 95% paired interval |
| --- | --- | ---: | ---: | ---: | ---: |
| ARC-Easy | Raw | 42.6% | 46.2% | +3.6 pp | [+0.4, +6.8] pp |
| ARC-Easy | Normalized | 41.4% | 42.0% | +0.6 pp | [-2.2, +3.4] pp |
| HellaSwag | Raw | 32.4% | 32.6% | +0.2 pp | [-1.8, +2.2] pp |
| HellaSwag | Normalized | 37.0% | 38.2% | +1.2 pp | [-1.4, +3.8] pp |
| PIQA | Raw | 58.2% | 59.0% | +0.8 pp | [-1.8, +3.4] pp |
| PIQA | Normalized | 58.8% | 59.0% | +0.2 pp | [-2.6, +2.8] pp |


### Interpretation across seeds

ARC-Easy raw accuracy increases by 6.6, 3.8, and 3.6 points. All three individual
intervals lie above zero. That is the strongest preliminary learning signal in
these runs. Under normalized scoring, the gains are 2.2, 3.4, and 0.6 points, and
only seed 1 has an interval entirely above zero. I need to retain both results
and follow the frozen primary metric when drawing conclusions.

HellaSwag shows small changes under both scoring rules. Every interval spans zero,
and normalized accuracy decreases slightly in seed 0. PIQA improves in direction
across all three seeds, but all normalized intervals span zero. Its raw interval
lies above zero only in seed 1.

For a descriptive view of training variation, I calculated the range of final
normalized scores across seeds: highest minus lowest score.

| Benchmark | Seed 0 final | Seed 1 final | Seed 2 final | Final-score range |
| --- | ---: | ---: | ---: | ---: |
| ARC-Easy | 42.8% | 46.0% | 42.0% | 4.0 pp |
| HellaSwag | 38.0% | 38.4% | 38.2% | 0.4 pp |
| PIQA | 60.2% | 60.0% | 59.0% | 1.2 pp |

These ranges are provisional descriptive estimates from three runs. Before using
them in the formal noise table, I need to verify matching question identities and
protocols across seeds and retain the full configuration comparison. Each within-run
paired analysis already checks its own earlier/later question correspondence.

The results show why score changes need uncertainty estimates and a stated scoring
rule. They do not yet establish a final H1 verdict. H2 still requires the planned
format comparisons, rankings, and Kendall's tau with a bootstrap interval.

## 200M AdamW results

The model has **200,573,952 parameters**. This seed-0 comparison covers
**step 3000 to step 3814**, or **1,572,864,000 to 1,999,634,432 training tokens**.
The sample is 50 questions per task.


| Benchmark | Scoring | Earlier | Later | Change | 95% paired interval |
| --- | --- | ---: | ---: | ---: | ---: |
| ARC-Easy | Raw | 36.0% | 36.0% | +0.0 pp | [-8.0, +8.0] pp |
| ARC-Easy | Normalized | 44.0% | 42.0% | -2.0 pp | [-8.0, +4.0] pp |
| HellaSwag | Raw | 36.0% | 34.0% | -2.0 pp | [-6.0, +0.0] pp |
| HellaSwag | Normalized | 46.0% | 50.0% | +4.0 pp | [+0.0, +10.0] pp |
| PIQA | Raw | 60.0% | 62.0% | +2.0 pp | [-8.0, +12.0] pp |
| PIQA | Normalized | 60.0% | 60.0% | +0.0 pp | [-6.0, +6.0] pp |


HellaSwag normalized accuracy increases by four points, equivalent to two additional
correct answers out of 50. Its interval touches zero. ARC-Easy's normalized score
decreases by two points, and PIQA stays unchanged. All normalized intervals contain
zero. HellaSwag's raw change is negative while its normalized change is positive,
which motivates checking scoring sensitivity on the full evaluation set.

This run establishes that the 200M AdamW evaluation completed and saved usable
question-level evidence. The sample leaves the checkpoint effects uncertain.

## 200M Muon results

Muon has the same parameter count, checkpoint steps, training-token interval, and
sample size as the 200M AdamW comparison. Its initialization and data-order seeds
are both zero.


| Benchmark | Scoring | Earlier | Later | Change | 95% paired interval |
| --- | --- | ---: | ---: | ---: | ---: |
| ARC-Easy | Raw | 38.0% | 40.0% | +2.0 pp | [-6.0, +12.0] pp |
| ARC-Easy | Normalized | 40.0% | 40.0% | +0.0 pp | [-10.0, +10.0] pp |
| HellaSwag | Raw | 36.0% | 38.0% | +2.0 pp | [+0.0, +6.0] pp |
| HellaSwag | Normalized | 52.0% | 54.0% | +2.0 pp | [-4.0, +10.0] pp |
| PIQA | Raw | 62.0% | 68.0% | +6.0 pp | [+0.0, +14.0] pp |
| PIQA | Normalized | 62.0% | 68.0% | +6.0 pp | [-2.0, +14.0] pp |


PIQA has the largest observed normalized increase, from 62% to 68%. That represents
three additional correct answers. Its interval is −2 to +14 points, so the direction
remains uncertain. HellaSwag increases by two points and ARC-Easy stays unchanged;
both intervals span zero.

The saved intervals compare earlier and later checkpoints within each optimizer.
A direct AdamW-versus-Muon claim requires a separate paired comparison of their
question records, verification of their training configurations, and an explicit
acknowledgment that there is one training seed per optimizer. I have not completed
that cross-optimizer analysis.

I also cannot infer a model-size effect by comparing these 50-question 200M scores
with the 500-question 100M scores. Those samples and training-token histories differ.
A scaling analysis requires a consistent evaluation protocol and documented models.

## 350M attempts, failure, and current status

I submitted initial 350M AdamW and Muon smoke jobs as 138803267 and 138803268.
Both failed with exit code 2. The AdamW log shows failure while opening the saved
training configuration, before benchmark evaluation began.

The submission helper had expanded the public `/scratch/...` path into the
login node's `/gpfs/automountdir/gpfs/scratch/...` path. The latter was unavailable
inside the compute environment. The helper was changed to preserve the `/scratch`
path, and a regression test was added to check that a filesystem alias survives
selection and submission. All 11 local submission tests passed. Muon's original
failure log has not been inspected in the evidence used for this report, so its
exact failure cause remains unconfirmed.

I resubmitted AdamW as **138803273** and Muon as **138803274**. Their output root is:

```text
/scratch/gw1b-class/users/hanc26/rq41_outputs/350m-smoke-wyc72d8v/
```

These submissions request an earlier/final checkpoint comparison on the three
supported tasks, with 50 questions per task and one V100 for up to one hour each.
The actual selected steps are saved in the batch's selection file. Successful
completion and compute-environment validation of the fix are still unverified.
I have no 350M benchmark findings to report yet.

## Why I started with 50 questions

The playbook requires an initial `--limit 50` check on a V100. I used that stage to
verify restoration, execution, repeatability, and saved outputs. The first 350M
attempt exposed a path problem before a larger evaluation could run.

Fifty questions gives coarse measurements: one answer changes accuracy by two
percentage points. The 200M intervals demonstrate the resulting uncertainty.
Those successful checks have served their purpose. My next evaluation stage will
use full splits after the required task support and settings are verified.

## Files and responsibilities

| File | Role in my workflow |
| --- | --- |
| `rq41/submit_350m.py` | Reads 350M completion/checkpoint metadata, selects a common interval, previews or submits two jobs, and saves receipts |
| `rq41/pair.sbatch` | Defines the Slurm allocation and starts the driver inside the class runtime |
| `rq41/pair.py` | Coordinates restoration checks, repeated evaluation, main checkpoint evaluations, paired analysis, and completion recording |
| `rq41/pilot_revisions.json` | Records dataset revisions used by the current three-task pipeline |
| `gw1b/lm_eval_adapter.py` and existing `gw1b/rq41_*` modules | Provide model scoring, validated question logging, checkpoint checks, and statistical analysis |
| `rq41/evaluate_team3_350m.sh` | Separate five-task aggregate-score launcher; its output lacks the validated per-question bundles needed for the complete RQ 4.1 analysis |

The login node handles lightweight planning and submission. Slurm assigns compute
nodes for checkpoint loading and inference. The paired analysis runs within the
same job allocation. Model checkpoints stay in the training teams' run directories;
my evaluation outputs go to my own scratch directory.

Each experiment's `plan.json` records its settings. `early/records.jsonl` and
`late/records.jsonl` save one record per question. `repeatability.json` records the
repeat check, `comparison.json` stores the scores and intervals, and `complete.json`
marks successful completion of the driver. Stage logs preserve diagnostic messages.
Submission batches also save the selection, commands, and job IDs.

## Results locations

All paths below are on Pegasus under
`/scratch/gw1b-class/users/hanc26/rq41_outputs/`.

| Batch directory | Contents |
| --- | --- |
| `seed0-smoke-20261109-010937/` | Initial 100M smoke results; previously backed up and inspected |
| `three-seeds-500-20261109-112326/` | Completed 100M comparisons in `seed0/`, `seed1/`, and `seed2/` |
| `200m-both-20261112-015920/` | Completed 200M checks in `adamw/` and `muon/` |
| `350m-smoke-t5ql77b6/` | Original failed 350M attempts and submission evidence |
| `350m-smoke-wyc72d8v/` | Corrected 350M submissions; completion pending verification |

Slurm logs are under `/scratch/gw1b-class/users/hanc26/jobs/`. I still need to
confirm complete local backups of the expanded 100M and 200M batches. The initial
100M smoke backup was previously verified.

## Remaining work against the playbook

The original schedule remains the reference. The dates below describe the planned
milestones; they have not been shifted to match my current progress.

| Original milestone | Current position and remaining work |
| --- | --- |
| Oct 20: frozen suite specification | Current pilot covers three tasks; full seven-task, format, split, version, and metric specification still needs completion/verification |
| Oct 27: shared reproducible protocol and question logging | Three-task logging is working; full-suite logging and an independent reproduction of the shared protocol remain outstanding |
| Oct 29: three 100M seeds at 2B tokens and noise table | Three available 1B-token seeds evaluated on 500 examples/task; required 2B-token design and finalized noise table remain outstanding |
| Nov 2: experiment and cost table | Completed-job timing is recorded here; full experiment plan and A100-hour budget still need completion |
| Oct 28–Nov 9: proxy ladder and signal analysis | Preliminary 100M and 200M comparisons completed; consistent full ladder analysis and planned signal-to-noise measures remain outstanding |
| Nov 10: protocol/noise-table input to go/no-go | Complete deliverables and handoff are unverified |
| Before Nov 12: base-model suite scores for RQ 4.2 | Full-suite base scores and handoff remain unverified |
| Nov 14–17: GW held-out tasks and contamination integration | Task availability and overlap-flag handoff need verification; scoring and clean-subset analysis remain outstanding |
| Nov 17 onward: intermediate production checkpoints | Verify availability and begin scoring with the completed protocol |
| Nov 21–Dec 1: remaining production evaluations | Plan to score checkpoints within about two days of arrival and queue work before Nov 25 |
| Dec 1: frozen results and H1–H3 verdicts | Full analyses, compact-suite recommendation, and final tables remain outstanding |
| Dec 8–10 / Dec 17: presentation / report | This report records current progress; final figures and report sections will follow the completed analyses |

The full suite includes HellaSwag, ARC-Easy, ARC-Challenge, PIQA, Winogrande,
LAMBADA, and MMLU, plus bits per byte on the fixed held-out data. LAMBADA and
Winogrande have task-specific metrics; normalized multiple-choice accuracy cannot
be applied uniformly. H2 requires the frozen lettered task definitions and
MMLU's continuation counterpart. Bits per byte uses the specified 50 batches of eight.

The current bootstrap count is 10,000 from the exploratory pilot; the playbook's
noise-table procedure specifies 1,000 resamples. I need to document the selected
setting in the finalized protocol. Any change to the frozen suite needs a versioned
decision and consistent reevaluation of affected results.

## My next steps

First, I will check the corrected 350M job states, logs, completion files, and
repeatability reports. That will establish whether both models can be evaluated
successfully with the repaired path handling.

Next, I will prepare full-split evaluations for the supported tasks and finish the
remaining suite integration. The current pair driver requires a positive sample
limit, so the full-split entry point and task-specific logging need explicit
implementation and validation before submission. I will record the checkpoint IDs,
formats, dataset versions, expected outputs, and estimated resource costs in advance.
Successful 200M validation checks can support that next stage at unchanged settings.

For the seed study, I will verify whether the required matched 100M 2B-token runs
are available. Reusing the present 1B-token runs for the main claim would require
a documented design revision. I will keep their completed exploratory findings.

Once the full results are available, I will assemble the per-seed noise table,
apply the planned H1 criterion and correction, compare format rankings for H2,
and perform MMLU equivalence testing for H3. I will also incorporate the supplied
contamination flags and GW held-out tasks when available. These are the remaining
steps toward a defensible recommendation about which benchmarks the class should
trust at this scale.

## Evidence used for this report

This report is based on the Pegasus accounting output and result-file listings
reviewed on November 15, the five pasted repeatability/comparison reports, the
350M error log and submission receipts, and the earlier November 9 progress record.
The research requirements and original dates follow *Team 4 Playbook — RQ 4.1
Benchmark Reliability (Omar, Han), v2*. Current 350M outcomes, full benchmark scores,
and formal hypothesis verdicts are pending verification or completion.
