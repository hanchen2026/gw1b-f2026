# Benchmark Reliability at 100M Parameters
## RQ 4.1 — Research Progress Report

**Han Chen · Team 4 · November 9, 2026**

A preliminary checkpoint comparison has been completed and validated on Pegasus.
The evaluation produced reproducible per-question scores and paired confidence
intervals for three benchmarks. An expanded experiment covering three training
seeds has been submitted. Results from the expanded experiment remain unverified
at the time of this report.

### Objective

RQ 4.1 investigates whether benchmark scores reliably distinguish improvements
in sub-billion-parameter language models. The current experiment measures changes
between earlier and later checkpoints of a 100M model, then repeats that comparison
across three training seeds. This design supports separate estimates of
question-sampling uncertainty and variation between training runs.

### Work completed

The evaluation workflow was prepared in a private Pegasus checkout on the
`rq41-hc` branch. Additions include a training-run inventory utility, a reusable
Slurm job script, and a driver that verifies checkpoint restoration, checks
repeatability, saves per-question outputs, and invokes paired statistical analysis.
Local validation passed 39 tests covering the new helpers and the existing
RQ 4.1 analysis code.

This work builds on Omar Imamverdiyev’s evaluation logging and statistical
foundation. Team 3 supplied the trained models. The current contribution covers
experiment preparation, model and checkpoint selection, job orchestration,
execution, and validation of the preliminary results.

### Experimental design

The saved configurations identify three matched AdamW runs with 100,092,672
parameters and initialization/data-order seeds 0, 1, and 2. Architecture, training
data, tokenizer, optimizer settings, schedule, batch size, and training horizon
are consistent across the three configurations.

| Component | Specification |
| --- | --- |
| Checkpoint comparison | Step 2000 → step 3814 |
| Training progress | 524,288,000 → 999,817,216 tokens, verified from seed-0 checkpoint metadata |
| Benchmarks | HellaSwag validation, ARC-Easy test, PIQA validation |
| Evaluation format | Zero-shot continuation scoring |
| Metrics | Raw accuracy and character-normalized accuracy |
| Question selection | Identical first N eligible examples at both checkpoints; fixed dataset revisions |
| Uncertainty estimation | 10,000 paired bootstrap resamples, fixed bootstrap seed |
| Reported intervals | Individual, unadjusted 95% percentile intervals |

Raw scoring selects the answer with the highest summed continuation
log-likelihood. Character-normalized scoring divides that likelihood by the
answer’s character length before selecting an answer. Paired resampling preserves
the correspondence between each question’s earlier and later outcomes.

### Preliminary results

The seed-0 evaluation completed successfully as **Slurm job 138705780**, with exit
code **0:0**. It used one V100 for **217 seconds**, equivalent to approximately
**0.0603 V100-hours**. Both checkpoints restored successfully. Repeated evaluation
of 150 questions produced identical predictions and metrics, with a maximum
absolute log-likelihood difference of **0.0**.

The main comparison evaluated 50 questions per benchmark at each checkpoint,
for 300 checkpoint-question evaluations. Two repeatability passes contributed
another 300 evaluations. All six accuracy comparisons are reported below.

| Benchmark | Scoring | Earlier accuracy | Later accuracy | Change | 95% paired interval |
| --- | --- | ---: | ---: | ---: | ---: |
| ARC-Easy | Raw | 28% | 36% | +8 pp | [−2, +18] pp |
| ARC-Easy | Character-normalized | 40% | 40% | 0 pp | [−8, +8] pp |
| HellaSwag | Raw | 36% | 34% | −2 pp | [−10, +6] pp |
| HellaSwag | Character-normalized | 46% | 52% | +6 pp | [−2, +14] pp |
| PIQA | Raw | 54% | 60% | +6 pp | [−6, +20] pp |
| PIQA | Character-normalized | 54% | 60% | +6 pp | [−6, +18] pp |

*Changes and interval endpoints are expressed in percentage points (pp).
Intervals describe question-sampling uncertainty conditional on these checkpoints.*

All six intervals include zero, leaving the direction of improvement unresolved
at this sample size. The HellaSwag point estimate changes direction under raw and
normalized scoring, providing a motivation for further analysis of scoring
sensitivity. Both intervals include zero; the result provides insufficient evidence
for a ranking-change conclusion under H2.

The completed experiment establishes successful checkpoint restoration,
repeatable inference, and a functioning paired-analysis workflow. Estimating
training-seed variation requires the expanded experiment.

### Three-seed expansion

Three jobs were submitted to evaluate the same checkpoint interval on 500 questions
per benchmark for each training seed. The expanded design includes **9,000 main
checkpoint-question evaluations** and 900 additional repeatability evaluations.
Evaluation settings and question selection are held constant across jobs.

| Training seed | Slurm job | Questions per benchmark per checkpoint | Last verified status |
| --- | --- | ---: | --- |
| 0 | 138706852 | 500 | Submitted |
| 1 | 138706853 | 500 | Submitted |
| 2 | 138706854 | 500 | Submitted |

Each job requests one V100 with a one-hour wall-time limit. The combined allocation
ceiling is three V100-hours; actual resource use will be reported after completion.
The first-500-example selection defines an expanded pilot. Full evaluation splits
remain outside the current experiment.

### Analysis plan and scope

The next analysis will report each seed’s benchmark scores, paired checkpoint
changes, and confidence intervals, together with the sample standard deviation
and range of scores across seeds. Agreement in the direction of checkpoint effects
will be assessed across the three runs. Question-sampling uncertainty and seed
variation will remain separate components of the report.

Formal H1 conclusions require a documented seed-spread criterion and the planned
paired tests with multiple-comparison correction. The broader study also requires
lettered-versus-cloze ranking comparisons for H2, MMLU equivalence testing for H3,
additional benchmarks, bits-per-byte evaluation, and contamination analysis.

The available models were trained on approximately **1B tokens per seed**, whereas
the proposal specifies **2B tokens**. They also use 250 warmup steps and float32
precision. Adoption of these runs for the main study requires an explicit protocol
revision. The current results support an exploratory evaluation of the available
models; the original training milestone remains outstanding.

### Reproducibility record

The completed evaluation is archived in
`rq41_outputs/seed0-smoke-20261109-010937/`. Its completion record, repeatability
report, checkpoint metadata, per-question records, and comparison report provide
the evidence for the preliminary results. The comparison report’s SHA-256 digest
matches the value recorded at completion.

The expanded experiment is stored on Pegasus under
`/scratch/gw1b-class/users/hanc26/rq41_outputs/three-seeds-500-20261109-112326`,
with separate directories for each seed. The execution entry point is
`rq41/pair.sbatch`, supported by `rq41/pair.py` and the existing RQ 4.1 evaluation
modules. Current expanded-run results and actual resource use are pending verification.
