# RQ 4.1: exploratory 350M checkpoint evaluation

Prepared November 12, 2026. The fetched class repository's main branch remains
at `65d1695` (November 4). Team 3's E8 configuration is the largest configured
proxy, approximately 350M parameters. The repository's 1.15B production configuration
does not establish availability of production weights.

## Purpose

Establish checkpoint restoration, numerical repeatability, evaluation timing and
preliminary benchmark changes at the largest configured proxy size. The selected
candidates are Team 3's E8 AdamW and Muon runs with learning rate 0.0048, weight
decay 0.1, 3.5B target training tokens and seed 0. Their directories were present
in the user's earlier Pegasus listing; completion and retained checkpoints require
a fresh check.

## Selection and execution

`submit_350m.py` reads the training summary and checkpoint metadata on Pegasus.
It requires completed training, a parameter count in the 350M range, and at least
two checkpoints with valid step/token metadata. It selects the oldest retained
checkpoint and the final checkpoint without inspecting benchmark scores. With
`--optimizer both`, both runs are checked before submission; the oldest shared
step/token pair and a shared final checkpoint define their common interval. The final
checkpoint must match the completed summary. Parameter restoration is verified
subsequently by the existing GPU evaluation driver.

The script defaults to printing the plan. `--optimizer both --submit` checks for
active jobs with the legacy name or either optimizer-specific name and submits
one V100 job per optimizer, each with a one-hour limit. The existing `pair.sbatch`
and `pair.py` perform each within-run comparison. A common batch directory stores
both selections and each submitted command/job ID; the evaluation directories are
named `adamw` and `muon`. The duplicate-name check covers ordinary sequential retries;
simultaneous submissions should be avoided. If the second submission fails, retain
the first job ID and inspect its state before retrying.

## Evaluation settings

Evaluate 50 questions each from HellaSwag, ARC-Easy and PIQA at both checkpoints,
using the existing pinned revisions, zero-shot continuation templates, batch size
2 and evaluation seed 0. Repeat the later checkpoint's 150-question evaluation
before the main comparison. Save raw and character-normalized accuracy with
10,000-replicate paired-bootstrap intervals. The driver records per-question
scores and provenance and writes a completion marker after successful analysis.

## Interpretation and next stage

This is a single-seed, three-task exploratory comparison. Its intervals are
individual and unadjusted. It supplies a larger-model data point for RQ 4.1 and
timing evidence for a subsequent larger evaluation. H2 lettered-format ranking
tests, H3 MMLU equivalence tests and full-suite conclusions require additional work.

The oldest retained checkpoint may be close to the final checkpoint because earlier
checkpoints were pruned. Record the selected token interval. Comparing its effect
directly with the 100M study requires accounting for different training intervals
and training recipes. The three matched 100M seeds remain the current source for
estimating seed variation.

For both optimizers, the submission ceiling is two V100-hours. Actual allocated GPU time comes from
Slurm after completion. Inspect repeatability, sample counts and the saved
comparison before increasing question counts. Keep the existing three-seed jobs
and their results unless a separate cancellation is requested.

Each optimizer contributes 300 main checkpoint-question evaluations and 300
repeatability evaluations. The two jobs produce separate checkpoint-effect reports.
A direct AdamW-versus-Muon analysis must additionally validate question alignment,
training configurations and evaluation settings. The same initialization/data-order
seed across optimizers provides one paired training condition; replication across
additional training seeds is needed to assess optimizer-effect variability.
