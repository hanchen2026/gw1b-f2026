# RQ 4.1: exploratory 350M checkpoint evaluation

Prepared November 12, 2026. The fetched class repository's main branch remains
at `65d1695` (November 4). Team 3's E8 configuration is the largest configured
proxy, approximately 350M parameters. The repository's 1.15B production configuration
does not establish availability of production weights.

## Purpose

Establish checkpoint restoration, numerical repeatability, evaluation timing and
preliminary benchmark changes at the largest configured proxy size. The selected
candidate is Team 3's E8 AdamW run with learning rate 0.0048, weight decay 0.1,
3.5B target training tokens and seed 0. Its directory was present in the user's
earlier Pegasus listing; completion and retained checkpoints require a fresh check.

## Selection and execution

`submit_350m.py` reads the training summary and checkpoint metadata on Pegasus.
It requires completed training, a parameter count in the 350M range, and at least
two checkpoints with valid step/token metadata. It selects the oldest retained
checkpoint and the final checkpoint without inspecting benchmark scores. The final
checkpoint must match the completed summary. Parameter restoration is verified
subsequently by the existing GPU evaluation driver.

The script defaults to printing the plan. `--submit` checks for an active
`rq41-350m-smoke` job under the current user and submits one V100 job with a one-hour
limit. The existing `pair.sbatch` and `pair.py` perform the comparison. Each
submission saves the selection, command and returned Slurm job ID beside the
evaluation directory. The duplicate-name check covers ordinary sequential retries;
simultaneous submissions should be avoided.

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

The submission ceiling is one V100-hour. Actual allocated GPU time comes from
Slurm after completion. Inspect repeatability, sample counts and the saved
comparison before increasing question counts. Keep the existing three-seed jobs
and their results unless a separate cancellation is requested.
