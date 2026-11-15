# Team 3 final-checkpoint benchmark evaluation

`evaluate_team3_350m.sh` implements the priority-1 350M comparison described in
Team 3's checkpoint workbook. It evaluates the final AdamW and Muon checkpoints
on HellaSwag, ARC-Easy, ARC-Challenge, PIQA and Winogrande, with up to 1,000 examples
per task, zero-shot prompts and batch size 2.

## Repository conventions

Team 3's `experiments/README.md` and `_common.sh` establish a preview-first launch
pattern: commands are printed by default and `--submit` queues them. The shared
`docs/TEAM_PLAYBOOK.md` asks teams to publish configs and analysis code and keep
checkpoints and data outside Git. `docs/STUDENT_GUIDE.md` documents `gw1b run`
for batch jobs and requires reporting experiment metrics and resource costs.

This script follows those conventions within `rq41/`. The earlier terminal block
was a valid one-off submission, but depended on shell variables and lacked a
persisted experiment plan. The file provides a versioned entry point with fixed
settings and saved submission evidence.

## Running on Pegasus

From the private checkout, preview the selected final steps and job commands:

```bash
cd /scratch/gw1b-class/users/hanc26/rq41-hc
bash rq41/evaluate_team3_350m.sh
```

The script activates its own checkout and reads small summaries, saved configs
and checkpoint metadata through the class Python environment. It requires completed
training, matching final steps/token counts and training configurations that differ
only in optimizer and run labels. If a check fails, inspect the reported difference.
Parameter restoration happens when the evaluation jobs load their selected models.

After reviewing the preview, submit:

```bash
bash rq41/evaluate_team3_350m.sh --submit
```

The login node performs metadata inspection and scheduling. Each Slurm job requests
one V100, 32 GB of host RAM and a two-hour ceiling. The combined ceiling is four
V100-hours; measure actual allocation time with `sacct` after completion. The
two-hour limit is an initial allowance, not a measured runtime prediction.

## Outputs and restart behavior

Each submission creates a unique directory under
`$GW1B_USER_DIR/rq41_outputs/350m-team3-*`. It contains `plan.json`, each exact
command, submission transcripts with job IDs, and optimizer-specific result
folders. The plan includes resolved training configs, verified final steps/tokens,
resource requests, Git commit and script checksum. The adapter writes an aggregate
JSON result in each optimizer folder. Job logs are under `$GW1B_USER_DIR/jobs`.

An active job with either requested name blocks another submission. If the second
submission fails after the first succeeds, retain the first job ID and review its
state before retrying. Completed jobs also require review before rerunning, because
the active-job check does not identify completed duplicates. Keep all evidence and
back up results outside scratch.

## Analysis scope

The standard adapter used here saves aggregate benchmark scores. The five-task
evaluation supplies Team 3's requested comparison, while validated per-question
logging and confidence-interval analysis for ARC-Challenge and Winogrande remain
implementation work. Dataset revisions are not explicitly pinned by this standard
adapter route; the existing pinned three-task RQ 4.1 driver is a separate protocol.
Archive the runtime/task versions and dataset details before treating these results
as a frozen full RQ 4.1 study. Each optimizer has one training seed in this comparison.
