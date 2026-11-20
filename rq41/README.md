# RQ 4.1 benchmark evaluation

This directory contains the scripts for measuring benchmark performance and its
uncertainty on saved GW1B models. The model weights are supplied by the training
teams. Evaluation loads those weights, scores benchmark examples, and writes
results into the evaluator's personal scratch directory.

This README is the operational guide. The dated meeting report records progress
at a particular time. Omar's original implementation and pilot notes are preserved
in [archive/OMAR_PILOT_README.md](archive/OMAR_PILOT_README.md); their historical
paths and status statements belong to that earlier run.

## Full-split jobs for 200M and 350M (prepared November 15)

The next RQ4.1 experiment evaluates **every example** in the pinned HellaSwag
validation, ARC-Easy test, and PIQA validation splits at an earlier and final
checkpoint. Four jobs cover 200M/350M × AdamW/Muon. Each model has one training
seed. These jobs extend the validated three-task experiment; the remaining
playbook tasks, lettered formats, BPB, and formal H1–H3 tests remain outstanding.
The five-task aggregate launcher documented later is a separate earlier handoff.

`submit_full.py` performs metadata-only planning on the login node. It reuses
checkpoint inspection from `submit_350m.py`, validates all selected models before
submission, matches checkpoint intervals within each size, and preserves public
`/scratch` paths. It saves selections, source checksums, commands, and job IDs.

`full.sbatch` requests one V100, two CPUs, 32 GB host memory, and a four-hour
maximum per job. It starts `pair.py --full-splits` on the allocated compute node.
`pair.py` retains restoration and repeatability checks, then uses `full_eval.py`
for its two main evaluations. `full_eval.py` reads the pinned task split lengths,
sets the existing adapter's integer cap to the longest split, and verifies that
each saved task has exactly its complete split count. Any count mismatch prevents
successful completion. The short repeated validation bundles are separate from
the main full-split results.

This avoids changing shared `gw1b/` modules or existing smoke-job arguments.
The adapter's saved `limit` is the discovered maximum split length. Each task's
actual full count is recorded in `early/full_split.json` and `late/full_split.json`.
The output includes the usual per-question records, raw and normalized scores,
10,000-resample paired intervals, logs, and `complete.json`. The statistical
intervals remain individual and unadjusted; full split coverage alone does not
complete the playbook's hypothesis tests or seed-noise analysis.

### Transfer from the Mac

Run from any directory in the Mac terminal:

```bash
scp /Users/hanc/Desktop/Project/gw1b-f2026/rq41/{submit_full.py,submit_350m.py,full.sbatch,full_eval.py,pair.py} \
  hanc26@pegasus.arc.gwu.edu:/scratch/gw1b-class/users/hanc26/rq41-hc/rq41/
```

This copies the new launcher, full-split wrapper and job script, plus the updated
shared helpers, into the existing private checkout. Current smoke-job arguments
continue to select the original limited-evaluation behavior.

### Preview on Pegasus

```bash
cd /scratch/gw1b-class/users/hanc26/rq41-hc
python3 -m rq41.submit_full --after-350m 138803273 138803274
```

The helper reads small run/checkpoint metadata files and prints all four selections
and submission commands. It loads no weights and requests no GPUs. The two IDs
identify the currently submitted AdamW and Muon validation jobs, respectively.
Keep the `/scratch` path in the `cd` command. If metadata validation fails, review
the error before submission.

### Submit on Pegasus, from the same checkout

```bash
python3 -m rq41.submit_full --after-350m 138803273 138803274 --submit
```

This queues four jobs. The 200M jobs have no dependency because their earlier
validation jobs already completed successfully. Each 350M job uses Slurm's
`afterok` dependency on its corresponding validation job. Slurm releases it only
after that job succeeds. Invalid failed dependencies request cancellation via
`--kill-on-invalid-dep=yes`. If Slurm has purged an old dependency ID, submission
can fail; preserve any earlier receipts and inspect the error before retrying.

All four jobs have a combined ceiling of 16 V100-hours. Four hours is a scheduling
allowance, not a measured runtime estimate or an A100-equivalent cost. Record actual
allocated GPU time after completion. This command submits evaluations of existing
weights; training is outside these jobs.

Results are saved under the printed personal directory:

```text
/scratch/gw1b-class/users/hanc26/rq41_outputs/full-pairs-<unique suffix>/
  selection.json
  <size>m-<optimizer>-command.txt
  <size>m-<optimizer>-job_id.txt
  200m-adamw/
  200m-muon/
  350m-adamw/
  350m-muon/
```

Each model folder receives `early/`, `late/`, repeatability evidence, comparison
and completion files. Slurm logs go to personal `jobs/rq41-full-<size>m-<optimizer>-<jobid>.out`.
A direct optimizer comparison requires a subsequent paired analysis of saved
records and a training-config review. These jobs calculate within-run checkpoint changes.

### Inspect scheduling on Pegasus

From any directory:

```bash
squeue -u hanc26
```

`PD` means pending; `Dependency` is expected while the corresponding 350M check
runs. `R` means running. For the four IDs printed by submission, use:

```bash
sacct -j ID1,ID2,ID3,ID4 --format=JobID,JobName%30,State,ExitCode,Elapsed,AllocTRES%60
```

Replace all four placeholders with actual IDs. This reads accounting without
requesting compute. Successful execution requires `COMPLETED`, exit `0:0`, and
saved completion/full-split evidence. If one submission fails after others succeed,
inspect the saved IDs before retrying. `--sizes 200` or `--sizes 350` limits planning
to a size; active duplicate full-job names are rejected.

Local checks cover alias preservation, split-count completeness, checkpoint
selection, dependency arguments, and stopping invalid plans. They do not establish
GPU runtime behavior; the scheduled outputs provide that evidence.

## Earlier experiment entry points

| Purpose | Entry point | Models evaluated | Outputs |
| --- | --- | --- | --- |
| Supply Team 3's requested five-benchmark scores | `bash rq41/evaluate_team3_350m.sh` to preview; add `--submit` to queue | Final 350M AdamW and Muon checkpoints | Aggregate task scores, experiment plan, exact commands and job receipts |
| Measure improvement during training with question-level uncertainty | `sbatch rq41/pair.sbatch CHECKOUT RUN EARLY LATE OUTPUT LIMIT` | Two checkpoints from one run | Per-question records, repeatability report and paired confidence intervals for three tasks |
| Select a matching 350M interval for the three-task smoke experiment | `python3 -m rq41.submit_350m --optimizer both` to preview; add `--submit` to queue | Earlier and final 350M checkpoints for each optimizer | Two scheduled calls to `pair.sbatch`, with saved selections and job IDs |
| Inspect run availability or prepare missing seed training | `gw1b python -m rq41.handoff ...` | Small configuration and metadata files | Inventory JSON or printed training commands |

The five-task route is the current Team 3 handoff. It uses the standard class
adapter, whose aggregate output supports a score table. Per-question logging and
confidence-interval support for all five tasks remain implementation work. The
three-task route already provides those outputs for HellaSwag, ARC-Easy and PIQA.

## What one benchmark example contains

A benchmark example contains a context or question, candidate answers and a known
correct-answer label. ARC-Easy and ARC-Challenge contain science questions.
HellaSwag supplies situations with alternative continuations. PIQA supplies practical
physical goals and alternative solutions. Winogrande supplies sentence-completion
choices. A “question” in our run counts means one such dataset example.

For an invented illustration, the context might be “A person wants to keep a drink
cold,” with choices “use an insulated bottle” and “use an open tray.” The evaluator
scores each choice as a continuation of the context. The model assigns probabilities
to the candidate's tokens; the adapter sums their log probabilities. The evaluator
selects a candidate according to the task's scoring rule and checks the stored
answer key. The answer key remains outside the model prompt.

Raw accuracy selects the candidate with the largest summed log-likelihood.
Where the task defines character-normalized accuracy, the score is first divided
by the answer text's Python character count, excluding the target delimiter.
Each selected answer contributes a correctness indicator, and accuracy is its mean.
For example, 260 correct predictions out of 500 examples gives 52% accuracy.
Zero-shot evaluation supplies zero worked demonstrations in the prompt.

## Where each part runs

The Mac holds the development checkout. `scp` transfers edited scripts to Pegasus.
The Pegasus login node runs lightweight metadata checks and submission commands.
Slurm schedules jobs onto compute nodes, where checkpoint loading and inference run.
The three-task statistical analysis also executes inside its Slurm allocation.

A pending job has reserved a place in the queue. The printed job ID identifies that
submission; it does not establish successful evaluation. Success is checked using
Slurm status, execution logs and the expected result files.

## File responsibilities and execution order

### Five-benchmark final-checkpoint evaluation

```text
Pegasus login node
  evaluate_team3_350m.sh
    -> activate.sh: select this checkout and class runtime settings
    -> bin/gw1b python: read small training/configuration metadata
    -> bin/gw1b run: submit one job per optimizer
       -> sbatch: queue slurm/run.sbatch with resource flags

Allocated compute node, separately for AdamW and Muon
  slurm/run.sbatch
    -> bin/gw1b-exec: enter the class container or virtual environment
    -> python -m gw1b.lm_eval_adapter
       -> load the explicit checkpoint and tokenizer
       -> lm-eval supplies benchmark questions and scoring rules
       -> model adapter calculates candidate answer likelihoods
       -> write aggregate score JSON under the specified --out directory
```

`evaluate_team3_350m.sh` owns the experiment selection and submission settings.
Its embedded Python reads both `summary.json` files, resolves each `config.yaml`,
and reads the final checkpoint's `meta/metadata`. These are metadata operations.
It requires completed training, model-size agreement, matching final steps and
training-token totals, and agreement between saved checkpoint and run configs.
It compares the resolved training configurations after excluding the optimizer
name and run labels. A mismatch stops the submission for review.

The script uses a temporary plan during preview. With `--submit`, it checks for
active jobs with the two evaluation names, creates a unique output directory,
copies the plan into it, and calls `gw1b run` once per optimizer. Each call returns
its submission receipt. `tee` prints that receipt and saves it in the batch folder.
If one submission fails, the script stops; an earlier successful submission keeps
its own job ID and should be reviewed before retrying.

`bin/gw1b`, `slurm/run.sbatch`, and `bin/gw1b-exec` are existing shared infrastructure.
The first translates command-line resource flags into a Slurm submission; the
second is the scheduled job wrapper; the third selects the installed runtime.
The model loading and scoring implementation remains in `gw1b/lm_eval_adapter.py`.

### Three-benchmark checkpoint-pair evaluation

```text
Pegasus login node
  sbatch rq41/pair.sbatch ...
  or submit_350m.py -> sbatch rq41/pair.sbatch ...

Allocated compute node
  pair.sbatch -> bin/gw1b-exec -> rq41/pair.py
    -> gw1b.rq41_checkpoint: restore and verify each selected checkpoint
    -> gw1b.lm_eval_adapter: evaluate the later checkpoint twice on up to 50/task
    -> gw1b.rq41_pilot.check_repeat: compare repeated predictions and likelihoods
    -> gw1b.lm_eval_adapter: evaluate earlier and later checkpoints at requested N
    -> gw1b.rq41_analysis: pair saved questions and bootstrap accuracy changes
    -> write complete.json after every stage succeeds
```

`pair.sbatch` specifies the resource defaults and passes positional arguments to
`pair.py`. Its defaults are one V100, two CPUs, 16 GB host memory and 30 minutes.
Explicit `sbatch` flags can override them. It expects a Slurm allocation.

`pair.py` owns the experiment sequence. It records the plan, runs each stage in
its own subprocess and log, and stops if a stage fails. All evaluations use the
fixed revisions in `pilot_revisions.json`, zero-shot prompts, evaluation seed zero
and batch size two. The two main evaluation bundles contain identical selected
questions. Repeated validation has separate bundles so it can be inspected independently.

`submit_350m.py` is the optional selector for that three-task experiment. It runs
with Python 3.6-compatible standard-library code on the login node, checks final
summaries and retained checkpoint metadata, and selects a common step/token interval.
It delegates computation to `pair.sbatch`. Its configuration checks are narrower
than those in the five-task launcher; training-config compatibility still needs
review before attributing a gap to optimizer choice.

`handoff.py` reads run inventories and prints proposed seed-training commands.
It uses `gw1b python` because it imports the class configuration loader. Its
`seed-plan` command requires a learning rate and rejects existing run directories.
Training ownership, recipe and budget need to be settled before executing those
printed submissions.

The existing `pilot.sbatch`, `smoke.sbatch`, `eval_job.sh`, `check_job.sh` and
`pilot_manifest.json` belong to the earlier pilot infrastructure. Their historical
usage is documented in the archived pilot README and `PROTOCOL_PILOT.md`.

## Current five-task settings and what each flag means

The selected run names are `team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0` and
`team3-e8-muon-lr4.8e-3-wd0.1-tok3.5B-s0`, under the shared Team 3 run root.
The checkpoint workbook lists AdamW's final step as 6675 and Muon as unfinished
at its snapshot. The launcher reads current completion metadata for both runs.

| Setting | Meaning |
| --- | --- |
| `--gpus 1 --gpu-type v100` | Allocate one V100 GPU to each job |
| `--time 02:00:00` | Allow each job at most two hours; actual runtime is measured afterward |
| `--mem 32G` | Request 32 GB host RAM; this is separate from GPU memory |
| `--name rq41-350m-five-<optimizer>` | Give Slurm a recognizable job name and log prefix |
| `-m gw1b.lm_eval_adapter` | Run the existing class evaluation module inside the scheduled job |
| `--run PATH` | Read the model configuration and checkpoint directory from this training run |
| `--step NUMBER` | Load the exact final checkpoint verified during planning |
| `--tasks ...` | Evaluate HellaSwag, ARC-Easy, ARC-Challenge, PIQA and Winogrande |
| `--num-fewshot 0` | Use zero worked examples in evaluation prompts |
| `--limit 1000` | Cap each task at 1,000 eligible examples |
| `--batch-size 2` | Process two likelihood requests per inference batch |
| `--out PATH` | Write aggregate results into the evaluator's personal optimizer folder |

At 1,000 examples for all five tasks, the two final models produce 10,000
model-question evaluations. Each example has several answer candidates, so the
number of candidate likelihood calculations is greater. The allocation ceiling
is four V100-hours across both jobs. The two-hour limit is an initial allowance;
use observed runtime to plan later work.

## Copy, preview and submit: commands with their effects

### Mac terminal: transfer the launcher

From any directory in the Mac terminal, run:

```bash
scp /Users/hanc/Desktop/Project/gw1b-f2026/rq41/evaluate_team3_350m.sh hanc26@pegasus.arc.gwu.edu:/scratch/gw1b-class/users/hanc26/rq41-hc/rq41/
```

`scp` copies the local shell script to the existing personal Pegasus checkout,
replacing that script's previous version. Authentication happens in the terminal.
This transfers code; it creates no GPU allocation. The Pegasus checkout must
already contain the class repository and the `rq41/` package.

### Pegasus terminal: enter the checkout and preview

```bash
cd /scratch/gw1b-class/users/hanc26/rq41-hc
bash rq41/evaluate_team3_350m.sh
```

`cd` chooses the private checkout. `bash` runs the shell script. With no flag,
it activates that checkout, reads both models' metadata and prints the exact
commands and resource requests. Preview performs no submission. If a summary
is missing or settings disagree, send the error for review before proceeding.

For a short usage explanation without metadata inspection:

```bash
bash rq41/evaluate_team3_350m.sh --help
```

### Pegasus terminal: submit after a successful preview

From the same checkout:

```bash
bash rq41/evaluate_team3_350m.sh --submit
```

`--submit` enables the two calls to `gw1b run`. Each queues one GPU job and returns
a job ID. Save both IDs and the printed results path. Submission does not wait
for execution to finish. Check existing job receipts before repeating a completed
experiment; the automatic duplicate check covers active jobs with the same names.

### Pegasus terminal: check status and inspect results

From any directory, substitute the actual job IDs into:

```bash
sacct -j JOB_ID_ADAMW,JOB_ID_MUON --format=JobID,JobName,State,ExitCode,ElapsedRaw,AllocTRES%80
```

`sacct` reads scheduler accounting. `State` shows pending/running/completed/failed
status, `ExitCode` records success or failure, and `ElapsedRaw` reports allocation
seconds. GPU-hours equal allocated GPU count times elapsed seconds divided by
3,600. Queue waiting time is excluded. Each current job allocates one GPU.

For the five-task route, inspect each aggregate score JSON and the job log after
Slurm reports completion. The standard adapter writes its result after evaluation
finishes; an interrupted run can have logs without a finished score JSON. A job
submission receipt establishes scheduling, and a completed result establishes
successful evaluation.

### Mac terminal: back up the complete batch

From any Mac directory, use the exact batch name printed at submission:

```bash
mkdir -p /Users/hanc/Desktop/Project/gw1b-f2026/rq41_outputs
scp -r hanc26@pegasus.arc.gwu.edu:/scratch/gw1b-class/users/hanc26/rq41_outputs/ACTUAL_BATCH_DIRECTORY /Users/hanc/Desktop/Project/gw1b-f2026/rq41_outputs/
```

`mkdir -p` creates the local destination. `scp -r` recursively copies the full
batch, including its plan and receipts. The original files remain on scratch.
Replace `ACTUAL_BATCH_DIRECTORY` before running this command.

## Exactly which files are saved

### Five-task batch

```text
/scratch/gw1b-class/users/hanc26/rq41_outputs/350m-team3-<unique suffix>/
  plan.json
  adamw-command.txt
  adamw-submission.log
  muon-command.txt
  muon-submission.log
  adamw/step<step>_<task names>.json
  muon/step<step>_<task names>.json
```

`plan.json` records resolved training configs, selected steps, training-token
counts, task names, inference settings, requested resources, the checkout's Git
commit and script/config checksums. The command files preserve the exact invocation.
The submission logs contain the job IDs and Slurm log locations. The aggregate
JSON files contain model identity, task scores and evaluation duration. The task
portion of the result filename is truncated by the existing adapter.

Main job logs are under `/scratch/gw1b-class/users/hanc26/jobs/`, with names such
as `rq41-350m-five-adamw-<jobid>.out`. Actual GPU allocation costs come from Slurm.

### Three-task pair bundle

| Output | Meaning |
| --- | --- |
| `plan.json` | Requested steps, fixed dataset revisions, sample limit and job identity |
| `restore-<step>.json` | Successful parameter restoration and actual checkpoint metadata |
| `repeat-a/`, `repeat-b/` | Separate repeated validation evaluations |
| `repeatability.json` | Comparison of repeated predictions, metrics and candidate likelihoods |
| `early/`, `late/` | Main checkpoint evaluations, including `records.jsonl`, manifests and summaries |
| `comparison.json` | Scores, paired changes and 95% bootstrap intervals |
| `complete.json` | All driver stages succeeded; includes comparison checksum |
| Stage `*.log` files | Diagnostics for each restoration, evaluation and analysis subprocess |

JSON is structured data with named fields. JSONL stores one JSON record per line;
`records.jsonl` contains one record per question. These records support later
paired comparisons and joins with contamination flags.

## What can be concluded from each route

A model's final-checkpoint score is its accuracy on the selected questions.
Comparing final AdamW and Muon scores measures the observed gap for those saved
runs. One seed per optimizer leaves optimizer-effect variability uncertain.
The five-task standard adapter route does not explicitly pin dataset revisions
or save the validated question-level bundles. A full frozen RQ 4.1 analysis
requires that additional logging and provenance support.

For the three-task route, each question has an earlier and later correctness
indicator. Their difference is +1, 0 or −1. The mean difference is the accuracy
change. Paired bootstrapping resamples question IDs with replacement, keeping
both outcomes together, and calculates 10,000 such means. The 2.5th and 97.5th
percentiles form the reported interval. Resampling uses saved scores on CPU.

For the completed seed-0 100M smoke run, normalized HellaSwag accuracy changed
from 46% to 52%, with a change interval of −2 to +14 percentage points. That
interval includes zero, leaving improvement uncertain at that sample size.
These intervals are individual and unadjusted and describe question uncertainty
conditional on those checkpoints. Seed spread must be calculated separately
from independent training runs. The direct cross-optimizer table and formal
corrected hypothesis tests remain analysis work.

## Team 3 handoff and current research scope

The supplied checkpoint workbook prioritizes final 200M and 350M optimizer pairs,
then 50M/100M pairs, then E6 token-budget comparisons. Its immediate request is
five-task evaluation with up to 1,000 questions per task. The original RQ 4.1
playbook additionally requires the broader suite, full splits, three-seed noise
analysis, format comparisons, MMLU equivalence testing, bits per byte and
contamination integration.

The workbook's 50M pair uses weight decay 0.1 for AdamW and 0.3 for Muon. Those
are differing recipes; review full configs before attributing their gap to the
optimizer alone. The listed 100M E6 2B-token branch pair has seed 0 and does not
supply the three independent seeds required by the original 2B-token design.

As a dated record, 100M smoke job 138705780 completed successfully. The expanded
100M jobs were submitted as 138706852/138706853/138706854. The 200M three-task
smoke jobs were submitted as 138747490/138747491. Their current states require
scheduler/output checks; submission is the latest verified state in this guide.
No successful 350M submission has been established in the conversation so far.

## Failures and safe retries

| Observation | Meaning and response |
| --- | --- |
| Missing `summary.json` | Completion cannot be established at that run path; inspect the run state |
| `finished` is false | The current launcher waits for completed training |
| Config or token mismatch | Review which settings differ and whether the comparison is scientifically appropriate |
| Matching active job exists | Inspect its job ID and logs before submitting another allocation |
| First submission succeeds, second fails | Preserve the first receipt; check its state before retrying the batch |
| Slurm `TIMEOUT` or `OUT_OF_MEMORY` | Inspect the stage log and resource use before changing limits |
| Aggregate JSON absent | Evaluation may be pending, incomplete or failed; inspect Slurm and the main log |
| Pair `complete.json` absent | A pair-driver stage did not complete; inspect its separate stage logs |

The current five-task launcher stops on any exact configuration mismatch beyond
optimizer and run labels, including operational fields. A mismatch needs review;
it is not evidence by itself that the models are scientifically incomparable.
Likewise, metadata agreement establishes a planned comparison; successful model
restoration is established during compute-node execution.

## Repository conventions, testing and ownership

Team 3's experiment scripts preview commands and accept `--submit` to queue jobs.
The class team playbook asks teams to keep configurations and analysis code in
Git and report costs, while keeping datasets and model checkpoints outside Git.
The generated `rq41_outputs/` directory is ignored by this repository.

Shell tests use fake launchers and scheduler responses to verify preview,
submission blocking and saved receipts. They exercise orchestration on local
synthetic inputs. Real checkpoints, dataset downloads, runtime compatibility and
GPU behavior require the Pegasus runs and their recorded evidence.

All additions described here are in `rq41/` on `rq41-hc`. The existing adapter,
model implementation and shared Slurm wrapper keep their original responsibilities.
The dated meeting report preserves attribution and actual results separately
from this operational documentation.
