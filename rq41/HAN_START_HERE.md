# Han's RQ 4.1 handoff

Prepared November 8, 2026. Start with steps 1–2 and bring back the inventory output.
The scripts and tests in this handoff live in `rq41/`. Run commands from the
repository root so Python can find both `rq41` and `gw1b`.

## What you and Omar need to produce

Your research question is: **which benchmarks reliably detect improvement in small
language models, given question-sampling uncertainty and variation between training seeds?**

| Part | What you measure | Evidence required |
| --- | --- | --- |
| H1 | Checkpoint improvement compared with seed spread | Three matched 100M runs; identical questions at matched earlier/later token counts; paired intervals and planned corrected tests |
| H2 | Changes in model rankings under scoring formats | Cloze and lettered tasks, raw and character-normalized scores, paired question results, Kendall's tau with uncertainty |
| H3 | Whether MMLU is within 23%–27% | A defined MMLU aggregation rule and equivalence tests at each checkpoint |
| Later integration | Sensitivity to contamination and performance on the GW set | Yusra's question-level flags and the task files supplied with Robel |
| Final handoff | A compact suite other teams can use | Reproducible protocol, noise/results/cost tables, figures and explanations |

The playbook assigns the contamination scan to Yusra. Your part is joining her
flags to evaluation records and reporting the resulting scores.

As of November 8, the documents' October 27–29 milestones and November 2 experiment
table deadline have passed. November 10 is the next team decision point. Prioritize
an accurate status, usable checkpoints, and a concrete run plan. The documents
schedule contamination integration for November 17 and final results for December 1.

## What the repository already gives you

* `gw1b/lm_eval_adapter.py --rq41`: detailed per-question records for HellaSwag,
  ARC-Easy and PIQA, including candidate log-likelihoods and reproducibility metadata.
* `gw1b/rq41_analysis.py`: individual 95% question-bootstrap intervals and paired
  later-minus-earlier intervals. It validates that the two evaluations are comparable.
* `rq41/PROTOCOL_PILOT.md` and the pilot manifests: a frozen exploratory protocol.
* `rq41/README.md`: records a successful October 28, single-seed 50M pilot.
  Its raw output directory is absent from this checkout; those results need to be
  obtained from Omar for independent inspection.

Local Git history includes merge `7ce0c57` for Omar's foundation. The checkout's
HEAD at inspection was `65d1695`, dated November 4. Some historical README text
still describes PR #4 as a draft; the local merge history records its integration.

The available history contains no committed `team4-seeds-100m` runs or confirmed
100M winning learning rate. Team 3's scripts take tuned rates as arguments.
Their E1b config uses 1B training tokens, float32, and 250 warmup steps; the RQ 4.1
playbook asks for shared 100M defaults, the tuned rate, and 2B tokens. Record any
agreed change to that design before scoring. Checkpoint availability is still unknown.

## Step 1 — copy this handoff to your own Pegasus checkout

On your Mac, package the `rq41/` folder. Replace `YOUR_PEGASUS_USERNAME` with the
username you actually use to log in. The local Git branch is
`codex/rq41-han-handoff`; no changes have been pushed.

```bash
cd /Users/hanc/Desktop/Project/gw1b-f2026
tar --exclude='__pycache__' --exclude='.pytest_cache' \
  -czf /tmp/rq41-han-handoff.tgz rq41
scp /tmp/rq41-han-handoff.tgz YOUR_PEGASUS_USERNAME@pegasus.arc.gwu.edu:~/
ssh YOUR_PEGASUS_USERNAME@pegasus.arc.gwu.edu
```

On Pegasus, use Bash. These commands create a private checkout at a fresh path.
If that path already exists, inspect it and choose a new suffix before cloning.

```bash
bash
RQ41_CHECKOUT="/scratch/gw1b-class/users/$USER/rq41-han-handoff"
mkdir -p "$(dirname "$RQ41_CHECKOUT")"
git clone /SEAS/groups/gw1b-class/gw1b-f2026 "$RQ41_CHECKOUT"
cd "$RQ41_CHECKOUT"
git switch -c codex/rq41-han-handoff
tar -xzf "$HOME/rq41-han-handoff.tgz"
if [ -f /SEAS/groups/gw1b-class/gw1b-f2026/gw1b.local.env ]; then
  cp -n /SEAS/groups/gw1b-class/gw1b-f2026/gw1b.local.env ./
fi
source "$PWD/activate.sh"
git status --short
git rev-parse HEAD
gw1b python -c 'import gw1b, rq41; print(gw1b.__file__); print(rq41.__file__)'
```

Both package paths must point into your private checkout. The shared checkout must
contain Omar's merged `gw1b/rq41_*` modules. Bring back an error if the shared checkout
is older. Record the remote commit because it may differ from the Mac's commit.

## Step 2 — find usable runs (do this first)

This reads small configuration/metadata files. It is suitable for the login node.
It searches immediate run directories only. Add exact run roots supplied by teammates
if their runs are elsewhere.

```bash
mkdir -p rq41_outputs
gw1b python -m rq41.handoff inventory \
  "$GW1B_SCRATCH/teams/team4/runs" \
  "$GW1B_SCRATCH/teams/team3/runs" \
  "$GW1B_SCRATCH/teams/team2/runs" \
  "$GW1B_SCRATCH/users/$USER/runs" \
  > rq41_outputs/inventory.json
cat rq41_outputs/inventory.json
squeue -u "$USER"
```

Send back `inventory.json` and any command errors. It contains paths, resolved
training configs, checkpoint step/token metadata and available summaries. An empty
directory or missing path means that location supplied no evidence. A listed
checkpoint still needs a successful restore before use.

Also send Omar/Team 3 this short question yourself:

> I'm taking on the three-seed RQ 4.1 run/evaluation handoff. Do the matched 100M
> seeds 0/1/2 already exist or have queued jobs? Please send run paths, retained
> checkpoint steps/token counts, Team 3's selected AdamW learning rate and the
> selection evidence. If training remains, can I own the playbook's three 2B-token
> runs within the roughly 12 A100-hour training allocation?

This closes gaps that Git cannot establish: active jobs, private run locations,
the measured learning-rate winner and team ownership.

## Step 3 — prepare missing seed runs after that inventory

Skip new training when suitable runs already exist. For new runs, get the confirmed
learning rate and settle the shared run location with Omar. The generator prints
commands; submission lines are commented out for review.

```bash
read -r -p "Team 3's confirmed 100M learning rate: " RQ41_LR
gw1b python -m rq41.handoff seed-plan \
  --run-root "$GW1B_SCRATCH/teams/team4/runs" --lr "$RQ41_LR" \
  > rq41_outputs/seed-commands.txt
cat rq41_outputs/seed-commands.txt
```

Each seed uses `configs/100m.yaml`, the confirmed rate, a 2,000,000,000-token target,
and paired initialization/data-order seeds 0, 1, 2. Checkpoints are saved and retained
every 1,000 steps. The shared 128 × 2,048 batch has 262,144 tokens/step; the trainer
floors the token target to 7,629 updates (1,999,896,576 tokens). Use actual saved
token counts in tables. Preselect the same checkpoint interval for all seeds,
such as steps 4,000→7,000, once availability is established and before seeing scores.

Run the printed dry-run commands first. Check the tokenizer, train/validation shard
paths, learning rate, seeds, token count and checkpoint retention. Estimate cost for
**one GPU** explicitly; the trainer's dry-run currently prints eight-GPU estimates:

```bash
gw1b budget --config configs/100m.yaml --tokens 2000000000 --gpu a100 --n-gpus 1
```

Then run each reviewed submission command once. Each requests one A100 and an
eight-hour wall-time cap; three full caps would allow 24 allocated A100-hours.
The playbook's roughly 12-hour total is an estimate. Check measured progress/cost
after the first run before launching the remaining two if the estimate is uncertain.
The generator rejects existing run directories; a restart needs deliberate review
of checkpoints and the trainer's resume behavior. Re-running a printed command can
still duplicate a queued job, so check `squeue` first.

## Step 4 — evaluate an explicit pair with a 50-question smoke run

Use an available run and two saved steps. The wrapper defaults to one V100 for
30 minutes. Use the same evaluation hardware/precision across the comparisons;
for a saved bfloat16/A100 protocol, request an A100 with `--gres=gpu:a100:1`.
Review the saved dtype and the first output's recorded effective precision.

```bash
read -r -p "Absolute run directory: " RQ41_RUN
read -r -p "Earlier checkpoint step: " RQ41_EARLY
read -r -p "Later checkpoint step: " RQ41_LATE
RQ41_OUT="$GW1B_SCRATCH/users/$USER/rq41_outputs/pair-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$GW1B_SCRATCH/users/$USER/jobs"
sbatch --output="$GW1B_SCRATCH/users/$USER/jobs/rq41-pair-%j.out" \
  rq41/pair.sbatch "$PWD" "$RQ41_RUN" "$RQ41_EARLY" "$RQ41_LATE" "$RQ41_OUT" 50
echo "$RQ41_OUT"
```

Record the job ID and output path. This runs HellaSwag, ARC-Easy and PIQA with the
existing pinned dataset revisions, zero-shot continuation scoring and batch size 2.
It restores both checkpoints, repeats the later checkpoint on up to 50 questions
per task, verifies repeatability, evaluates the pair, and calls Omar's analyzer.
All model inference and bootstrap computations happen in Slurm.

```bash
read -r -p "Submitted job ID: " RQ41_JOB
sacct -j "$RQ41_JOB" --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES,MaxRSS
cat "$RQ41_OUT/complete.json"
cat "$RQ41_OUT/comparison.json"
```

Success requires Slurm `COMPLETED`, exit `0:0`, and `complete.json`. A failed stage
leaves its log and partial output for inspection; use a fresh output directory on
retry. A timeout can occur even when the code is working. Use smoke timing to set
a justified larger allocation and question count before the research run.

For full splits of the three supported tasks, a limit of `1000000` includes every
eligible example (the adapter caps it at split size). Freeze that choice, the time
budget, checkpoint pairs and protocol before scoring all three seeds. Full-split
work will need a revised `sbatch --time=...` based on your measured timing.

## What the output means

* `plan.json`: requested comparison and dataset revision pins, saved before inference.
* `restore-*.json`: successful parameter restoration and actual checkpoint tokens.
* `repeatability.json`: repeated predictions/metrics match and candidate score
  differences satisfy the existing tolerance of 0.00001.
* `early/records.jsonl`, `late/records.jsonl`: question records, predictions,
  candidate log-likelihoods and protocol metadata; preserve both complete bundles.
* `comparison.json`: each score, its interval, and the paired later-minus-earlier
  difference. Values are fractions: `0.012` means **1.2 percentage points**.
* `complete.json`: all driver stages succeeded. Obtain total allocation time from
  Slurm; multiply allocated GPU count by elapsed seconds/3,600 for GPU-hours.

The bootstrap repeatedly samples question pairs with replacement. Using the same
question at both checkpoints accounts for question difficulty. The result describes
question-sampling uncertainty conditional on that seed. Across the three runs,
report seed scores and their sample SD/range separately. Retain per-seed effects;
pooling seed-by-question rows would incorrectly treat dependent measurements as
independent observations.

`acc_norm` divides each candidate's summed log-likelihood by the answer text's
Python character length. Raw `acc` uses summed log-likelihood. These let you examine
normalization sensitivity; lettered-versus-cloze comparisons require additional
task definitions. The existing analysis uses 10,000 bootstrap replicates, while the
attached proposal/playbook says 1,000. Document this protocol choice with Omar.

Back up the output directory to your laptop after each completed run. Keep raw
benchmark questions, model checkpoints and generated outputs out of Git.

## Remaining RQ 4.1 work after this first handoff

| Work | Current boundary / next action |
| --- | --- |
| Three-seed noise table | Collect six matched bundles, verify training configs differ only in intended seed/run fields, summarize each seed and the SD/range. Define the seed-spread rule before testing H1. |
| Full benchmark suite | Extend validated logging for ARC-Challenge, Winogrande, LAMBADA and MMLU; add task-specific tests. The current `--rq41` path accepts three tasks. |
| H1 formal verdicts | Implement planned paired tests, define the comparison family and Holm correction. Existing intervals are individual and unadjusted. |
| H2 | Obtain Robel's versioned lettered templates, validate prompt/answer alignment, then implement ranking comparisons with paired resampling. |
| H3 | Define MMLU macro/micro weighting and subject-aware resampling, then implement TOST with the 23%–27% equivalence region. |
| Bits per byte | Freeze the held-out examples and boundaries, save document-level losses and byte counts, and resample documents while recomputing the ratio. |
| Signal and progress | Plot per-task scores and gold-answer log-likelihood against training tokens; compare the proxy ladder separately from within-seed checkpoint progress. Read and implement the proposal's cited signal-to-noise measure. |
| Contamination/GW questions | Agree stable question IDs with Yusra and Robel, then join flags and evaluate the versioned GW tasks. |
| Experiment/cost ledger | Record run/seed, step, actual tokens, task/split, format, N, code/protocol version, job ID, GPU type/hours, training FLOPs and notional cost. Keep measured costs separate from estimates. |

The full study's statistical verdicts remain outstanding. This handoff gives you a
concrete first contribution: establish checkpoint availability, prepare any missing
training, and produce reproducible per-seed checkpoint comparisons for the supported
tasks. Review the inventory before committing GPU time.

## Local validation for reviewers

```bash
python -m pytest rq41/tests/test_handoff.py tests/test_rq41.py -q
bash -n rq41/pair.sbatch
```

These checks use synthetic inputs and mocked inference. Real checkpoint restoration,
dataset access and GPU numerical behavior are verified by the Pegasus smoke run.
The source documents used for scope were the attached research directions
(RQ 4.1, pp. 8–9), Team 4 proposal (RQ 4.1 sections, especially pp. 6–9 and 11–14),
and Omar/Han playbook (pp. 1–7). Document commands were reviewed against the current
repository; they were treated as project reference material.
