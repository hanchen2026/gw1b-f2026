#!/usr/bin/env bash
# run this file with bash on a Pegasus login node from your private checkout.
# inputs: Team 3's two E8 run folders, containing config.yaml, summary.json and checkpoints/.
# login-node work: read small metadata files, print commands and request Slurm allocations.
# compute-node work: the class adapter loads each model and scores the five benchmarks.
# outputs: a batch folder containing plan.json, commands, submission logs and aggregate scores.
# preview: bash rq41/evaluate_team3_350m.sh
# submit:  bash rq41/evaluate_team3_350m.sh --submit
# the five-task route saves aggregate scores; question-level confidence intervals need the
# separate three-task pair driver or a future extension of its validated logging support.

# stop on command errors, unset variables, and failed commands piped through tee.
set -euo pipefail

if [[ $# -eq 1 && "$1" == --help ]]; then
  cat <<'HELP'
usage: bash rq41/evaluate_team3_350m.sh [--submit]

Run on Pegasus. With no option, inspect both completed runs and print commands.
With --submit, queue one final-checkpoint evaluation for AdamW and one for Muon.
Each job: 1 V100, 32 GB host RAM, 2-hour maximum, 1000 examples per task.
Tasks: HellaSwag, ARC-Easy, ARC-Challenge, PIQA, Winogrande; zero-shot.
Output root: /scratch/gw1b-class/users/<user>/rq41_outputs/350m-team3-<unique suffix>
Output contents: plan, exact commands, submission receipts, aggregate score JSONs.
Read rq41/README.md for file responsibilities, output interpretation and recovery.
HELP
  exit 0
fi

# submission requires an explicit flag; preview runs the same preflight checks.
submit=0
if [[ $# -eq 1 && "$1" == --submit ]]; then
  submit=1
elif [[ $# -ne 0 ]]; then
  echo 'usage: evaluate_team3_350m.sh [--submit]' >&2
  exit 2
fi

# resolve the project from this script's location so an unrelated current directory
# cannot select another copy of the model adapter. activation sets GW1B_HOME and runtime paths.
checkout="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$checkout"
source "$checkout/activate.sh"
launcher="$checkout/bin/gw1b"
run_root="$GW1B_SCRATCH/teams/team3/runs"
tasks=hellaswag,arc_easy,arc_challenge,piqa,winogrande
# keep the plan temporarily during preview; submission copies it into the permanent batch folder.
plan_file="$(mktemp)"
trap 'rm -f "$plan_file"' EXIT

echo "Checking final checkpoints under: $run_root"
echo 'Both training runs must be complete before this five-task comparison is submitted.'

# use the class Python runtime for small metadata checks; model loading happens in Slurm.
# validate both final checkpoints before submitting either job.
steps="$("$launcher" python - "$run_root" "$plan_file" "$checkout" <<'PY'
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from gw1b.config import load_config

# the shell supplies the run root, temporary plan file and checkout as command-line arguments.
# stdout returns exactly two steps to the shell; exceptions go to stderr and stop the script.
root, output, checkout = map(Path, sys.argv[1:])
plans, configs = [], []
for optimizer in ('adamw', 'muon'):
    run = root / ('team3-e8-' + optimizer + '-lr4.8e-3-wd0.1-tok3.5B-s0')
    summary = json.loads((run / 'summary.json').read_text())
    if summary.get('finished') is not True:
        raise ValueError(optimizer + ': training must be finished')
    # freeze the final step explicitly so each job evaluates the state described by this plan.
    step = summary['step']
    meta = json.loads((run / 'checkpoints' / str(step) / 'meta/metadata').read_text())
    config = load_config(str(run / 'config.yaml'))
    if not 300_000_000 < config.model.n_params < 400_000_000:
        raise ValueError(optimizer + ': expected 350M model')
    if summary['n_params'] != config.model.n_params or config.optim.name != optimizer:
        raise ValueError(optimizer + ': model or optimizer disagrees with saved configuration')
    if meta.get('step') != step or meta.get('tokens_seen') != summary['tokens']:
        raise ValueError(optimizer + ': final checkpoint metadata disagrees with summary')
    # a changed config can reconstruct a model differently; require agreement with the saved state.
    resolved = config.to_dict()
    if meta.get('config') != resolved:
        raise ValueError(optimizer + ': saved checkpoint and run configurations differ; review before evaluation')
    configs.append(resolved)
    plans.append({'optimizer': optimizer, 'run': str(run), 'step': step,
                  'training_tokens': summary['tokens'], 'n_params': summary['n_params'],
                  'config': resolved,
                  'config_sha256': hashlib.sha256((run / 'config.yaml').read_bytes()).hexdigest()})

# require matched training settings for an optimizer comparison, allowing run labels to differ.
normalized = copy.deepcopy(configs)
for config in normalized:
    config['optim'].pop('name')
    for field in ('name', 'out_dir'):
        config['run'].pop(field, None)
if normalized[0] != normalized[1]:
    raise ValueError('Training configurations differ beyond optimizer and run labels; review the comparison')
if len({(p['step'], p['training_tokens']) for p in plans}) != 1:
    raise ValueError('Final steps and training token counts must match')
# preserve settings and source identity so the eventual scores can be traced to this invocation.
report = {'runs': plans, 'tasks': ['hellaswag', 'arc_easy', 'arc_challenge', 'piqa', 'winogrande'],
          'limit': 1000, 'num_fewshot': 0, 'batch_size': 2,
          'resources_per_job': {'gpus': 1, 'gpu_type': 'v100', 'memory': '32G', 'maximum_hours': 2},
          'output_scope': 'aggregate benchmark scores; per-question RQ4.1 analysis remains separate',
          'git_commit': subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip(),
          'script_sha256': hashlib.sha256((checkout / 'rq41/evaluate_team3_350m.sh').read_bytes()).hexdigest()}
output.write_text(json.dumps(report, indent=2) + '\n')
print(' '.join(str(p['step']) for p in plans))
PY
)"
[[ "$steps" =~ ^[0-9]+\ [0-9]+$ ]] || { echo 'Unexpected checkpoint-check output' >&2; exit 1; }
read -r adamw_step muon_step <<< "$steps"
echo "Verified final steps: AdamW=$adamw_step; Muon=$muon_step"
echo 'Evaluation per optimizer: five tasks, up to 1000 questions/task, zero-shot, batch size 2.'
echo 'Allocation per optimizer: one V100, 32 GB host RAM, two-hour maximum.'

if [[ "$submit" -eq 1 ]]; then
  # check both job names before submitting, including a partial attempt from an earlier invocation.
  active="$(squeue --noheader --user "$USER" --name rq41-350m-five-adamw,rq41-350m-five-muon --format=%i)"
  [[ -z "$active" ]] || { echo "Matching jobs already active: $active" >&2; exit 1; }
  mkdir -p "$GW1B_USER_DIR/rq41_outputs"
  output="$(mktemp -d "$GW1B_USER_DIR/rq41_outputs/350m-team3-XXXXXXXX")"
  cp "$plan_file" "$output/plan.json"
else
  # preview paths are illustrative; actual submissions use mktemp to reserve a unique batch.
  output="$GW1B_USER_DIR/rq41_outputs/350m-team3-PREVIEW"
fi

for optimizer in adamw muon; do
  step="$adamw_step"
  [[ "$optimizer" != muon ]] || step="$muon_step"
  # the shell array preserves argument boundaries, including paths with spaces.
  # gw1b run forwards resource flags to Slurm; arguments after -m go to the Python adapter.
  # --step fixes model weights; --limit caps each task; --out selects our personal results folder.
  command=("$launcher" run --gpus 1 --gpu-type v100 --time 02:00:00 --mem 32G
    --name "rq41-350m-five-$optimizer" -m gw1b.lm_eval_adapter
    --run "$run_root/team3-e8-$optimizer-lr4.8e-3-wd0.1-tok3.5B-s0"
    --step "$step" --tasks "$tasks" --num-fewshot 0 --limit 1000 --batch-size 2
    --out "$output/$optimizer")
  printf '%q ' "${command[@]}"
  printf '\n'
  if [[ "$submit" -eq 1 ]]; then
    printf '%q ' "${command[@]}" > "$output/$optimizer-command.txt"
    printf '\n' >> "$output/$optimizer-command.txt"
    # this call queues a job and returns its ID. it does not wait for model evaluation to finish.
    # tee prints and saves the submission receipt; pipefail stops the script if submission fails.
    "${command[@]}" 2>&1 | tee "$output/$optimizer-submission.log"
  fi
done

if [[ "$submit" -eq 1 ]]; then
  echo "Results directory: $output"
else
  echo 'Preview complete. Add --submit to queue both jobs.'
fi
