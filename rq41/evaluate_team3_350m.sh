#!/usr/bin/env bash
# evaluate Team 3's final 350M AdamW and Muon checkpoints on five benchmarks.
# preview: bash rq41/evaluate_team3_350m.sh
# submit:  bash rq41/evaluate_team3_350m.sh --submit
set -euo pipefail

submit=0
if [[ $# -eq 1 && "$1" == --submit ]]; then
  submit=1
elif [[ $# -ne 0 ]]; then
  echo 'usage: evaluate_team3_350m.sh [--submit]' >&2
  exit 2
fi

checkout="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$checkout"
source "$checkout/activate.sh"
launcher="$checkout/bin/gw1b"
run_root="$GW1B_SCRATCH/teams/team3/runs"
tasks=hellaswag,arc_easy,arc_challenge,piqa,winogrande
plan_file="$(mktemp)"
trap 'rm -f "$plan_file"' EXIT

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

root, output, checkout = map(Path, sys.argv[1:])
plans, configs = [], []
for optimizer in ('adamw', 'muon'):
    run = root / ('team3-e8-' + optimizer + '-lr4.8e-3-wd0.1-tok3.5B-s0')
    summary = json.loads((run / 'summary.json').read_text())
    if summary.get('finished') is not True:
        raise ValueError(optimizer + ': training must be finished')
    step = summary['step']
    meta = json.loads((run / 'checkpoints' / str(step) / 'meta/metadata').read_text())
    config = load_config(str(run / 'config.yaml'))
    if not 300_000_000 < config.model.n_params < 400_000_000:
        raise ValueError(optimizer + ': expected 350M model')
    if summary['n_params'] != config.model.n_params or config.optim.name != optimizer:
        raise ValueError(optimizer + ': model or optimizer disagrees with saved configuration')
    if meta.get('step') != step or meta.get('tokens_seen') != summary['tokens']:
        raise ValueError(optimizer + ': final checkpoint metadata disagrees with summary')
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

if [[ "$submit" -eq 1 ]]; then
  # check both job names before submitting, including a partial attempt from an earlier invocation.
  active="$(squeue --noheader --user "$USER" --name rq41-350m-five-adamw,rq41-350m-five-muon --format=%i)"
  [[ -z "$active" ]] || { echo "Matching jobs already active: $active" >&2; exit 1; }
  mkdir -p "$GW1B_USER_DIR/rq41_outputs"
  output="$(mktemp -d "$GW1B_USER_DIR/rq41_outputs/350m-team3-XXXXXXXX")"
  cp "$plan_file" "$output/plan.json"
else
  output="$GW1B_USER_DIR/rq41_outputs/350m-team3-PREVIEW"
fi

for optimizer in adamw muon; do
  step="$adamw_step"
  [[ "$optimizer" != muon ]] || step="$muon_step"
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
    # pipefail preserves submission failures; the transcript retains each returned job ID.
    "${command[@]}" 2>&1 | tee "$output/$optimizer-submission.log"
  fi
done

if [[ "$submit" -eq 1 ]]; then
  echo "Results directory: $output"
else
  echo 'Preview complete. Add --submit to queue both jobs.'
fi
