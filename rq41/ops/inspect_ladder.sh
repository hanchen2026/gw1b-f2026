#!/usr/bin/env bash
# read-only check of team 3's models: every run by size, the 50m-350m ladder, and any run above 350m
# (the 1.15b e7 speed tests and, once it exists, the production run).
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/inspect_ladder.sh
# output is also saved under /scratch/gw1b-class/users/$USER/rq41_logs/.
set -uo pipefail
U=/scratch/gw1b-class/users/$USER
T3=/scratch/gw1b-class/teams/team3/runs
mkdir -p "$U/rq41_logs"
LOG="$U/rq41_logs/team3_models-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "######## every team 3 run: parameters, finished, final step, last modified"
for run in "$T3"/*/; do
  run="${run%/}"
  params="$(grep -o '"n_params": *[0-9]*' "$run/summary.json" 2>/dev/null | grep -o '[0-9]*$')"
  done_flag="$(grep -o '"finished": *[a-z]*' "$run/summary.json" 2>/dev/null | grep -o '[a-z]*$')"
  step="$(grep -o '"step": *[0-9]*' "$run/summary.json" 2>/dev/null | head -n 1 | grep -o '[0-9]*$')"
  changed="$(ls -ld --time-style=+%Y-%m-%d_%H:%M "$run" | awk '{print $6}')"
  printf '%12s  finished=%-5s step=%-6s %s  %s\n' "${params:-no-summary}" "${done_flag:--}" "${step:--}" "$changed" "$(basename "$run")"
done | sort -n

echo; echo "######## runs above 350m (1.15b e7 speed tests; production would appear here too)"
big=()
for run in "$T3"/*/; do
  run="${run%/}"
  case "$(basename "$run")" in *1p15b*|*1.15b*|*e9*|*e10*|*prod*|*gw1b*) big+=("$run") ;; esac
done
if (( ${#big[@]} )); then python3 rq41/ops/inspect_runs.py "${big[@]}"; else echo "none found"; fi

echo; echo "######## team 3 ladder, adamw (10 tokens per parameter)"
python3 rq41/ops/inspect_runs.py "$T3/team3-e1-adamw-lr4.8e-3-wd0.1-tok0.5B-s0" "$T3/team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s0" \
  "$T3/team3-e5-adamw-lr4.8e-3-wd0.1-tok2B-s0" "$T3/team3-e8-adamw-lr4.8e-3-wd0.1-tok3.5B-s0"
echo; echo "######## team 3 ladder, muon (10 tokens per parameter)"
python3 rq41/ops/inspect_runs.py "$T3/team3-e1-muon-lr4.8e-3-wd0.3-tok0.5B-s0" "$T3/team3-e1b-muon-lr4.8e-3-wd0.1-tok1B-s0" \
  "$T3/team3-e5-muon-lr4.8e-3-wd0.1-tok2B-s0" "$T3/team3-e8-muon-lr4.8e-3-wd0.1-tok3.5B-s0"
printf '\nsaved this output to %s\n' "$LOG"
