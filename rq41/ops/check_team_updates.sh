#!/usr/bin/env bash
# read-only look at what other teams changed on pegasus since a date (default 2026-11-19):
# team 3 runs (production checkpoints?), every team folder, the shared class repository, and any
# files that look like contamination flags, gw held-out tasks or rq4.2 handoffs.
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/check_team_updates.sh [SINCE]
# output is also saved under /scratch/gw1b-class/users/$USER/rq41_logs/.
set -uo pipefail
since="${1:-2026-11-19}"
U=/scratch/gw1b-class/users/$USER
T=/scratch/gw1b-class/teams
REPO=/SEAS/groups/gw1b-class/gw1b-f2026
mkdir -p "$U/rq41_logs"
LOG="$U/rq41_logs/team_updates-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
section() { printf '\n######## %s\n' "$*"; }

section "1. team 3 runs created or changed since $since (production would appear here)"
find "$T/team3/runs" -mindepth 1 -maxdepth 1 -newermt "$since" -printf '%TY-%Tm-%Td %TH:%TM  %f\n' 2>&1 | sort
for run in "$T"/team3/runs/*/; do
  run="${run%/}"
  params="$(grep -o '"n_params": *[0-9]*' "$run/summary.json" 2>/dev/null | grep -o '[0-9]*$')"
  if [[ -n "$params" && "$params" -gt 400000000 ]] || [[ "$(basename "$run")" == *1p15b* || "$(basename "$run")" == *e9* || "$(basename "$run")" == *e10* || "$(basename "$run")" == *prod* ]]; then
    printf '  large run %-48s params=%s steps kept: %s\n' "$(basename "$run")" "${params:-?}" \
      "$(ls "$run/checkpoints" 2>/dev/null | tr '\n' ' ')"
  fi
done

section "2. every team folder: entries changed since $since (two levels deep)"
for team in "$T"/*/; do
  echo "-- $(basename "$team")"
  find "$team" -mindepth 1 -maxdepth 2 -newermt "$since" -not -path '*/runs/*/*' -printf '   %TY-%Tm-%Td %TH:%TM  %P\n' 2>/dev/null | sort | tail -n 25
done

section "3. files that look like contamination flags, gw held-out tasks or rq4.2 handoffs (changed since $since)"
find "$T" "$REPO" -maxdepth 5 -type f -newermt "$since" \( -iname '*contam*' -o -iname '*overlap*' -o -iname '*heldout*' \
  -o -iname '*held_out*' -o -iname '*gw_*' -o -iname '*rq4.2*' -o -iname '*rq42*' -o -iname '*lettered*' \) \
  -not -path '*/.git/*' 2>/dev/null | head -n 40

section "4. shared class repository: commits since $since"
git -c safe.directory='*' -C "$REPO" log --since="$since" --date=format:'%Y-%m-%d %H:%M' --format='%ad  %an  %s' 2>&1 | head -n 40
echo "-- branch and last commit"
git -c safe.directory='*' -C "$REPO" log -1 --date=format:'%Y-%m-%d %H:%M' --format='%ad  %an  %s  (%h)' 2>&1

printf '\nsaved this output to %s\n' "$LOG"
