#!/usr/bin/env bash
# read-only record of what each rq41 team member has run on pegasus: slurm jobs since oct 1,
# result folders, saved comparisons, trained runs, and the shared team 4 folder.
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/inspect_team4_activity.sh
# members: hanc26 (han chen) and g37693783 (omar, from his pilot readme). another user's history
# may be hidden by slurm or folder permissions; the output then says so instead of failing.
# output is also saved under /scratch/gw1b-class/users/$USER/rq41_logs/.
set -uo pipefail
U=/scratch/gw1b-class/users/$USER
mkdir -p "$U/rq41_logs"
LOG="$U/rq41_logs/team4_activity-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

for member in hanc26 g37693783; do
  home=/scratch/gw1b-class/users/$member
  printf '\n################ %s\n' "$member"

  echo "-- slurm jobs since oct 1, grouped by job name (count, then each state seen)"
  sacct -u "$member" -X -S 2026-10-01 -n -P -o JobName,State 2>&1 \
    | awk -F'|' 'NF==2 {n[$1]++; s[$1]=s[$1] " " $2} NF!=2 {print "   " $0}
                 END {for (k in n) printf "   %4d  %-30s %s\n", n[k], k, s[k]}' | sort -k2
  echo "-- the 15 most recent jobs"
  sacct -u "$member" -X -S 2026-10-01 -o JobID%12,JobName%28,State%12,ExitCode,Elapsed,Start 2>&1 | tail -n 15

  echo "-- top-level folders in $home"
  ls -l --time-style=+%Y-%m-%d "$home" 2>&1 | awk 'NR>1 {print "   " $6 "  " $7}'

  echo "-- result batches in rq41_outputs"
  ls -l --time-style=+%Y-%m-%d "$home/rq41_outputs" 2>&1 | awk 'NR>1 {print "   " $6 "  " $7}'

  echo "-- every saved comparison (results that reached the analysis stage)"
  mapfile -t found < <(find "$home" -maxdepth 5 -name comparison.json -not -path '*/rq41-snapshots/*' 2>/dev/null)
  if (( ${#found[@]} )); then python3 rq41/ops/list_results.py "${found[@]}"; else echo "   none found or not readable"; fi
  echo "-- per-question record files: $(find "$home" -maxdepth 6 -name records.jsonl -not -path '*/rq41-snapshots/*' 2>/dev/null | wc -l)"

  echo "-- trained runs in $home/runs (parameters, finished)"
  for run in "$home"/runs/*/; do
    [[ -d "$run" ]] || { echo "   none or not readable"; break; }
    params="$(grep -o '"n_params": *[0-9]*' "$run/summary.json" 2>/dev/null | grep -o '[0-9]*$')"
    flag="$(grep -o '"finished": *[a-z]*' "$run/summary.json" 2>/dev/null | grep -o '[a-z]*$')"
    printf '   %12s finished=%-5s %s\n' "${params:-no-summary}" "${flag:--}" "$(basename "$run")"
  done
done

printf '\n################ shared team 4 folder\n'
find /scratch/gw1b-class/teams/team4 -maxdepth 3 2>&1 | head -n 40
printf '\nsaved this output to %s\n' "$LOG"
