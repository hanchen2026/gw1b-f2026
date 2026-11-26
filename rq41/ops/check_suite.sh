#!/usr/bin/env bash
# read-only progress and results for one submit_suite.sh batch.
#   bash rq41/ops/check_suite.sh /scratch/gw1b-class/users/hanc26/rq41_outputs/<batch>
# per job: scheduler state, each stage's exit code and time, and the last log lines of failures;
# then scores with 95% intervals for every finished job (re-verifying bundle hashes on the way).
set -uo pipefail
B="${1:?usage: bash rq41/ops/check_suite.sh BATCH_FOLDER}"
B="${B%/}"
U=/scratch/gw1b-class/users/$USER
mkdir -p "$U/rq41_logs"
LOG="$U/rq41_logs/check_suite-$(basename "$B")-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
done_dirs=(); lettered_dirs=()
for receipt in "$B"/*-job_id.txt; do
  label="$(basename "$receipt" -job_id.txt)"; job="$(cat "$receipt")"
  state="$(sacct -j "$job" -X -n -o State%14,ExitCode,Elapsed | head -n 1)"
  stages="$([[ -f "$B/$label/complete.json" ]] && tr -d ' \n' < "$B/$label/complete.json" | grep -o '"[a-z0-9]*":{"exit_code":-*[0-9]*' | tr -d '"{' | tr '\n' ' ')"
  printf '%-18s job %-10s %s  %s\n' "$label" "$job" "$state" "${stages:-}"
  if [[ "$state" != *COMPLETED* ]]; then
    tail -n 6 "$U/jobs/rq41-suite-$label-$job.out" 2>/dev/null | sed 's/^/    /'
  fi
  [[ -f "$B/$label/suite/manifest.json" ]] && done_dirs+=("$B/$label")
  [[ -f "$B/$label/lettered/manifest.json" ]] && lettered_dirs+=("$B/$label/lettered")
done
if (( ${#done_dirs[@]} )); then
  echo; bin/gw1b-exec python -m rq41.suite_analysis summary "${done_dirs[@]}"
fi
if (( ${#lettered_dirs[@]} )); then
  echo; echo "lettered (h2) bundles:"; bin/gw1b-exec python -m rq41.suite_analysis summary "${lettered_dirs[@]}"
  for d in "${lettered_dirs[@]}"; do echo "  $d"; tr -d '\n' < "$d/summary.json" | grep -o '"rq41_hc_[a-z_]*": {[^}]*}' | sed 's/^/    /'; done
fi
printf '\nsaved this output to %s\n' "$LOG"
