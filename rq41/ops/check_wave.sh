#!/usr/bin/env bash
# read-only progress and integrity check for one submit_wave1.sh batch.
#   bash rq41/ops/check_wave.sh /scratch/gw1b-class/users/hanc26/rq41_outputs/<tag>
# prints scheduler state per job, the last log lines of unfinished or failed jobs,
# and the full-split verification (counts, markers, restores, comparison table).
# output is also saved under /scratch/gw1b-class/users/$USER/rq41_logs/.
set -uo pipefail
B="${1:?usage: bash rq41/ops/check_wave.sh BATCH_FOLDER}"
B="${B%/}"
U=/scratch/gw1b-class/users/$USER
mkdir -p "$U/rq41_logs"
LOG="$U/rq41_logs/check_wave-$(basename "$B")-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

for receipt in "$B"/*-job_id.txt; do
  label="$(basename "$receipt" -job_id.txt)"; job="$(cat "$receipt")"
  state="$(sacct -j "$job" -X -n -o State%14,ExitCode,Elapsed | head -n 1)"
  printf '%-12s job %-10s %s\n' "$label" "$job" "$state"
  if [[ "$state" != *COMPLETED* ]]; then
    tail -n 8 "$U/jobs/rq41-full-$label-$job.out" 2>/dev/null | sed 's/^/    /'
  fi
done
echo
python3 rq41/ops/inspect_results.py verify-full "$B"
printf '\nsaved this output to %s\n' "$LOG"
