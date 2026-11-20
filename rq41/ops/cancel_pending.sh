#!/usr/bin/env bash
# cancel this user's jobs that are still waiting in the queue and whose names start with a prefix.
# running and finished jobs are never touched. default prefix: rq41-suite- (the suite jobs).
#   bash rq41/ops/cancel_pending.sh                    # list what would be cancelled; changes nothing
#   bash rq41/ops/cancel_pending.sh rq41-suite- --yes  # cancel them
# the list of cancelled jobs is saved under /scratch/gw1b-class/users/$USER/rq41_logs/.
set -euo pipefail
prefix="${1:-rq41-suite-}"; confirm="${2:-}"
U=/scratch/gw1b-class/users/$USER
mapfile -t rows < <(squeue -h -u "$USER" -t PENDING -o '%i %j' | awk -v p="$prefix" 'index($2, p) == 1')
if (( ${#rows[@]} == 0 )); then echo "no pending jobs named $prefix*"; exit 0; fi
printf '%s\n' "${rows[@]}"
echo "${#rows[@]} pending jobs named $prefix*"
if [[ "$confirm" != --yes ]]; then echo "nothing cancelled; add --yes to cancel these"; exit 0; fi
mkdir -p "$U/rq41_logs"
log="$U/rq41_logs/cancelled-$(date +%Y%m%d-%H%M%S).txt"
printf '%s\n' "${rows[@]}" > "$log"
scancel $(printf '%s\n' "${rows[@]}" | cut -d' ' -f1)
echo "cancelled; list saved to $log"
