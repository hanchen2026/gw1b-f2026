#!/usr/bin/env bash
# read-only search for where a team member's recent rq41 jobs wrote their results.
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/inspect_member_outputs.sh [USER] [SINCE]
# defaults: g37693783 (omar) and 2026-11-08. shows each job's working folder and submit command
# (when slurm exposes them), the job logs, and which folders hold files written since SINCE.
# nothing is copied, moved or changed. output is also saved under /scratch/gw1b-class/users/$USER/rq41_logs/.
set -uo pipefail
member="${1:-g37693783}"; since="${2:-2026-11-08}"
home=/scratch/gw1b-class/users/$member
U=/scratch/gw1b-class/users/$USER
mkdir -p "$U/rq41_logs"
LOG="$U/rq41_logs/member_outputs-$member-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "######## rq41-related jobs of $member since $since: working folder"
sacct -u "$member" -X -S "$since" -o JobID%14,JobName%26,State%10,Elapsed,Start,WorkDir%90 2>&1 \
  | grep -E 'JobID|t4-|team4|rq41|eval|seed'
echo; echo "######## submit commands (empty or an error if this slurm version hides them)"
sacct -u "$member" -X -S "$since" -n -P -o JobID,JobName,SubmitLine 2>&1 \
  | grep -E 't4-|team4|rq41|eval|seed' | cut -c1-400

echo; echo "######## job logs written since $since (newest first) and their last lines"
mapfile -t logs < <(find "$home" -maxdepth 3 -type f \( -name '*.out' -o -name '*.err' -o -name '*.log' \) \
  -newermt "$since" -not -path '*/jax_cache/*' -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -n 12 | cut -d' ' -f2-)
for f in "${logs[@]}"; do echo "-- $f"; tail -n 6 "$f" 2>&1 | cut -c1-240 | sed 's/^/   /'; done
(( ${#logs[@]} )) || echo "none found or not readable"

echo; echo "######## folders holding result files written since $since (json, jsonl, csv, md)"
find "$home" -maxdepth 6 -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.csv' -o -name '*.md' \) \
  -newermt "$since" -not -path '*/jax_cache/*' -not -path '*/hf*' -not -path '*-cache/*' -printf '%h\n' 2>/dev/null \
  | sort | uniq -c | sort -k2 | head -n 60

echo; echo "######## distinct result file names in those folders"
find "$home" -maxdepth 6 -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.csv' \) \
  -newermt "$since" -not -path '*/jax_cache/*' -not -path '*-cache/*' -printf '%f\n' 2>/dev/null \
  | sed -E 's/[0-9]{3,}/N/g' | sort | uniq -c | sort -rn | head -n 30

echo; echo "######## size of each top-level folder"
du -sh "$home"/*/ 2>&1 | sort -h | tail -n 20
printf '\nsaved this output to %s\n' "$LOG"
