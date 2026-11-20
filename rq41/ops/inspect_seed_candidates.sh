#!/usr/bin/env bash
# read-only inventory of runs that could serve as three matched 100m seeds at about 2b tokens,
# plus team 2's proxy ladder. run on a pegasus login node from the checkout root:
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/inspect_seed_candidates.sh
# output is also saved under /scratch/gw1b-class/users/$USER/rq41_logs/.
set -uo pipefail
U=/scratch/gw1b-class/users/$USER
T3=/scratch/gw1b-class/teams/team3/runs
T2=/scratch/gw1b-class/teams/team2/runs
mkdir -p "$U/rq41_logs"
LOG="$U/rq41_logs/seed_candidates-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
py() { python3 rq41/ops/inspect_runs.py "$@"; echo; }

echo "######## team 2: 100m at 20 tokens per parameter (about 2b tokens), three seeds?"
py "$T2/team2-rq2.2-100m-t20" "$T2/team2-rq2.2-100m-t20-seed42" "$T2/team2-rq2.2-100m-t20-seed1024"
echo "######## team 3 e6: 100m adamw 3b-token trunks, seeds 0-2 (is a 2b-token checkpoint retained?)"
py "$T3"/team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok3B-s{0,1,2}
echo "######## team 3 e6: 100m muon 3b-token trunks, seeds 0-2"
py "$T3"/team3-e6-100m-muon-lr4.8e-3-wd0.1-tok3B-s{0,1,2}
echo "######## team 3 e6: 100m 2b-token branch (seed 0) and the e1b seed-0 run used so far"
py "$T3/team3-e6-100m-adamw-lr4.8e-3-wd0.1-tok2B-s0" "$T3/team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s0"
echo "######## team 2 proxy ladder at 20 tokens per parameter"
py "$T2"/team2-rq2.2-{50m,100m,200m,350m}-t20
echo "######## team 2 proxy ladder at 10 tokens per parameter"
py "$T2"/team2-rq2.2-{50m,100m,200m,350m}-t10
printf 'saved this output to %s\n' "$LOG"
