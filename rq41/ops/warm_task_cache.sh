#!/usr/bin/env bash
# pin and cache dataset commits for arc_challenge, winogrande, lambada_openai, mmlu, mmlu_continuation.
# run on a pegasus login node from the checkout root (network and the class runtime; no gpu, no model):
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/warm_task_cache.sh
# writes a candidate revisions file under rq41_logs; nothing in the checkout changes.
# expect several minutes, mostly mmlu's 57 subject downloads.
set -uo pipefail
U=/scratch/gw1b-class/users/$USER
[[ -x bin/gw1b-exec && -d rq41 ]] || { echo "run from the checkout root: cd $U/rq41-hc" >&2; exit 2; }
mkdir -p "$U/rq41_logs"
stamp="$(date +%Y%m%d-%H%M%S)"
LOG="$U/rq41_logs/warm_task_cache-$stamp.log"
exec > >(tee -a "$LOG") 2>&1
bin/gw1b-exec python -u rq41/ops/resolve_task_revisions.py --out "$U/rq41_logs/suite_v1_revisions-candidate-$stamp.json"
echo "exit code: $?"
printf 'saved this output to %s\n' "$LOG"
