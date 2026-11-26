#!/usr/bin/env bash
# full-split structure dry run of the new suite code: real lm-eval 0.4.13, real pinned data, every
# question of arc_challenge, winogrande, lambada_openai, mmlu and mmlu_continuation, but a fake model
# that returns made-up scores. it checks that every real question converts into a verified record
# before any gpu time is spent. no gpu, no checkpoint, no slurm job.
# run on a pegasus login node from the checkout root:
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/dryrun_suite.sh [--offline]
# --offline reads datasets only from the local cache, exactly as the gpu suite stage now does.
# writes rq41_outputs/suite-dryrun-<time>/ (synthetic, safe to delete later) and a log in rq41_logs/.
set -uo pipefail
U=/scratch/gw1b-class/users/$USER
[[ -x bin/gw1b-exec && -f rq41/suite_eval.py ]] || { echo "run from the checkout root after copying the suite files" >&2; exit 2; }
mkdir -p "$U/rq41_logs" "$U/rq41_outputs"
stamp="$(date +%Y%m%d-%H%M%S)"
LOG="$U/rq41_logs/suite_dryrun-$stamp.log"
OUT="$U/rq41_outputs/suite-dryrun-$stamp"
exec > >(tee -a "$LOG") 2>&1
if [[ "${1:-}" == --offline ]]; then
  export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
  echo "offline: datasets come only from the local cache"
fi
nice -n 10 bin/gw1b-exec python -u -m rq41.suite_eval --fake-lm --out "$OUT"
code=$?
echo "dry run exit code: $code"
if [[ $code -eq 0 ]]; then
  echo "-- re-reading the bundle and its hashes, then summarizing (made-up scores, near chance by design)"
  bin/gw1b-exec python -m rq41.suite_analysis summary "$OUT"
fi
printf 'saved this output to %s\n' "$LOG"
