#!/usr/bin/env bash
# full-split structure dry run of the lettered h2 tasks (decision log d-22): real lm-eval 0.4.13, real
# pinned data read from the local cache only (as the gpu stage does), every question of the lettered
# arc_easy, arc_challenge, piqa and hellaswag, and a fake model with made-up scores. it also checks that
# each lettered task holds exactly the same documents as its cloze twin. no gpu, no checkpoint, no slurm job.
# run on a pegasus login node from the checkout root:
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/dryrun_lettered.sh
# writes rq41_outputs/lettered-dryrun-<time>/ (synthetic, ignored by the analysis) and a log in rq41_logs/.
set -uo pipefail
U=/scratch/gw1b-class/users/$USER
[[ -x bin/gw1b-exec && -f rq41/lettered_eval.py && -f rq41/lettered_tasks_hc/utils.py ]] || {
  echo "run from the checkout root after copying the lettered files" >&2; exit 2; }
mkdir -p "$U/rq41_logs" "$U/rq41_outputs"
stamp="$(date +%Y%m%d-%H%M%S)"
LOG="$U/rq41_logs/lettered_dryrun-$stamp.log"
OUT="$U/rq41_outputs/lettered-dryrun-$stamp"
exec > >(tee -a "$LOG") 2>&1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
echo "offline: datasets come only from the local cache"
nice -n 10 bin/gw1b-exec python -u -m rq41.lettered_eval --fake-lm --out "$OUT"
code=$?
echo "dry run exit code: $code"
if [[ $code -eq 0 ]]; then
  echo "-- re-reading the bundle and its hashes (made-up scores, near chance by design)"
  bin/gw1b-exec python -m rq41.suite_analysis summary "$OUT"
  echo "-- one rendered prompt per task, exactly as the model will see it:"
  python3 rq41/ops/show_lettered_prompts.py "$OUT"
fi
printf 'saved this output to %s\n' "$LOG"
