#!/usr/bin/env bash
# copy the rq41 folder from the mac to the pegasus checkout (the mac copy is the source of truth).
# run on the mac from the repo root (the folder that holds rq41/):
#   cd ~/Desktop/Project/gw1b-f2026 && bash rq41/ops/copy_to_pegasus.sh
# leaves out private notes (rq41/temp*.md), local result copies (rq41/results_local) and caches.
# safe while jobs run: every queued job uses its own frozen snapshot, not the checkout.
set -euo pipefail
[[ -f rq41/suite_job.py && -d rq41/lettered_tasks_hc ]] || { echo "run from the repo root (the folder holding rq41/)" >&2; exit 2; }
shasum -a 256 rq41/lettered_tasks_hc/*.yaml rq41/lettered_tasks_hc/utils.py rq41/lettered_revisions.json
COPYFILE_DISABLE=1 tar czf - --exclude 'rq41/temp*.md' --exclude 'rq41/results_local' --exclude '__pycache__' \
  --exclude '.DS_Store' rq41 | ssh hanc26@pegasus.arc.gwu.edu '
  cd /scratch/gw1b-class/users/hanc26/rq41-hc && tar xzf - &&
  sha256sum rq41/lettered_tasks_hc/*.yaml rq41/lettered_tasks_hc/utils.py rq41/lettered_revisions.json && echo copied'
