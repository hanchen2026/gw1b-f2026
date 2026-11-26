#!/usr/bin/env bash
# run the final rq41 analysis on every finished full-split result (cpu only; several minutes).
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/run_analysis.sh
# reads /scratch/gw1b-class/users/$USER/rq41_outputs, writes a new dated folder under
# /scratch/gw1b-class/users/$USER/rq41_analysis/ with summary.md (all tables), scores.csv (every
# checkpoint, task and metric with 95% intervals) and results.json (everything, machine readable).
# nothing in the result folders is changed. safe to rerun after more jobs finish; each run is a new folder.
set -uo pipefail
U=/scratch/gw1b-class/users/$USER
[[ -x bin/gw1b-exec && -f rq41/final_analysis.py ]] || { echo "run from the checkout root: cd $U/rq41-hc" >&2; exit 2; }
OUT="$U/rq41_analysis/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$U/rq41_analysis"
nice -n 10 bin/gw1b-exec python -u -m rq41.final_analysis --outputs "$U/rq41_outputs" --out "$OUT" > /dev/null
code=$?
if [[ $code -ne 0 ]]; then echo "analysis failed with exit code $code; nothing to report" >&2; exit $code; fi
cat "$OUT/summary.md"
printf '\nfull results in %s\n' "$OUT"
echo "copy the tables to the mac with:"
echo "  mkdir -p ~/Desktop/Project/gw1b-f2026/rq41/results_local && scp -r hanc26@pegasus.arc.gwu.edu:$OUT ~/Desktop/Project/gw1b-f2026/rq41/results_local/"
