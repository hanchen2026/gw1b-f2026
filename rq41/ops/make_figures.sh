#!/usr/bin/env bash
# draw the rq41 figures (rq41/figures.py) for the newest analysis folder, or for the folder given.
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/make_figures.sh [ANALYSIS_FOLDER]
# writes ANALYSIS_FOLDER/figures/ (png for slides, svg for the report, captions.md). cpu only, seconds.
# if the class environment has no matplotlib, it says so and prints how to copy the folder to the mac.
set -uo pipefail
U=/scratch/gw1b-class/users/$USER
[[ -x bin/gw1b-exec && -f rq41/figures.py ]] || { echo "run from the checkout root: cd $U/rq41-hc" >&2; exit 2; }
A="${1:-$(ls -d "$U"/rq41_analysis/*/ 2>/dev/null | sort | tail -n 1)}"
A="${A%/}"
[[ -f "$A/results.json" && -f "$A/scores.csv" ]] || { echo "no finished analysis folder found (run rq41/ops/run_analysis.sh first)" >&2; exit 2; }
echo "analysis folder: $A"
if ! bin/gw1b-exec python -c "import matplotlib" 2>/dev/null; then
  echo "matplotlib is not in the class environment, so the figures cannot be drawn on pegasus."
  echo "copy the analysis folder to the mac instead (run this on the mac):"
  echo "  mkdir -p ~/Desktop/Project/gw1b-f2026/rq41/results_local && scp -r hanc26@pegasus.arc.gwu.edu:$A ~/Desktop/Project/gw1b-f2026/rq41/results_local/"
  exit 3
fi
nice -n 10 bin/gw1b-exec python -m rq41.figures "$A"
echo "copy the figures to the mac with:"
echo "  mkdir -p ~/Desktop/Project/gw1b-f2026/rq41/results_local && scp -r hanc26@pegasus.arc.gwu.edu:$A ~/Desktop/Project/gw1b-f2026/rq41/results_local/"
