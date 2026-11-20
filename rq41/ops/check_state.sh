#!/usr/bin/env bash
# read-only snapshot of rq41 job state, results, code version and checkpoint availability.
# run on a pegasus login node from the private checkout root:
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc && bash rq41/ops/check_state.sh
# nothing is submitted, moved or deleted. the full output is also saved under
# /scratch/gw1b-class/users/$USER/rq41_logs/ so the record can be reviewed later.
set -uo pipefail

U=/scratch/gw1b-class/users/$USER
R=/scratch/gw1b-class/teams/team3/runs
S=$U/rq41_outputs/350m-smoke-wyc72d8v
C=$PWD
[[ -d "$C/rq41" && -d "$C/gw1b" ]] || { echo "run this from the checkout root (cd $U/rq41-hc); current folder: $C" >&2; exit 2; }
mkdir -p "$U/rq41_logs"
LOG="$U/rq41_logs/check_state-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
section() { printf '\n######## %s\n' "$*"; }

section "A. scheduler: rq41 jobs since nov 12, then anything still queued or running"
sacct -u "$USER" -X -S 2026-11-12 --format=JobID%12,JobName%22,State%14,ExitCode,Elapsed,AllocTRES%45 | grep -E 'JobID|rq41'
squeue -u "$USER" -o '%.12i %.22j %.9T %.10M %.12l %R'

section "B. corrected 350m smoke batch"
ls "$S" "$S/adamw" "$S/muon"
python3 rq41/ops/inspect_results.py summary "$S/adamw" "$S/muon"
echo "-- 350m gate (exit 0 means both optimizers may go to full splits):"
python3 rq41/ops/inspect_results.py gate-350m "$S"; echo "gate exit code: $?"
for f in "$U"/jobs/rq41-350m-adamw-138803273.out "$U"/jobs/rq41-350m-muon-138803274.out "$U"/jobs/rq41-350m-muon-138803268.out; do
  echo "-- last lines of $f"; tail -n 15 "$f"
done

section "C. full-split submissions and every output batch"
ls -d "$U"/rq41_outputs/*/
ls "$U/jobs" | grep -E 'full|team3' || echo "no full-split or five-task job logs"

section "D. code in this checkout (compare with the zip hashes)"
echo "checkout: $C"
for f in rq41/full.sbatch rq41/full_eval.py rq41/submit_full.py rq41/pair.py rq41/submit_350m.py rq41/pair.sbatch; do
  [[ -f "$C/$f" ]] && echo "present: $f" || echo "MISSING: $f"
done
git -C "$C" rev-parse HEAD
git -C "$C" status --porcelain
(cd "$C" && sha256sum rq41/full_eval.py rq41/full.sbatch rq41/pair.py rq41/submit_full.py rq41/submit_350m.py \
  rq41/pilot_revisions.json gw1b/lm_eval_adapter.py gw1b/rq41_records.py gw1b/rq41_analysis.py gw1b/rq41_evaluation.py \
  | cut -c1-12,65-)
du -sh "$C" "$U/rq41_outputs/three-seeds-500-20261109-112326/seed0"/*
df -h "$U" | tail -n 1

section "E. retained checkpoints and training completion for every run in scope"
for r in team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s{0,1,2} team3-e1b-muon-lr4.8e-3-wd0.1-tok1B-s0 \
         team3-e1-adamw-lr4.8e-3-wd0.1-tok0.5B-s0 team3-e1-muon-lr4.8e-3-wd0.3-tok0.5B-s0 \
         team3-e5-{adamw,muon}-lr4.8e-3-wd0.1-tok2B-s0 team3-e8-{adamw,muon}-lr4.8e-3-wd0.1-tok3.5B-s0; do
  printf '%-46s %s | %s\n' "$r" "$(ls "$R/$r/checkpoints" 2>&1 | tr '\n' ' ')" \
    "$(grep -o '"finished": *[a-z]*' "$R/$r/summary.json" 2>&1)"
done

section "F. other runs, 2b seed candidates, other teams' handoffs"
ls "$R" | grep -v -E 'team3-e(1|1b|5|8)-'
ls /scratch/gw1b-class/teams/team4 /scratch/gw1b-class/teams/team4/runs /scratch/gw1b-class/teams/team2/runs 2>&1 | head -40
for s in 1 2; do
  echo "-- config differences, seed 0 vs seed $s (expect only name and seed lines)"
  diff "$R/team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s0/config.yaml" "$R/team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s$s/config.yaml"
done
echo "-- task files mentioning gw_heldout or lettered formats in the shared class checkout"
grep -rl --include='*.yaml' -e gw_heldout -e lettered /SEAS/groups/gw1b-class/gw1b-f2026 2>/dev/null | head

section "G. partition limits and stage timings of earlier runs (runtime calibration)"
sinfo -p gpu -o '%P %l %G' | head -n 5
ls -l --time-style=+%T "$U"/rq41_outputs/three-seeds-500-20261109-112326/seed0/{plan.json,*.log,comparison.json}
ls -l --time-style=+%T "$U"/rq41_outputs/200m-both-20261112-015920/adamw/{plan.json,*.log,comparison.json}

printf '\nsaved this output to %s\n' "$LOG"
