#!/usr/bin/env bash
# wave 1: full-split earlier/final pair evaluations of hellaswag, arc_easy and piqa.
# run on a pegasus login node from the private checkout root:
#   cd /scratch/gw1b-class/users/hanc26/rq41-hc
#   bash rq41/ops/submit_wave1.sh preview main     # show the plan; submits nothing
#   bash rq41/ops/submit_wave1.sh submit main      # 100m seeds 0-2 and 200m adamw/muon (5 jobs)
#   bash rq41/ops/submit_wave1.sh submit 350m      # 350m adamw/muon (2 jobs), only if the smoke gate passes
#   bash rq41/ops/submit_wave1.sh submit all       # all 7 jobs in one batch folder
# each job: rq41/full.sbatch, 1 v100, 2 cpus, 32 gb, up to 4 hours.
# before submitting, the checkout is copied to a frozen snapshot that the jobs execute,
# so later file transfers into rq41-hc cannot change queued work.
# outputs: /scratch/gw1b-class/users/$USER/rq41_outputs/<tag>/<label>/ plus receipts in <tag>/.
set -euo pipefail

mode="${1:-}"; group="${2:-}"
[[ "$mode" == preview || "$mode" == submit ]] && [[ "$group" == main || "$group" == 350m || "$group" == all ]] || {
  echo "usage: bash rq41/ops/submit_wave1.sh preview|submit main|350m|all" >&2; exit 2; }

U=/scratch/gw1b-class/users/$USER
R=/scratch/gw1b-class/teams/team3/runs
SMOKE=$U/rq41_outputs/350m-smoke-wyc72d8v
C=$PWD
# the public /scratch spelling must reach the jobs; a /gpfs path broke the first 350m attempt.
[[ "$C" == /scratch/gw1b-class/users/"$USER"/* && -f "$C/rq41/full.sbatch" ]] || {
  echo "run from the checkout root via its /scratch path: cd $U/rq41-hc" >&2; exit 2; }

# label run early_step final_step
plan=()
if [[ "$group" == main || "$group" == all ]]; then
  for s in 0 1 2; do plan+=("100m-s$s team3-e1b-adamw-lr4.8e-3-wd0.1-tok1B-s$s 2000 3814"); done
  for o in adamw muon; do plan+=("200m-$o team3-e5-$o-lr4.8e-3-wd0.1-tok2B-s0 3000 3814"); done
fi
if [[ "$group" == 350m || "$group" == all ]]; then
  # steps come from the validated smoke selection, so 350m uses the same checkpoints it passed with.
  gate_output="$(python3 rq41/ops/inspect_results.py gate-350m "$SMOKE")" || {
    echo "350m gate failed: inspect $SMOKE before submitting 350m full splits" >&2; exit 1; }
  while read -r optimizer run early late; do
    plan+=("350m-$optimizer $(basename "$run") $early $late")
  done <<< "$gate_output"
fi

echo "checking every planned checkpoint before submitting anything"
for row in "${plan[@]}"; do
  read -r label run early late <<< "$row"
  grep -q '"finished": *true' "$R/$run/summary.json" || { echo "$run: training not finished" >&2; exit 1; }
  for step in "$early" "$late"; do
    [[ -f "$R/$run/checkpoints/$step/meta/metadata" ]] || { echo "$run: step $step not retained" >&2; exit 1; }
  done
  printf '  %-12s %-46s %s -> %s\n' "$label" "$run" "$early" "$late"
done

# refuse only true duplicates: a planned label that is already queued or running.
active="$(squeue -h -u "$USER" -o %j)"
for row in "${plan[@]}"; do
  read -r label _ <<< "$row"
  if grep -qx "rq41-full-$label" <<< "$active"; then
    echo "rq41-full-$label is already queued or running; check squeue first" >&2; exit 1
  fi
done

if [[ "$mode" == preview ]]; then
  echo "preview only: repeat with 'submit $group' to snapshot the code and queue ${#plan[@]} jobs"
  exit 0
fi

size_mb="$(du -sm "$C" | cut -f1)"
(( size_mb < 2000 )) || { echo "checkout is ${size_mb} MB; check what is inside before snapshotting" >&2; exit 1; }

TAG="full3-$group-$(date +%Y%m%d-%H%M%S)"
SNAP=$U/rq41-snapshots/$TAG
B=$U/rq41_outputs/$TAG
mkdir -p "$U/rq41-snapshots" "$U/jobs" "$B"
cp -a "$C" "$SNAP"
{
  echo "snapshot of $C taken $(date -Iseconds)"
  git -C "$SNAP" rev-parse HEAD
  git -C "$SNAP" status --porcelain
  (cd "$SNAP" && sha256sum gw1b/*.py rq41/*.py rq41/*.sbatch rq41/pilot_revisions.json)
} > "$B/source_record.txt"
printf '%s\n' "${plan[@]}" > "$B/plan.tsv"

for row in "${plan[@]}"; do
  read -r label run early late <<< "$row"
  cmd=(sbatch --parsable --job-name="rq41-full-$label" --output="$U/jobs/rq41-full-$label-%j.out"
       "$SNAP/rq41/full.sbatch" "$SNAP" "$R/$run" "$early" "$late" "$B/$label")
  printf '%q ' "${cmd[@]}" > "$B/$label-command.txt"; echo >> "$B/$label-command.txt"
  job="$("${cmd[@]}")"
  echo "$job" > "$B/$label-job_id.txt"
  echo "$label: job $job -> $B/$label"
done
echo "batch folder: $B"
echo "check progress with: bash rq41/ops/check_wave.sh $B"
