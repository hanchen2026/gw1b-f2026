#!/usr/bin/env bash
# submit full-split earlier/later pair evaluations listed in a plan file.
# run on a pegasus login node from the checkout root:
#   bash rq41/ops/submit_pairs.sh preview rq41/ops/plans/<plan>.tsv   # check only; submits nothing
#   bash rq41/ops/submit_pairs.sh submit  rq41/ops/plans/<plan>.tsv
# plan format: one job per line, "label run_name earlier_step later_step"; '#' starts a comment.
# runs are read from team 3's run folder unless run_name is an absolute path.
# each job: rq41/full.sbatch (1 v100, 2 cpus, 32 gb, up to 4 hours), hellaswag/arc_easy/piqa full splits.
# the code is copied to a frozen snapshot first, and the plan file is saved in the batch folder.
set -euo pipefail

mode="${1:-}"; planfile="${2:-}"
[[ ( "$mode" == preview || "$mode" == submit ) && -f "$planfile" ]] || {
  echo "usage: bash rq41/ops/submit_pairs.sh preview|submit PLAN.tsv" >&2; exit 2; }

U=/scratch/gw1b-class/users/$USER
R=/scratch/gw1b-class/teams/team3/runs
C=$PWD
[[ "$C" == /scratch/gw1b-class/users/"$USER"/* && -f "$C/rq41/full.sbatch" ]] || {
  echo "run from the checkout root via its /scratch path: cd $U/rq41-hc" >&2; exit 2; }

plan=()
while read -r label run early late extra; do
  [[ -z "${label:-}" || "$label" == \#* ]] && continue
  [[ -n "${late:-}" && -z "${extra:-}" ]] || { echo "bad plan line for $label" >&2; exit 2; }
  [[ "$run" == /* ]] || run="$R/$run"
  plan+=("$label $run $early $late")
done < "$planfile"
(( ${#plan[@]} > 0 )) || { echo "plan file lists no jobs" >&2; exit 2; }

echo "checking every planned checkpoint before submitting anything"
labels=()
for row in "${plan[@]}"; do
  read -r label run early late <<< "$row"
  labels+=("$label")
  grep -q '"finished": *true' "$run/summary.json" || { echo "$run: training not finished" >&2; exit 1; }
  (( early < late )) || { echo "$label: earlier step must be smaller" >&2; exit 1; }
  for step in "$early" "$late"; do
    [[ -f "$run/checkpoints/$step/meta/metadata" ]] || { echo "$run: step $step not retained" >&2; exit 1; }
  done
  printf '  %-16s %-52s %s -> %s\n' "$label" "$(basename "$run")" "$early" "$late"
done
dups="$(printf '%s\n' "${labels[@]}" | sort | uniq -d)"
[[ -z "$dups" ]] || { echo "duplicate labels in plan: $dups" >&2; exit 2; }

# refuse only true duplicates: a planned label that is already queued or running.
active="$(squeue -h -u "$USER" -o %j)"
for label in "${labels[@]}"; do
  if grep -qx "rq41-full-$label" <<< "$active"; then
    echo "rq41-full-$label is already queued or running; check squeue first" >&2; exit 1
  fi
done

if [[ "$mode" == preview ]]; then
  echo "preview only: repeat with 'submit' to snapshot the code and queue ${#plan[@]} jobs"
  exit 0
fi

size_mb="$(du -sm "$C" | cut -f1)"
(( size_mb < 2000 )) || { echo "checkout is ${size_mb} MB; check what is inside before snapshotting" >&2; exit 1; }

TAG="$(basename "$planfile" .tsv)-$(date +%Y%m%d-%H%M%S)"
SNAP=$U/rq41-snapshots/$TAG
B=$U/rq41_outputs/$TAG
mkdir -p "$U/rq41-snapshots" "$U/jobs" "$B"
cp -a "$C" "$SNAP"
{
  echo "snapshot of $C taken $(date -Iseconds)"
  git -C "$SNAP" rev-parse HEAD || echo "no git commit recorded"
  git -C "$SNAP" status --porcelain || true
  (cd "$SNAP" && sha256sum gw1b/*.py rq41/*.py rq41/*.sbatch rq41/pilot_revisions.json) || true
} > "$B/source_record.txt"
cp "$planfile" "$B/plan_file.tsv"
printf '%s\n' "${plan[@]}" > "$B/plan.tsv"

for row in "${plan[@]}"; do
  read -r label run early late <<< "$row"
  cmd=(sbatch --parsable --job-name="rq41-full-$label" --output="$U/jobs/rq41-full-$label-%j.out"
       "$SNAP/rq41/full.sbatch" "$SNAP" "$run" "$early" "$late" "$B/$label")
  printf '%q ' "${cmd[@]}" > "$B/$label-command.txt"; echo >> "$B/$label-command.txt"
  job="$("${cmd[@]}")"
  echo "$job" > "$B/$label-job_id.txt"
  echo "$label: job $job -> $B/$label"
done
echo "batch folder: $B"
echo "check progress with: bash rq41/ops/check_wave.sh $B"
