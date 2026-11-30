#!/usr/bin/env bash
# submit one rq41 suite job per checkpoint listed in a plan file (see rq41/suite_job.py for stages).
# run on a pegasus login node from the checkout root:
#   bash rq41/ops/submit_suite.sh preview rq41/ops/plans/<plan>.tsv   # checks only; submits nothing
#   bash rq41/ops/submit_suite.sh submit  rq41/ops/plans/<plan>.tsv
# plan format: "label run_name step core3 hours [stages]" per line; core3 is yes or no; '#' starts a
# comment. the optional stages column (comma list starting with restore) reruns only some stages,
# for example restore,suite; without it every default stage runs (lettered only runs when listed).
# each job: rq41/suite.sbatch, 1 v100, 2 cpus, 32 gb, wall time from the hours column.
# the code is copied to a frozen snapshot first; plan and receipts are saved in the batch folder.
set -euo pipefail

mode="${1:-}"; planfile="${2:-}"
[[ ( "$mode" == preview || "$mode" == submit ) && -f "$planfile" ]] || {
  echo "usage: bash rq41/ops/submit_suite.sh preview|submit PLAN.tsv" >&2; exit 2; }

U=/scratch/gw1b-class/users/$USER
R=/scratch/gw1b-class/teams/team3/runs
C=$PWD
[[ "$C" == /scratch/gw1b-class/users/"$USER"/* ]] || { echo "run from the checkout root via its /scratch path" >&2; exit 2; }
for f in rq41/suite.sbatch rq41/suite_job.py rq41/suite_eval.py rq41/suite.py rq41/bpb.py rq41/full_eval.py \
         rq41/suite_v1_revisions.json rq41/pilot_revisions.json rq41/lettered.py rq41/lettered_eval.py \
         rq41/lettered_revisions.json rq41/lettered_tasks_hc/utils.py; do
  [[ -f "$C/$f" ]] || { echo "missing $f; copy the suite files first" >&2; exit 2; }
done

plan=()
while read -r label run step core3 hours stages extra; do
  [[ -z "${label:-}" || "$label" == \#* ]] && continue
  [[ -n "${hours:-}" && -z "${extra:-}" ]] || { echo "bad plan line for $label" >&2; exit 2; }
  stages="${stages:-restore,core3,suite,bpb}"
  [[ "$stages" =~ ^restore(,(core3|suite|lettered|bpb))*$ ]] || { echo "$label: stages must start with restore" >&2; exit 2; }
  [[ "$core3" == yes || "$core3" == no ]] || { echo "$label: core3 must be yes or no" >&2; exit 2; }
  [[ "$hours" =~ ^[0-9]+$ ]] && (( hours >= 1 && hours <= 24 )) || { echo "$label: hours must be 1 to 24" >&2; exit 2; }
  [[ "$run" == /* ]] || run="$R/$run"
  plan+=("$label $run $step $core3 $hours $stages")
done < "$planfile"
(( ${#plan[@]} > 0 )) || { echo "plan file lists no jobs" >&2; exit 2; }

echo "checking every planned checkpoint before submitting anything"
labels=(); gpu_hours=0
for row in "${plan[@]}"; do
  read -r label run step core3 hours stages <<< "$row"
  labels+=("$label"); gpu_hours=$(( gpu_hours + hours ))
  if ! grep -qs '"finished": *true' "$run/summary.json"; then
    # an unfinished run is scored only when named on purpose (decision log entry of november 29, 2026, 23:00 et)
    [[ "$(basename "$run")" == "${RQ41_ALLOW_UNFINISHED:-}" ]] || {
      echo "$run: training not finished (set RQ41_ALLOW_UNFINISHED=$(basename "$run") to score it anyway)" >&2; exit 1; }
    echo "  note: $(basename "$run") is unfinished; scoring it because RQ41_ALLOW_UNFINISHED names it"
  fi
  [[ -f "$run/checkpoints/$step/meta/metadata" ]] || { echo "$run: step $step not retained" >&2; exit 1; }
  printf '  %-18s %-48s step %-6s core3=%-3s %sh  %s\n' "$label" "$(basename "$run")" "$step" "$core3" "$hours" "$stages"
done
dups="$(printf '%s\n' "${labels[@]}" | sort | uniq -d)"
[[ -z "$dups" ]] || { echo "duplicate labels in plan: $dups" >&2; exit 2; }
active="$(squeue -h -u "$USER" -o %j)"
for label in "${labels[@]}"; do
  if grep -qx "rq41-suite-$label" <<< "$active"; then
    echo "rq41-suite-$label is already queued or running; check squeue first" >&2; exit 1
  fi
done
echo "${#plan[@]} jobs; wall-time limits add up to ${gpu_hours} gpu-hours (an upper bound, not an estimate)"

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
  (cd "$SNAP" && sha256sum gw1b/*.py rq41/*.py rq41/*.sbatch rq41/*.json rq41/lettered_tasks_hc/*.yaml rq41/lettered_tasks_hc/*.py) || true
} > "$B/source_record.txt"
cp "$planfile" "$B/plan_file.tsv"
printf '%s\n' "${plan[@]}" > "$B/plan.tsv"
for row in "${plan[@]}"; do
  read -r label run step core3 hours stages <<< "$row"
  cmd=(sbatch --parsable --job-name="rq41-suite-$label" --time="$(printf '%02d' "$hours"):00:00"
       --output="$U/jobs/rq41-suite-$label-%j.out" "$SNAP/rq41/suite.sbatch" "$SNAP" "$run" "$step" "$core3" "$B/$label" "$stages")
  printf '%q ' "${cmd[@]}" > "$B/$label-command.txt"; echo >> "$B/$label-command.txt"
  job="$("${cmd[@]}")"
  echo "$job" > "$B/$label-job_id.txt"
  echo "$label: job $job -> $B/$label"
done
echo "batch folder: $B"
echo "check progress with: bash rq41/ops/check_suite.sh $B"
