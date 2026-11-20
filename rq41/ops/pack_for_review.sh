#!/usr/bin/env bash
# bundle the small evidence files of one batch for transfer to the mac and review.
#   bash rq41/ops/pack_for_review.sh BATCH_FOLDER [--with-records LABEL]
# always packs plans, markers, comparisons, restores, full-split counts and manifests.
# --with-records LABEL adds that job's early/late records.jsonl (about 0.1 gb each before compression).
# the archive goes to /scratch/gw1b-class/users/$USER/review/ and nothing in the batch is changed.
set -euo pipefail
B="${1:?usage: bash rq41/ops/pack_for_review.sh BATCH_FOLDER [--with-records LABEL]}"
B="${B%/}"
U=/scratch/gw1b-class/users/$USER
mkdir -p "$U/review"
out="$U/review/$(basename "$B")-$(date +%Y%m%d-%H%M%S).tgz"
cd "$B"
files=( *.txt *.tsv )
for f in */plan.json */complete.json */repeatability.json */comparison.json */restore-*.json \
         */early/full_split.json */late/full_split.json */early/manifest.json */late/manifest.json; do
  [[ -f "$f" ]] && files+=("$f")
done
if [[ "${2:-}" == --with-records ]]; then
  files+=("${3:?label required}/early/records.jsonl" "$3/late/records.jsonl")
fi
tar czf "$out" "${files[@]}"
ls -lh "$out"
echo "on the mac: scp hanc26@pegasus.arc.gwu.edu:$out ~/Desktop/"
