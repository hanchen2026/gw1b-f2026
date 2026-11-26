#!/usr/bin/env bash
# score one checkpoint on the rq41 suite (see rq41/suite_job.py for the stages) on an allocated v100.
# inputs: checkout, model run, step, core3 (yes or no), fresh output directory, optional stages
# (comma list starting with restore, for reruns; default all stages).
# wall time is set at submission (rq41/ops/submit_suite.sh) from the plan's hours column.
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
[[ $# -eq 5 || $# -eq 6 ]] || { echo 'usage: suite.sbatch CHECKOUT RUN STEP CORE3(yes|no) NEW_OUTPUT [STAGES]' >&2; exit 2; }
# retain the public mount path across the container boundary.
cd "$1"
export GW1B_HOME="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=cuda
core3=()
[[ "$4" == yes ]] && core3=(--core3)
exec "$GW1B_HOME/bin/gw1b-exec" python -u -m rq41.suite_job \
  --checkout "$GW1B_HOME" --run "$2" --step "$3" --out "$5" --stages "${6:-restore,core3,suite,bpb}" ${core3[@]+"${core3[@]}"}
