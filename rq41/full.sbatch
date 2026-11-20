#!/usr/bin/env bash
# evaluate full splits for an earlier/final checkpoint pair on an allocated V100.
# inputs: checkout, model run, earlier step, final step, fresh output directory.
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch}"
[[ $# -eq 5 ]] || { echo 'usage: full.sbatch CHECKOUT RUN EARLY FINAL NEW_OUTPUT' >&2; exit 2; }
# retain the public mount path across the container boundary.
cd "$1"
export GW1B_HOME="$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=cuda
exec "$GW1B_HOME/bin/gw1b-exec" python -u -m rq41.pair \
  --checkout "$GW1B_HOME" --run "$2" --early "$3" --late "$4" --out "$5" --full-splits
