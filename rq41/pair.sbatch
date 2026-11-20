#!/usr/bin/env bash
# evaluate an explicit earlier/later pair using the existing three-task protocol.
# sbatch rq41/pair.sbatch ABS_CHECKOUT ABS_RUN EARLY_STEP LATE_STEP NEW_ABS_OUTPUT [LIMIT]
# positional inputs: your code folder, a saved model run, two step numbers, a fresh result
# directory and an optional number of examples per task (default 50).
# Slurm reads the resource directives below; command-line sbatch flags can override them.
#SBATCH --job-name=rq41-pair
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
# SLURM_JOB_ID identifies a scheduler allocation; this wrapper runs on its compute node.
: "${SLURM_JOB_ID:?Submit through sbatch}"
[[ $# -ge 5 && $# -le 6 ]] || { echo 'usage: pair.sbatch CHECKOUT RUN EARLY LATE NEW_OUTPUT [LIMIT]' >&2; exit 2; }
checkout="$(cd "$1" && pwd -P)"
cd "$checkout"
export GW1B_HOME="$checkout"
# bound CPU-library thread use to keep this small evaluation within its CPU allocation.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false TOKENIZERS_PARALLELISM=false JAX_PLATFORMS=cuda
# enter the class container/venv and replace this shell with the experiment driver.
# -u flushes Python output to the job log promptly; the driver owns restoration and analysis.
exec "$checkout/bin/gw1b-exec" python -u -m rq41.pair \
  --checkout "$checkout" --run "$2" --early "$3" --late "$4" --out "$5" --limit "${6:-50}"
