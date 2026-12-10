#!/usr/bin/env bash
# Configurable CPU-only SLURM template for LogXY dataset prep, validation,
# manifest generation, and saved-prediction statistical evaluation.
# Replace <PLACEHOLDERS> after running `/logxy-cluster audit`.

#SBATCH --job-name=logxy-cpu
#SBATCH --partition=<CPU_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

LOGXY_REPO="${LOGXY_REPO:-$PWD}"
LOGXY_VENV="${LOGXY_VENV:-$LOGXY_REPO/.venv-cpu}"

cd "$LOGXY_REPO"
mkdir -p logs
# shellcheck disable=SC1090
source "$LOGXY_VENV/bin/activate"
export PYTHONPATH="$LOGXY_REPO/src:$LOGXY_REPO"

export LOGXY_DATA_ROOT="${LOGXY_DATA_ROOT:?Set LOGXY_DATA_ROOT}"
export LOGXY_OUTPUT_ROOT="${LOGXY_OUTPUT_ROOT:?Set LOGXY_OUTPUT_ROOT}"
export LOGXY_CHECKPOINT_ROOT="${LOGXY_CHECKPOINT_ROOT:-$LOGXY_REPO/models}"
export LOGXY_FEATURE_CACHE_ROOT="${LOGXY_FEATURE_CACHE_ROOT:-$LOGXY_OUTPUT_ROOT/feature_cache}"
export LOGXY_EXPERIMENT_TRACKING_ROOT="${LOGXY_EXPERIMENT_TRACKING_ROOT:-$LOGXY_OUTPUT_ROOT/experiment_tracking}"
export WANDB_PROJECT="${WANDB_PROJECT:-logxy}"

python scripts/logxy_validate.py environment --device cpu

if [[ $# -eq 0 ]]; then
  echo "Usage: sbatch configs/hpc/slurm_cpu_eval.sh python scripts/<script>.py [args...]" >&2
  exit 1
fi
exec "$@"
