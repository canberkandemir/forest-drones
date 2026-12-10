#!/usr/bin/env bash
# Configurable SLURM job array for running independent LogXY GPU experiments
# in parallel across cluster nodes (1 GPU per independent task; no DDP required).
#
# Prepare a commands file (one self-contained command per non-empty, non-comment
# line, each writing to a distinct --output-dir), e.g. experiments_queue.txt, then:
#   sbatch --array=1-4 configs/hpc/slurm_array_independent.sh experiments_queue.txt

#SBATCH --job-name=logxy-array
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

COMMANDS_FILE="${1:?Pass a path to a newline-delimited commands file}"
TASK_INDEX="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

LOGXY_REPO="${LOGXY_REPO:-$PWD}"
LOGXY_VENV="${LOGXY_VENV:-$LOGXY_REPO/.venv-cuda}"

cd "$LOGXY_REPO"
mkdir -p logs
# shellcheck disable=SC1090
source "$LOGXY_VENV/bin/activate"
export PYTHONPATH="$LOGXY_REPO/src:$LOGXY_REPO"

export LOGXY_DATA_ROOT="${LOGXY_DATA_ROOT:?Set LOGXY_DATA_ROOT}"
export LOGXY_OUTPUT_ROOT="${LOGXY_OUTPUT_ROOT:?Set LOGXY_OUTPUT_ROOT}"
export LOGXY_CHECKPOINT_ROOT="${LOGXY_CHECKPOINT_ROOT:?Set LOGXY_CHECKPOINT_ROOT}"
export LOGXY_FEATURE_CACHE_ROOT="${LOGXY_FEATURE_CACHE_ROOT:-$LOGXY_OUTPUT_ROOT/feature_cache}"
export LOGXY_EXPERIMENT_TRACKING_ROOT="${LOGXY_EXPERIMENT_TRACKING_ROOT:-$LOGXY_OUTPUT_ROOT/experiment_tracking}"
export LOGXY_CUDA_ALLOC_CONF="${LOGXY_CUDA_ALLOC_CONF:-expandable_segments:True}"
export WANDB_PROJECT="${WANDB_PROJECT:-logxy}"

if [[ -z "${WANDB_API_KEY:-}" && ! -f "$HOME/.netrc" ]]; then
  echo "ERROR: Online W&B authentication required before array task execution." >&2
  exit 2
fi

CMD_LINE="$(grep -vE '^\s*(#|$)' "$COMMANDS_FILE" | sed -n "${TASK_INDEX}p")"
if [[ -z "$CMD_LINE" ]]; then
  echo "ERROR: No command found at index $TASK_INDEX in $COMMANDS_FILE" >&2
  exit 1
fi

echo "Host: $(hostname) | Array Task: $TASK_INDEX | Executing: $CMD_LINE"
python scripts/logxy_validate.py environment --device auto
exec bash -lc "$CMD_LINE"
