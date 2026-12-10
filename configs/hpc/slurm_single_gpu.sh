#!/usr/bin/env bash
# Configurable single-GPU SLURM template for LogXY CUDA training/evaluation.
# Replace <PLACEHOLDERS> after running `/logxy-cluster audit` on your cluster.
# Do NOT submit without verifying partition, GPU GRES, VRAM, and wall-time limits.

#SBATCH --job-name=logxy-gpu
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

# --- 1. Repository & Python environment (edit to match your cluster) ---
LOGXY_REPO="${LOGXY_REPO:-$PWD}"
LOGXY_VENV="${LOGXY_VENV:-$LOGXY_REPO/.venv-cuda}"

# Optional cluster modules (uncomment and adapt if your HPC uses Lmod/Environment Modules)
# module purge
# module load cuda/12.1 python/3.11

cd "$LOGXY_REPO"
mkdir -p logs
# shellcheck disable=SC1090
source "$LOGXY_VENV/bin/activate"
export PYTHONPATH="$LOGXY_REPO/src:$LOGXY_REPO"

# --- 2. Portable LogXY artifact roots (must reside outside Git) ---
export LOGXY_DATA_ROOT="${LOGXY_DATA_ROOT:?Set LOGXY_DATA_ROOT to your dataset root}"
export LOGXY_OUTPUT_ROOT="${LOGXY_OUTPUT_ROOT:?Set LOGXY_OUTPUT_ROOT to your durable output root}"
export LOGXY_CHECKPOINT_ROOT="${LOGXY_CHECKPOINT_ROOT:?Set LOGXY_CHECKPOINT_ROOT to your checkpoint root}"
export LOGXY_FEATURE_CACHE_ROOT="${LOGXY_FEATURE_CACHE_ROOT:-$LOGXY_OUTPUT_ROOT/feature_cache}"
export LOGXY_EXPERIMENT_TRACKING_ROOT="${LOGXY_EXPERIMENT_TRACKING_ROOT:-$LOGXY_OUTPUT_ROOT/experiment_tracking}"
export LOGXY_CUDA_ALLOC_CONF="${LOGXY_CUDA_ALLOC_CONF:-expandable_segments:True}"

# --- 3. Mandatory online W&B configuration (never hardcode WANDB_API_KEY here) ---
export WANDB_PROJECT="${WANDB_PROJECT:-logxy}"
if [[ -z "${WANDB_API_KEY:-}" && ! -f "$HOME/.netrc" ]]; then
  echo "ERROR: Online W&B authentication required (set WANDB_API_KEY or run wandb login)." >&2
  exit 2
fi

# --- 4. Pre-flight environment & GPU verification ---
echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
python scripts/logxy_validate.py environment --device auto

# --- 5. Execute LogXY command passed as arguments (or replace below) ---
if [[ $# -eq 0 ]]; then
  echo "Usage: sbatch configs/hpc/slurm_single_gpu.sh python scripts/<script>.py [args...]" >&2
  exit 1
fi
exec "$@"
