#!/usr/bin/env bash
# Portable Linux/CUDA execution template for Stage 11.2 (and Stage 11.3 Web control).
# Optional Slurm directives below can be adapted to any cluster scheduler.
#SBATCH --job-name=logxy-stage11-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

set -euo pipefail

# Required environment variables (override before submitting):
: "${LOGXY_REPO_ROOT:?Set LOGXY_REPO_ROOT to your cloned forest-drones repository}"
: "${LOGXY_DATA_ROOT:?Set LOGXY_DATA_ROOT to the directory holding forestpersons_ir/ and aos/}"
: "${LOGXY_OUTPUT_ROOT:?Set LOGXY_OUTPUT_ROOT to a writable experiment output directory}"
: "${HF_HOME:?Set HF_HOME to your HuggingFace cache containing facebook/dinov3-vitl16-pretrain-sat493m}"
: "${WANDB_PROJECT:=logxy}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG_PATH="${CONFIG_PATH:-${LOGXY_REPO_ROOT}/configs/publication/stage_11_2_vitl_sat493m_dino_unet.json}"
DEVICE="${DEVICE:-cuda}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$(dirname "${LOGXY_DATA_ROOT}")}"

cd "${LOGXY_REPO_ROOT}"
export PYTHONPATH="src:."

"${PYTHON_BIN}" scripts/run_stage11_2_vitl_sat493m_dino_unet.py \
  --config "${CONFIG_PATH}" \
  --artifact-root "${ARTIFACT_ROOT}" \
  --output-dir "${LOGXY_OUTPUT_ROOT}/stage11_2_vitl_sat493m_dino_unet" \
  --repo-root "${LOGXY_REPO_ROOT}" \
  --device "${DEVICE}" \
  --wandb-mode online \
  --wandb-project "${WANDB_PROJECT}"
