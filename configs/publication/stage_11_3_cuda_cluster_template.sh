#!/usr/bin/env bash
# Portable Linux/CUDA execution template for Stage 11.3 (ViT-S Web vs ViT-L Web vs ViT-L SAT-493M).
#SBATCH --job-name=logxy-stage11-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

set -euo pipefail

: "${LOGXY_REPO_ROOT:?Set LOGXY_REPO_ROOT to your cloned forest-drones repository}"
: "${LOGXY_DATA_ROOT:?Set LOGXY_DATA_ROOT to the directory holding forestpersons_ir/ and aos/}"
: "${LOGXY_OUTPUT_ROOT:?Set LOGXY_OUTPUT_ROOT to a writable experiment output directory}"
: "${HF_HOME:?Set HF_HOME to your HuggingFace cache containing DINOv3 checkpoints}"
: "${WANDB_PROJECT:=logxy}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG_PATH="${CONFIG_PATH:-${LOGXY_REPO_ROOT}/configs/publication/stage_11_3_vitl_web_dino_unet.json}"
DEVICE="${DEVICE:-cuda}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$(dirname "${LOGXY_DATA_ROOT}")}"

cd "${LOGXY_REPO_ROOT}"
export PYTHONPATH="src:."

"${PYTHON_BIN}" scripts/run_stage11_3_vitl_web_comparison.py \
  --config "${CONFIG_PATH}" \
  --artifact-root "${ARTIFACT_ROOT}" \
  --output-dir "${LOGXY_OUTPUT_ROOT}/stage11_3_vitl_web_comparison" \
  --repo-root "${LOGXY_REPO_ROOT}" \
  --device "${DEVICE}" \
  --wandb-mode online \
  --wandb-project "${WANDB_PROJECT}"
