#!/usr/bin/env bash
# Portable Linux/CUDA template for Stage 11.7 (Contrastive Thermal -> AOS Self-Distillation).
#SBATCH --job-name=logxy-stage11-7
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00

set -euo pipefail

: "${LOGXY_REPO_ROOT:?Set LOGXY_REPO_ROOT to your cloned forest-drones repository}"
: "${LOGXY_ARTIFACT_ROOT:?Set LOGXY_ARTIFACT_ROOT to the parent directory of data/, outputs/, and checkpoints/}"
: "${HF_HOME:?Set HF_HOME to your HuggingFace cache containing facebook/dinov3-vits16-pretrain-lvd1689m}"
: "${WANDB_PROJECT:=logxy}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG_PATH="${CONFIG_PATH:-${LOGXY_REPO_ROOT}/configs/publication/stage_11_7_contrastive_distillation.json}"
DEVICE="${DEVICE:-cuda}"

cd "${LOGXY_REPO_ROOT}"
export PYTHONPATH="src:."

"${PYTHON_BIN}" scripts/run_stage11_7_contrastive_distillation.py \
  --config "${CONFIG_PATH}" \
  --artifact-root "${LOGXY_ARTIFACT_ROOT}" \
  --output-dir "${LOGXY_ARTIFACT_ROOT}/outputs/stage11_7_contrastive_distillation" \
  --repo-root "${LOGXY_REPO_ROOT}" \
  --device "${DEVICE}" \
  --wandb-mode online \
  --wandb-project "${WANDB_PROJECT}"
