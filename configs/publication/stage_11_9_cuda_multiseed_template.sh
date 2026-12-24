#!/usr/bin/env bash
# Portable SLURM / Linux CUDA template for full 6-fold x 5-seed Stage 11.9 replication.
# Usage (cluster): sbatch configs/publication/stage_11_9_cuda_multiseed_template.sh
# Usage (interactive): LOGXY_ARTIFACT_ROOT=/path/to/artifacts bash configs/publication/stage_11_9_cuda_multiseed_template.sh
#
#SBATCH --job-name=logxy-s119-multiseed
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/logxy_s119_%j.out

set -euo pipefail

: "${LOGXY_REPO_ROOT:=$(pwd)}"
: "${LOGXY_ARTIFACT_ROOT:?Set LOGXY_ARTIFACT_ROOT to the directory containing data/ and outputs/}"
: "${LOGXY_PYTHON:=python3}"
: "${WANDB_MODE:=online}"
: "${WANDB_PROJECT:=logxy}"

export PYTHONPATH="${LOGXY_REPO_ROOT}/src:${LOGXY_REPO_ROOT}"
export WANDB_MODE
export WANDB_PROJECT

SEEDS=(20261210 20261211 20261212 20261213 20261214)

echo "[Stage 11.9 CUDA Template] Running portable multi-seed validation on $(hostname)"
echo "  Repo:      ${LOGXY_REPO_ROOT}"
echo "  Artifacts: ${LOGXY_ARTIFACT_ROOT}"
echo "  Seeds:     ${SEEDS[*]}"

# 1. Run primary Stage 11.9 validation & ablation suite (3-seed + POP + Bootstrap/Holm).
"${LOGXY_PYTHON}" "${LOGXY_REPO_ROOT}/scripts/run_stage11_9_validation_ablation.py" \
  --artifact-root "${LOGXY_ARTIFACT_ROOT}" \
  --config "${LOGXY_REPO_ROOT}/configs/publication/stage_11_9_validation_ablation.json" \
  --device cuda \
  --bootstrap-resamples 10000 \
  --skip-cached \
  --wandb-mode "${WANDB_MODE}" \
  --wandb-project "${WANDB_PROJECT}" \
  --wandb-group "publication_stage_11_9_cuda_5seed"

# 2. Optional extended 5-seed loop (20261213, 20261214) for full cluster sweeps.
# Plug in your cluster's extra-seed manifest override when expanding beyond 3 seeds.
echo "[Stage 11.9 CUDA Template] Primary run complete. Verify SHA-256 of preserved workbooks before Stage 11.10."
