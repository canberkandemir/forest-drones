#!/usr/bin/env bash
# MR-22 Portable Cluster Execution Configuration (Linux / SLURM / Apptainer + CUDA)
#
# Provides two decoupled, reproducible cluster workflows:
#   Mode A (Default): Portable Python/PyTorch CUDA reproduction of the bounded MR-22
#                     3D volumetric occlusion, search-coverage uncertainty, and adaptive
#                     viewpoint-selection study (`scripts/run_mr22_simulation_coverage.py`).
#   Mode B (Optional): Build & run the official Ubuntu 22.04 + Apptainer Magdeburg Gazebo
#                     AOS thermal/depth simulator (`github.com/bostelma/gazebo_sim`) on a
#                     Linux cluster node (unsupported natively on macOS ARM64).
#
# Usage (SLURM):
#   sbatch --export=ALL,LOGXY_REPO=/path/to/forest-drones,LOGXY_DATA_ROOT=/path/to/LogXY/data \
#          configs/hpc/mr22_gazebo_sim_cluster.sh
#
#SBATCH --job-name=logxy-mr22-sim
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=mr22_sim_%j.out

set -euo pipefail

LOGXY_REPO="${LOGXY_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOGXY_ROOT="${LOGXY_ROOT:-${LOGXY_DATA_ROOT:-${LOGXY_REPO}/data}/..}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
YOLO_PYTHON="${YOLO_PYTHON:-${PYTHON_BIN}}"
DEVICE="${DEVICE:-cuda}"
WANDB_MODE="${WANDB_MODE:-online}"
RUN_GAZEBO_BUILD="${RUN_GAZEBO_BUILD:-0}"

echo "[MR-22 Cluster] repo=${LOGXY_REPO} root=${LOGXY_ROOT} device=${DEVICE} wandb=${WANDB_MODE}"

# ---------------------------------------------------------------------------
# Mode A: Controlled MR-22 Volumetric Occlusion & Search-Coverage Benchmark
# ---------------------------------------------------------------------------
cd "${LOGXY_REPO}"
PYTHONPATH=src "${PYTHON_BIN}" -m pytest -q tests/test_mr22_simulation_coverage.py

PYTHONPATH=src "${PYTHON_BIN}" scripts/run_mr22_simulation_coverage.py \
  --data-root "${LOGXY_ROOT}" \
  --device "${DEVICE}" \
  --yolo-python "${YOLO_PYTHON}" \
  --wandb-mode "${WANDB_MODE}" \
  --wandb-group mr22_simulation_coverage \
  --wandb-run-name "mr22_simulation_coverage_cuda_${SLURM_JOB_ID:-local}" \
  --tracking-phase mr22_simulation_coverage

# ---------------------------------------------------------------------------
# Mode B (Optional): Official Magdeburg Gazebo AOS Simulator via Apptainer
# Set RUN_GAZEBO_BUILD=1 on a Linux node with Apptainer installed.
# Do NOT download the 33,000-scene GDrive archive or 13.2 GB DeepForest archive
# automatically without explicit storage approval.
# ---------------------------------------------------------------------------
if [[ "${RUN_GAZEBO_BUILD}" == "1" ]]; then
  GAZEBO_DIR="${LOGXY_ROOT}/external_sim/gazebo_sim"
  if [[ ! -d "${GAZEBO_DIR}" ]]; then
    mkdir -p "$(dirname "${GAZEBO_DIR}")"
    git clone https://github.com/bostelma/gazebo_sim.git "${GAZEBO_DIR}"
  fi
  cd "${GAZEBO_DIR}/apptainer"
  apptainer build \
    --build-arg GZ_PATH="${GAZEBO_DIR}" \
    gazebo_sim-full.sif \
    ubuntu-gazebo_sim-full.def
  apptainer exec gazebo_sim-full.sif bash -lc "cd '${GAZEBO_DIR}/plugins' && sh build_plugins_full.sh"
  echo "[MR-22 Cluster] Official bostelma/gazebo_sim Apptainer image built at ${GAZEBO_DIR}/apptainer/gazebo_sim-full.sif"
fi
