#!/usr/bin/env bash
# Scheduler-agnostic portable runner for LogXY jobs (PBS, LSF, HTCondor,
# Kubernetes, containers, or bare-metal SSH nodes).
#
# Usage:
#   LOGXY_VENV=/path/to/.venv LOGXY_DATA_ROOT=/data LOGXY_OUTPUT_ROOT=/outputs \
#   LOGXY_CHECKPOINT_ROOT=/checkpoints bash configs/hpc/run_portable_job.sh \
#     python scripts/infer_logxy.py --help

set -euo pipefail

LOGXY_REPO="${LOGXY_REPO:-$PWD}"
cd "$LOGXY_REPO"

if [[ -n "${LOGXY_VENV:-}" ]]; then
  # shellcheck disable=SC1090
  source "$LOGXY_VENV/bin/activate"
fi

export PYTHONPATH="$LOGXY_REPO/src:$LOGXY_REPO"
export LOGXY_DATA_ROOT="${LOGXY_DATA_ROOT:-$LOGXY_REPO/data}"
export LOGXY_OUTPUT_ROOT="${LOGXY_OUTPUT_ROOT:-$LOGXY_REPO/outputs}"
export LOGXY_CHECKPOINT_ROOT="${LOGXY_CHECKPOINT_ROOT:-$LOGXY_REPO/models}"
export LOGXY_FEATURE_CACHE_ROOT="${LOGXY_FEATURE_CACHE_ROOT:-$LOGXY_OUTPUT_ROOT/feature_cache}"
export LOGXY_EXPERIMENT_TRACKING_ROOT="${LOGXY_EXPERIMENT_TRACKING_ROOT:-$LOGXY_OUTPUT_ROOT/experiment_tracking}"
export LOGXY_CUDA_ALLOC_CONF="${LOGXY_CUDA_ALLOC_CONF:-expandable_segments:True}"

DEVICE_CHECK="${LOGXY_DEVICE:-auto}"
python scripts/logxy_validate.py environment --device "$DEVICE_CHECK"

if [[ $# -eq 0 ]]; then
  echo "Usage: bash configs/hpc/run_portable_job.sh <command> [args...]" >&2
  exit 1
fi
exec "$@"
