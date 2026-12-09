# Installation

## Supported environments

Project code targets Python 3.11–3.13. The original Apple environment used
Python 3.13.5, PyTorch 2.9.0 and torchvision 0.24.0. External CUDA users must
choose a PyTorch build compatible with their NVIDIA driver using the official
PyTorch installation selector; LogXY intentionally does not hardcode a CUDA
wheel index.

### NVIDIA CUDA

```bash
python3 -m venv .venv-logxy
source .venv-logxy/bin/activate
python -m pip install --upgrade pip
# Install the compatible torch + torchvision command from pytorch.org first.
python -m pip install -r requirements-cuda.txt -r requirements-dev.txt
export PYTHONPATH="$PWD/src:$PWD"
python scripts/logxy_validate.py environment --device cuda:0
```

### Apple MPS

```bash
python3 -m venv .venv-logxy
source .venv-logxy/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-mps.txt -r requirements-dev.txt
export PYTHONPATH="$PWD/src:$PWD"
python scripts/logxy_validate.py environment --device mps
```

### CPU

Install CPU PyTorch/torchvision from the official PyTorch CPU index, then:

```bash
python -m pip install -r requirements-cpu.txt -r requirements-dev.txt
export PYTHONPATH="$PWD/src:$PWD"
python scripts/logxy_validate.py environment --device cpu
```

YOLO and alternative detectors are isolated in `requirements-yolo.txt` and
`requirements-optional-detectors.txt`. MMDetection/DEIMv2 environments under
`experiments/` are not required for the canonical detector.

## Local configuration

Set `LOGXY_DATA_ROOT`, `LOGXY_OUTPUT_ROOT`, `LOGXY_CHECKPOINT_ROOT`,
`LOGXY_FEATURE_CACHE_ROOT`, and `LOGXY_EXPERIMENT_TRACKING_ROOT`. Validate
`configs/portable.example.json` after exporting them. W&B defaults to online;
set your own project/entity and authenticate outside Git. Offline mode is
available through `WANDB_MODE=offline`, but runs intended to satisfy the
project's mandatory-online protocol must not silently use it.
