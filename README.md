# LogXY: People Detection Under Dense Vegetation

LogXY is a research repository for detecting partially and heavily occluded
people in UAV forest imagery. Its canonical detector combines a frozen or
LoRA-adapted DINOv3 ViT-S/16 backbone, Full-MVR feature aggregation, and an
FCOS-style person detector. YOLO11s is retained as the strongest conventional
reference. RGB and thermal experiments share verified evaluation utilities
while keeping their datasets and protocols separate.

## Canonical architecture

```text
RGB or replicated thermal image
        │
        ▼
DINOv3 ViT-S/16 ── blocks 3, 6, 9, 12
        │
        ▼
Full-MVR native / fine / coarse aggregation
        │
        ▼
shared FCOS classification + centerness + LTRB regression
        │
        ▼
calibration-selected threshold + NMS → person boxes
```

The frozen model can train its head from cached features. LoRA changes q/v
backbone activations and therefore trains online from images. Historical
variants and negative results remain preserved; the experiment registry, not
script presence alone, defines execution status.

## Verified reference results

Matched ForestPersons RGB holdout1200 (image-disjoint, not proven
scene-disjoint; thresholds selected on calibration200):

| Model | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s train5000 | 0.5710 | 0.9027 | 0.6247 | 0.6373 | 0.9062 | 0.7859 | 0.8818 | 0.3367 |
| Frozen Full-MVR FCOS | 0.3628 | 0.8133 | 0.2741 | 0.4823 | 0.8371 | 0.6305 | 0.7758 | 0.3750 |
| LoRA Full-MVR FCOS | 0.3660 | 0.8199 | 0.2657 | 0.4838 | 0.8392 | 0.6452 | 0.7818 | 0.3933 |

These are internal selected-split results, not the official full ForestPersons
benchmark. Thermal and cross-dataset results use different data and must not be
compared as if matched. See [Evaluation](docs/EVALUATION.md).

## Quick start

Python 3.11–3.13 is supported by project code; verify third-party package and
PyTorch availability for your platform. On NVIDIA systems install PyTorch from
the official selector first, then:

```bash
git clone <your-fork-url> logxy
cd logxy
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-cuda.txt -r requirements-dev.txt
export PYTHONPATH="$PWD/src:$PWD"
python scripts/logxy_validate.py environment --device auto
```

Place datasets and checkpoints outside Git, set the `LOGXY_*` variables shown
in `.env.example`, and verify their manifests/checksums:

```bash
python scripts/logxy_validate.py config --config configs/portable.example.json
python scripts/logxy_validate.py checkpoints \
  --manifest configs/checkpoints.json --checkpoint-root "$LOGXY_CHECKPOINT_ROOT"
python scripts/logxy_validate.py dataset \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons" \
  --manifest "$LOGXY_DATA_ROOT/manifests/val600.json" --open-images
```

Single-image or folder inference uses an explicit calibration-selected
threshold and never overwrites output:

```bash
python scripts/infer_logxy.py --model mvr --modality rgb --device auto \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/frozen_full_mvr_fcos.pt" \
  --input /path/to/image-or-folder --threshold 0.59 \
  --output "$LOGXY_OUTPUT_ROOT/inference/predictions.json"
```

See [Claude Code & HPC Cluster Quick-Start](docs/CLAUDE_CLUSTER_QUICKSTART.md)
(with the repository-native [`.claude/skills/logxy-cluster`](.claude/skills/logxy-cluster/SKILL.md)
skill and [`configs/hpc/`](configs/hpc/README.md) templates),
[Installation](docs/INSTALLATION.md), [Training](docs/TRAINING.md),
[GPU reproduction](docs/GPU_REPRODUCTION.md), and
[Checkpoints](docs/CHECKPOINTS.md) for executable commands and prerequisites.

## Repository map

| Path | Purpose |
|---|---|
| `src/forestpersons/` | Reusable datasets, models, evaluation, tracking, runtime |
| `scripts/` | Stable training, evaluation, inference, and analysis CLIs |
| `configs/` | Versioned protocols and portable examples |
| `tests/` | Maintained synthetic/unit/regression checks |
| `docs/reports/` | Immutable experiment reports, including NO-GO outcomes |
| `docs/benchmarks/` | Curated machine-readable metrics |
| `docs/experiment_registry/` | Authoritative status and artifact registry |
| `experiments/` | Isolated external/alternative detector adapters |

Local `data/`, `models/`, `outputs/`, virtual environments, W&B state, feature
caches, predictions, and weights are ignored. No dataset or trained checkpoint
is distributed by this repository.

## Platforms and tracking

Maintained canonical entry points accept `--device auto|cpu|mps|cuda|cuda:N`.
Automatic selection prefers CUDA, then MPS, then CPU. FP32 remains the default;
historical FP16 is not silently enabled. CUDA compatibility has been prepared
and CPU/MPS-tested, but real NVIDIA execution remains pending external
verification.

Actual training/evaluation requires successful W&B initialization (online by
default). Configure your own `WANDB_API_KEY`, `WANDB_PROJECT`, and optional
`WANDB_ENTITY`; credentials and personal entities are never embedded. LogXY
does not automatically upload datasets, images, annotations, raw predictions,
features, or checkpoints.

## Research navigation and limitations

- [Architecture](docs/ARCHITECTURE.md)
- [Datasets](docs/DATASETS.md)
- [Experiment index](docs/EXPERIMENT_INDEX.md)
- [Repository map](docs/REPOSITORY_MAP.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Chronological progress](PROGRESS.md)
- [Experiment registry](docs/experiment_registry/experiments.csv)

Dataset licenses/access gates still apply. Some historical configurations and
reports record original machine paths as provenance; portable defaults and
maintained entry points do not depend on them. CUDA-only third-party baselines
remain isolated and are not validated merely because CUDA is available.
