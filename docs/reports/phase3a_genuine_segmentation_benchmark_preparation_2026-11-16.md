# Phase 3A Genuine Segmentation Benchmark Preparation

Date: 2026-11-16
Status: **IMPLEMENTED / UNEXECUTED — blocked by absent local data**

## Implemented benchmark foundation

The new path is isolated from historical box-supervised and detection code:

- `src/forestpersons/segmentation/genuine.py`: strict manifest loader,
  image/mask alignment and class-ID validation, exact-image duplicate and
  sequence-leakage checks, paired deterministic augmentation, streaming
  segmentation metrics and distance-transform HD95.
- `scripts/segmentation/validate_genuine_dataset.py`: read-only integrity gate
  that refuses to overwrite its JSON audit.
- `scripts/segmentation/evaluate_genuine_masks.py`: evaluates one saved
  single-channel class-ID PNG per sample, refuses missing outputs, and requires
  W&B online by default. It never uploads media or checkpoints.
- `tests/segmentation/test_genuine_masks.py`: synthetic loader fixtures only;
  no synthetic masks are research ground truth.

Manifest format `logxy_genuine_segmentation_v1` requires explicit class IDs,
split membership, image/mask paths and optional sequence IDs. It rejects paths
outside the dataset root, unreadable data, dimension mismatches, RGB masks
without a declared conversion, unknown labels, duplicate sample IDs, exact
duplicate images and sequence IDs shared across splits.

## Metrics

The evaluator reports per-class Dice, pixel IoU, precision and recall; mIoU and
mean Dice; and foreground HD95 where meaningful. Empty/empty HD95 is 0, while
one-sided empty masks are explicitly counted as undefined instead of converted
to a fabricated finite distance. Model-side runners must additionally record
median inference latency and parameter count. Semantic segmentation metrics
remain separate from COCO box AP/AR.

## Predeclared protocols

### UAVid2020 human semantic segmentation

- Preserve official 20/7/15 sequence splits.
- Train with multiclass class-ID masks; use nearest-neighbor mask transforms.
- Report all-class mIoU plus Human Dice, IoU, precision, recall and HD95.
- Use crop/tiling only on training sequences; aggregate validation/test pixels
  back in original coordinates and document overlap blending.
- Do not report pose/visibility or instance-detection metrics because those
  annotations are not verified.

### PST900 thermal survivor segmentation

- Preserve the official repository’s split files after validating them.
- Start with thermal-only input and Rescue Randy versus background/other class
  reporting; do not merge RGB and thermal experiments.
- Verify synchronized image/mask filenames, palette mapping and train/test
  leakage before training.
- Report multiclass mIoU and survivor Dice/IoU/precision/recall/HD95.

### ISIC 2016 architecture validation

- Keep the official 379-image test set locked.
- Derive a deterministic 720/180 train/calibration split from the 900 official
  training cases only, seed `20261116`, and save its manifest.
- Train the existing `OriginalUNet` with binary masks. Resize images bilinearly
  and masks with nearest-neighbor interpolation; use paired horizontal flips
  only during training.
- Select epoch/model on calibration Dice; evaluate the locked test once.
- Report lesion Dice, IoU, precision, recall, HD95, parameter count and latency.

These are independent benchmarks and may not be combined into an aggregate
score.

## Reproducible commands after authorized acquisition

```bash
cd "/Users/canberk/Documents/LogXY Project"
export PYTHONPATH=src

python scripts/segmentation/validate_genuine_dataset.py \
  --dataset-root /absolute/path/to/dataset \
  --manifest /absolute/path/to/manifest.json \
  --output /absolute/path/to/new_integrity_audit.json

python scripts/segmentation/evaluate_genuine_masks.py \
  --dataset-root /absolute/path/to/dataset \
  --manifest /absolute/path/to/manifest.json \
  --split test \
  --predictions-root /absolute/path/to/predictions \
  --output /absolute/path/to/new_metrics.json \
  --hd95-class-id 1 \
  --wandb-mode online \
  --wandb-project logxy \
  --wandb-group phase3_genuine_segmentation
```

No training command is provided until one candidate’s real files, official
split and palette are locally validated. This prevents a generic loader from
silently becoming a scientifically invalid dataset adapter.

## W&B and execution status

Online W&B is mandatory for actual training and evaluation. Required metadata
includes dataset revision/source, manifest digest, split, seed, preprocessing,
class mapping, model configuration, loss, learning rate, epoch, segmentation
metrics, latency and parameter count. Dataset images, masks and checkpoints are
never uploaded automatically.

No actual run occurred because no genuine-mask dataset is local. Therefore
there is no W&B URL, checkpoint or benchmark result to report.

## Decision

**CONDITIONAL GO for Phase 3A execution.** The benchmark code is ready and its
focused tests pass. Execution remains blocked until an official genuine-mask
dataset is acquired under a confirmed license and passes the integrity gate.
Stop here; do not begin Dino U-Net implementation or training.
