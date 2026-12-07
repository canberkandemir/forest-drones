# Phase 16A.13 — DINOv3 Feature Representation Ablation

**Date:** 2026-12-04
**Status:** completed bounded primary matrix
**Scope:** frozen DINOv3 ViT-S/16 cached-feature comparison; no backbone training

## Existing-work audit

The October native-layer ablation compared final-layer, native intermediate-layer
and Full-MVR representations after train5000 training. It did not isolate blocks
3, 6, 9 and 12 under a matched head capacity, and it did not provide the same
thermal comparison. The Phase 5 depth-9 experiment changed encoder execution
depth and MVR layer selection together, so it is not equivalent to this audit.

The canonical pipeline extracts patch tokens from blocks 3/6/9 and the normalized
final output for block 12. Each cached layer is L2-normalized. Full MVR projects
each 384-channel layer to 64 channels, concatenates 256 channels, computes native,
fine and coarse branches, and returns a 384-channel residual readout. Single-layer
arms use a 256-channel projection. All five heads therefore have 923,622 trainable
parameters. Existing caches covered every required split; no backbone inference
or new cache generation was required.

## Protocol

RGB arms used the identical nested ForestPersons train400 manifest, seed
20261204, AdamW recipe and 20 epochs. Thresholds were selected on calibration200
under the 0.425 FP/image target and frozen for val600. Thermal arms were initialized
from their matching RGB epoch-20 checkpoint and adapted for two epochs on the
canonical ForestPersonsIR train400 split; thresholds came only from calibration100
and were frozen for thermal val600. Evaluation used one-to-one IoU 0.50 matching,
COCO AP/AR, top-300 raw candidate diagnostics and identical NMS.

The bounded primary matrix executed block 3, 6, 9, 12 and Full MVR. Pairwise
3+6, 9+12 and learnable layer weighting were not executed because the primary
matrix already isolated a clear block-9 effect; adding another fusion family
would broaden the experiment beyond the requested representation audit.

## RGB val600

| Representation | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image | Raw IoU75 | Post-NMS IoU75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Block 3 | 0.0699 | 0.0192 | 0.2473 | 0.2443 | 0.0747 | 0.1529 | 0.3933 | 0.3578 | 0.1041 |
| Block 6 | 0.1609 | 0.0585 | 0.3401 | 0.4526 | 0.1552 | 0.3235 | 0.3300 | 0.5100 | 0.2096 |
| **Block 9** | **0.2163** | **0.0732** | **0.3575** | **0.6115** | **0.3448** | **0.5647** | 0.3667 | 0.5367 | **0.2256** |
| Block 12 | 0.1611 | 0.0499 | 0.3043 | 0.4833 | 0.2414 | 0.4529 | **0.2867** | 0.4272 | 0.1669 |
| Full MVR 3/6/9/12 | 0.1704 | 0.0436 | 0.3509 | 0.5421 | 0.2816 | 0.4471 | 0.4017 | **0.5527** | 0.2163 |

Block 9 was strongest for every ranked detection metric, operating recall,
R20/R40 and post-NMS high-IoU coverage while meeting the val FP budget. Full MVR
retained slightly more raw IoU>=0.75 candidates, but block 9 ranked and retained
more useful detections after NMS. At the operating point, 360 GT were found by
both, 98 only by block 9 and 46 only by Full MVR. The single RGB COCO-small GT
does not support a meaningful small-object conclusion; block 9 was strongest on
the medium and large groups.

## Thermal val600

| Representation | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image | Raw IoU75 | Post-NMS IoU75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Block 3 | 0.3112 | 0.0939 | 0.4388 | 0.7917 | 0.8263 | 0.8680 | **0.2717** | 0.6267 | 0.3067 |
| Block 6 | 0.3583 | 0.1669 | 0.4762 | 0.9400 | 0.9765 | **0.9934** | 0.8567 | 0.6983 | 0.3833 |
| **Block 9** | **0.3737** | **0.1899** | **0.4965** | 0.9433 | 0.9765 | 0.9901 | 0.4783 | **0.7283** | **0.4383** |
| Block 12 | 0.2810 | 0.1223 | 0.3915 | 0.8333 | 0.8357 | 0.9406 | 0.4150 | 0.5567 | 0.2833 |
| Full MVR 3/6/9/12 | 0.3584 | 0.1436 | 0.4857 | **0.9533** | **0.9859** | 0.9901 | 0.4817 | 0.7233 | 0.3850 |

Block 9 again provided the strongest AP, AP75, AR and high-IoU coverage, but its
calibration-selected threshold transferred to 0.478 FP/image on val600. Full MVR
had the highest recall and R20, with a similar 0.482 FP/image overshoot. Block 12
was the strongest budget-compliant arm at 0.415 FP/image, but its AP/AP75 and
recall were substantially lower. The result is therefore evidence about feature
utility and calibration transfer, not a budget-compliant replacement for the
canonical thermal model. Block 9 and Full MVR shared 555 detections; block 9 had
11 unique and Full MVR 17 unique GT.

## Feature diagnostics

Diagnostics sampled 100 evenly spaced validation images per modality. Block 9
had the highest mean channel variance in RGB (0.001388) and thermal (0.001299).
Person-to-background-proxy centroid L2 distance increased from block 3 to block
9: 0.1532 to 0.3234 in RGB and 0.4086 to 0.5927 in thermal. Block 12 retained a
similar RGB centroid distance but fell to 0.4558 in thermal. Same-patch cosine
between blocks 9 and 12 was only 0.2845 RGB and 0.3144 thermal, confirming that
the representations are not redundant despite their shared patch grid.

These are descriptive diagnostics. “Background proxy” means a patch center
outside annotated person boxes; it is not a verified vegetation label. PCA and
prediction galleries are genuine local artifacts under
`/Users/canberk/Desktop/LogXY/outputs/phase16a13_feature_representation_20261204/`.

## Compute and tracking

RGB training took 629–908 seconds per arm; thermal adaptation took 53–111
seconds. Cached-head latency was 9.30–14.15 ms/image. These timings exclude the
frozen DINOv3 backbone and are not end-to-end deployment latency. RGB training
used about 1.08–1.10 GiB peak MPS; thermal single-layer arms used about 0.15 GiB,
while Full MVR retained the larger multi-layer footprint.

Online W&B was verified before execution. The aggregate run is
[`jwksl265`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/jwksl265),
with native tables/charts for RGB, thermal, visibility, localization, feature
separation and redundancy. No datasets, images, annotations, predictions,
caches or checkpoints were uploaded.

## Interpretation and limitations

1. Intermediate block 9 carries the most useful standalone representation for
   this bounded FCOS head in both modalities.
2. Full MVR's multi-scale context provides complementary detections and slightly
   higher raw candidate coverage, but its learned readout did not convert that
   advantage into stronger RGB ranking in this train400 setting.
3. Thermal block 9 improves ranked localization but does not satisfy the locked
   val FP budget after calibration transfer; block 12 is the only strong
   budget-compliant single-layer alternative.
4. The experiment is single-seed and bounded. RGB uses train400 rather than the
   canonical train5000 comparison, and thermal uses two adaptation epochs.
5. No holdout1200, protected thermal test, pairwise fusion or learnable weighting
   result is claimed.

## Reproducibility

The configuration is in
`configs/phase16a13_feature_representation_ablation_2026-12-04.json`; normalized
metrics are in the benchmark JSON/CSV. Local checkpoints, predictions, logs,
PCA maps and galleries remain under the Phase 16A.13 output directory. The
training CLI now accepts explicit cached MVR layers and a matched aggregate
channel budget while preserving the historical 3/6/9/12 defaults.

## Validation

- Maintained repository suite: **637 passed, 3 skipped**.
- Python compilation, benchmark JSON/CSV consistency, registry parsing,
  checkpoint hashes, whitespace and credential scans passed.
- The refreshed local W&B workbook contains 281 catalogued runs, 283 normalized
  benchmark rows and the Phase 16A.13 comparison sheet. Artifact Tool rendering
  passed and the workbook formula-error scan returned zero matches. The workbook
  is stored at
  `/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261204T195205Z/wandb_benchmark_comparisons.xlsx`.
