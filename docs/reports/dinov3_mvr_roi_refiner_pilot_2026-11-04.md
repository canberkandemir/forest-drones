# Frozen Full-MVR FCOS RoI box-refinement pilot

Date: 2026-11-04
Status: **COMPLETED — NO-GO**

## Scope and implementation

This bounded pilot reused the October 14 RoI implementation and connected it
to the trained Frozen Full-MVR FCOS detector. DINOv3, the Full-MVR readout and
FCOS were frozen. The only trainable component was the existing 99,269-
parameter 3x3 RoIAlign regression/quality head. Inference retained the original
FCOS score and applied only the predicted box delta before final NMS; the RoI
quality output was not used for ranking.

The approved storage cleanup had removed the regenerable MVR feature caches.
To avoid creating new caches, the pilot extracted frozen Full-MVR features
on-the-fly. The training set was a deterministic 400-image prefix of the
authoritative train5000 manifest, not a new dataset. It used two epochs, seed
20261104, short side 672, AdamW at 3e-4, 1,000 pre-NMS proposals and 128 sampled
proposals per image. Proposal matching used positive IoU >=0.50 and negative
IoU <0.30. Historical checkpoints and outputs were not modified.

Focused historical RoI tests passed (7/7), both new scripts compiled, and a
two-image MPS forward/backward/optimizer smoke test had finite losses and
gradients. The smoke test used 1.64 GiB peak MPS driver memory.

## Training

Training completed without non-finite loss, missing-positive images or MPS
failure.

| Item | Result |
|---|---:|
| Epochs / images per epoch | 2 / 400 |
| Optimizer steps | 800 |
| Positive / negative proposals per epoch | 9,623 / 41,577 |
| Epoch 1 total / box loss | 0.6260 / 0.5339 |
| Epoch 2 total / box loss | 0.4720 / 0.4279 |
| Total training time | 765.9 s |
| Peak MPS driver memory | 2.44 GB |

Checkpoint:
`outputs/dinov3_mvr/roi_refiner/full_mvr_train400_e2_seed20261104/roi_refiner.pt`.

## Calibration and val600 results

Operating thresholds were selected only on calibration200 at the requested
0.425 FP/image budget: baseline 0.575 (0.425 FP/image) and refined 0.545
(0.420 FP/image). They were then locked for val600. No val600 threshold was
selected retrospectively.

Threshold-free AP/AR and locked operating-point results are:

| Metric | Frozen Full-MVR FCOS | + RoI refinement | Delta |
|---|---:|---:|---:|
| AP | 0.3327 | 0.3567 | +0.0240 |
| AP50 | 0.7865 | 0.8098 | +0.0233 |
| AP75 | 0.2058 | 0.2408 | **+0.0350** |
| AR@100 | 0.4648 | 0.4726 | +0.0079 |
| Recall | 0.8371 | 0.8558 | +0.0187 |
| R20 | 0.6264 | 0.6724 | +0.0460 |
| R40 | 0.8118 | 0.8235 | +0.0118 |
| R70 | 0.9119 | 0.9275 | +0.0155 |
| R100 | 0.9623 | 0.9670 | +0.0047 |
| FP/image | 0.490 | 0.505 | **+0.015** |
| Post-NMS IoU>=0.75 coverage | 303/749 (40.45%) | 315/749 (42.06%) | +1.60 pp |
| Raw IoU>=0.75 coverage | 470/749 (62.75%) | 514/749 (68.62%) | +5.87 pp |

At the locked operating points the refiner recovered 22 GT instances and lost
8, for a net gain of 14. AP/ranking changes come from coordinate changes and
the resulting NMS overlap changes; the confidence values themselves are the
original FCOS scores.

The calibration-selected FP rates did not transfer to val600: both arms
exceeded 0.425, and refinement increased actual FP/image from 0.490 to 0.505.
The result therefore cannot be presented as an operational-budget gain.

## Localization diagnostics

The refiner improved best-candidate IoU by more than 0.01 for 326 GT and
worsened it by more than 0.01 for 323; 100 were effectively unchanged. Mean
IoU changed by only +0.0043. Mean normalized center error worsened from 0.0690
to 0.0726, while absolute log width and height ratio errors improved from
0.1793/0.1331 to 0.1645/0.1264. This indicates that the head mainly corrected
scale, not center position.

The effect was uneven. Visibility-20 mean IoU decreased by 0.0045 despite its
operating-point recall gain, and its post-NMS IoU>=0.75 count rose only 44 to
45. Large-object IoU75 coverage improved 234 to 257, but medium-object
coverage fell 69 to 58 and mean IoU fell by 0.0172. The gain is therefore not
a robust correction of the small/heavily occluded localization bottleneck.

Evaluation of both modes together took 1,850.5 s for 600 images (3.084 s per
image including frozen feature extraction) and peaked at 1.96 GB MPS driver
memory. This run did not isolate microsecond-level RoI-head overhead.

## Decision

**NO-GO.** AP75 improved materially, but the predeclared acceptance conditions
were not jointly met: FP/image exceeded 0.425, post-NMS IoU>=0.75 coverage rose
only 1.60 percentage points, center error worsened, and visibility-20/medium-
object localization was not robustly improved. Because the development gate
failed, holdout1200 and scene-disjoint216 were intentionally left untouched.
No longer run or architecture change is justified from this pilot.

## Reproduction

```bash
cd "/Users/canberk/Documents/LogXY Project"
export PYTHONPATH=src
PY=/Users/canberk/Desktop/LogXY/.venv-dinov3/bin/python

$PY scripts/train_dinov3_mvr_roi_refiner.py --device mps
$PY scripts/evaluate_dinov3_mvr_roi_refiner.py calibrate --device mps
$PY scripts/evaluate_dinov3_mvr_roi_refiner.py evaluate --device mps
```

Machine-readable outputs are under
`outputs/dinov3_mvr/roi_refiner/full_mvr_train400_e2_seed20261104/`.
