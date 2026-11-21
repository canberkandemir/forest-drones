# Phase 16A.1 — ForestPersons Multi-Scale TTA and Prediction Fusion

Date: 2026-11-21
Status: completed; inference/evaluation only; no model weights changed

## 1. Objective and scope

This study tests deterministic single-image test-time augmentation on
ForestPersons RGB. It is not temporal or genuine multi-view fusion. Frozen
DINOv3 Full-MVR FCOS, LoRA Full-MVR FCOS and YOLO11s use their unchanged RGB
checkpoints. Calibration200 alone selects fusion parameters and confidence
thresholds; val600 is evaluated with those settings once.

The evaluated configurations are: A canonical single scale, B 0.75x, C 1.25x,
D 1.00x plus horizontal flip, E three-scale hard NMS, F three-scale plus flip
hard NMS, G three-scale WBF and H three-scale linear Soft-NMS. WBF averages
confidence instead of summing repeated views and uses confidence-weighted box
coordinates. All boxes are mapped to the original image frame before fusion.

## 2. Existing work and non-duplication

- The earlier short-side-1008 pilot trained a separate head; it was not TTA.
- The tiled-inference study changed image crops and was not scale/flip TTA.
- Linear Soft-NMS was previously tested only on canonical single-scale raw
  candidates. Phase 16A.1 tests it only after multi-scale aggregation.
- Historical equal/selective/learned fusion combined different predictions or
  views and does not answer deterministic same-image augmentation.
- Phase 16A temporal persistence is unrelated and was not repeated.

No training, checkpoint modification, holdout1200 access or test-set parameter
selection occurred.

## 3. Data and provenance

| Item | Value |
|---|---|
| Calibration | calibration200, 200 images, manifest SHA `6de112fb...091e` |
| Evaluation | val600, 600 images, 749 GT, manifest SHA `06a6d72d...5ed4` |
| Frozen checkpoint | SHA `6843d1d5...6796` |
| LoRA checkpoint | SHA `67cca34f...7400` |
| YOLO11s checkpoint | SHA `cf30fae2...f896` |
| Matching | one-to-one IoU 0.50 for operating metrics |
| Ranking metrics | local COCO-style AP@[.50:.95], AP50, AP75, AR@100 |
| Budget | calibration target 0.425 FP/image; val600 transfer reported unchanged |

Calibration200 and val600 have no image overlap. They are not verified
scene-disjoint and val600 has been repeatedly used for development; conclusions
are bounded development evidence.

## 4. Preprocessing and parameter selection

DINO uses patch-compatible short sides 512/672/832, corresponding closely to
0.75x/1.00x/1.25x around the canonical 672 pixels. Aspect ratio is preserved
and each final dimension is rounded by the established patch-grid resize.
YOLO uses its native 480/640/800 letterbox sizes. Horizontal flips are inverted
with `x1 = width - 1 - x2` and `x2 = width - 1 - x1`, then clipped.

Hard-NMS and Soft-NMS IoU candidates are 0.45/0.50/0.55; WBF candidates are
0.45/0.55/0.65. For each configuration, calibration selects the point with
maximum recall at no more than 0.425 FP/image, then R20+R40, AP75, precision and
lower FP/image. No val600 retuning is performed. AP remains threshold-
independent after the selected fusion operation.

## 5. Frozen Full-MVR results

| Config | AP | AP50 | AP75 | AR100 | Precision | Recall | R20 | R40 | FP/img | ms/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A baseline | 0.3533 | 0.8082 | 0.2362 | 0.4846 | 0.6861 | 0.8638 | 0.6667 | 0.8412 | 0.4933 | 478.1 |
| B 0.75x | 0.3435 | 0.7904 | 0.2338 | 0.4531 | 0.6928 | 0.8251 | 0.6379 | 0.7647 | 0.4567 | 181.6 |
| C 1.25x | 0.2599 | 0.7308 | 0.1136 | 0.4065 | 0.6865 | 0.7864 | 0.5977 | 0.7294 | 0.4483 | 1072.1 |
| D 1.00x+flip | 0.3514 | 0.8096 | 0.2132 | 0.4858 | 0.6952 | 0.8678 | 0.6782 | 0.8647 | 0.4750 | 956.6 |
| E multiscale | 0.3275 | 0.7752 | 0.1958 | 0.4853 | 0.6810 | 0.8264 | 0.6379 | 0.7941 | 0.4833 | 1731.9 |
| F multiscale+flip | 0.3285 | 0.8073 | 0.1759 | 0.4660 | 0.7166 | 0.8371 | 0.6724 | 0.8000 | **0.4133** | 3443.5 |
| G multiscale WBF | **0.3850** | **0.8354** | **0.3150** | 0.5140 | 0.6729 | **0.8705** | **0.6954** | **0.8471** | 0.5283 | 1742.1 |
| H multiscale Soft-NMS | 0.3288 | 0.7756 | 0.1983 | **0.5386** | 0.6810 | 0.8264 | 0.6379 | 0.7941 | 0.4833 | 1744.0 |

WBF improves AP by 0.0317, AP75 by 0.0788 and matched median IoU from 0.7460
to 0.7612, but its calibration-locked threshold transfers to 0.5283 FP/image.
It recovers 23 and loses 18 baseline matches. Configuration F is the only
Frozen TTA row within the val budget, but loses AP, AP75 and 20 net matches.

## 6. LoRA Full-MVR results

| Config | AP | AP50 | AP75 | AR100 | Precision | Recall | R20 | R40 | FP/img | ms/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A baseline | 0.3652 | 0.8144 | 0.2722 | 0.4873 | 0.6855 | 0.8732 | 0.7011 | 0.8471 | 0.5000 | 489.2 |
| B 0.75x | 0.3401 | 0.7886 | 0.2471 | 0.4466 | 0.6754 | 0.8224 | 0.6379 | 0.7588 | 0.4933 | 191.8 |
| C 1.25x | 0.2727 | 0.7576 | 0.1292 | 0.4138 | 0.6806 | 0.8051 | 0.6264 | 0.7706 | 0.4717 | 1064.1 |
| D 1.00x+flip | 0.3602 | 0.8072 | 0.2423 | 0.4885 | 0.7119 | 0.8478 | 0.6552 | 0.8471 | 0.4283 | 969.0 |
| E multiscale | 0.3449 | 0.7880 | 0.2345 | 0.4940 | 0.6573 | 0.8478 | 0.6839 | 0.8294 | 0.5517 | 1745.1 |
| F multiscale+flip | 0.3380 | 0.8022 | 0.2077 | 0.4728 | 0.7054 | 0.8438 | 0.6782 | 0.8294 | 0.4400 | 3499.5 |
| G multiscale WBF | **0.3898** | **0.8432** | **0.3025** | 0.5084 | 0.6636 | **0.8745** | **0.7011** | **0.8588** | 0.5533 | 1756.0 |
| H multiscale Soft-NMS | 0.3459 | 0.7884 | 0.2361 | **0.5386** | 0.6573 | 0.8478 | 0.6839 | 0.8294 | 0.5517 | 1757.9 |

LoRA WBF improves AP/AP75 by 0.0246/0.0303 and matched median IoU from 0.7524
to 0.7583. It recovers 23 and loses 22 matches, leaves R20 unchanged and
improves R40 by 0.0117, but transfers to 0.5533 FP/image. No LoRA TTA row meets
the strict val600 FP ceiling; D is closest at 0.4283 and has lower AP, AP75,
recall and R20.

## 7. YOLO11s reference results

| Config | AP | AP50 | AP75 | AR100 | Precision | Recall | R20 | R40 | FP/img | ms/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A baseline | 0.5546 | 0.8932 | 0.5751 | 0.6323 | 0.7368 | 0.9119 | 0.7989 | 0.8824 | 0.4067 | 30.4 |
| B 0.75x | 0.5434 | 0.8927 | 0.5606 | 0.6154 | 0.7212 | 0.9012 | 0.7931 | 0.8824 | 0.4350 | 26.9 |
| C 1.25x | 0.5561 | 0.8998 | 0.5753 | 0.6390 | 0.7224 | 0.9172 | 0.8046 | 0.9059 | 0.4400 | 30.2 |
| D 1.00x+flip | 0.5672 | 0.9014 | 0.5969 | 0.6505 | 0.7212 | 0.9186 | 0.8046 | 0.9000 | 0.4433 | 61.9 |
| E multiscale | 0.5645 | 0.9059 | 0.5875 | 0.6446 | 0.7112 | 0.9239 | 0.8161 | 0.9059 | 0.4683 | 87.4 |
| F multiscale+flip | 0.5777 | 0.9127 | 0.6159 | 0.6697 | 0.7306 | **0.9306** | **0.8218** | 0.9118 | 0.4283 | 178.5 |
| G multiscale WBF | 0.5815 | **0.9160** | 0.6039 | 0.6601 | **0.7342** | 0.9292 | **0.8218** | **0.9235** | **0.4200** | 87.6 |
| H multiscale Soft-NMS | **0.5844** | 0.9061 | **0.6273** | **0.7101** | 0.7001 | 0.9226 | 0.8046 | 0.9118 | 0.4933 | 87.8 |

WBF is the only YOLO TTA row that improves every primary ranking/recall metric
and remains at or below 0.425 FP/image. Relative to baseline, AP/AP75/AR100
increase by 0.0269/0.0288/0.0278, recall by 0.0173, R20 by 0.0229 and R40 by
0.0411. It recovers 19 and loses 6 baseline matches. Soft-NMS produces the
largest AP75 and AR gain but transfers to 0.4933 FP/image.

## 8. Visibility, size and localization analysis

At their operating points, scale-1.00 detections matched a detection from the
0.75x/1.25x views 81.0%/80.5% for Frozen, 82.0%/81.2% for LoRA and
88.3%/88.7% for YOLO. DINO predictions are therefore less stable across scale.

Val600 contains only one COCO-small GT, so small-object recall is unsupported.
For the 210 medium GT, baseline to WBF recall changes 0.7571→0.7714 Frozen,
0.7857→0.7667 LoRA and 0.8857→0.9048 YOLO. Large-object recall changes
0.9071→0.9108, 0.9089→0.9182 and 0.9238→0.9405 respectively.

Frozen/LoRA WBF improves IoU distribution and AP75 by averaging cross-scale
coordinates, but the confidence calibration does not isolate these boxes at the
required false-positive rate. Horizontal flips alone recover some baseline
matches but also lose others; they do not create a consistent DINO ranking gain.

## 9. Cost and memory

| Model | Baseline | WBF | WBF multiplier | Six-view | Observed peak MPS driver memory |
|---|---:|---:|---:|---:|---:|
| Frozen | 478.1 ms | 1742.1 ms | 3.64x | 3443.5 ms | 6.79 GiB |
| LoRA | 489.2 ms | 1756.0 ms | 3.59x | 3499.5 ms | 6.81 GiB |
| YOLO11s | 30.4 ms | 87.6 ms | 2.88x | 178.5 ms | 1.19 GiB |

The DINO peak is process-level MPS driver allocation after sequential scale
passes and includes allocator caching; it is not a per-pass active-tensor
measurement. Fusion itself is CPU-side and small relative to backbone cost.

## 10. W&B and tests

Online runs in group `phase16a1_forestpersons_multiscale_tta`:

- smoke: `b2h9mgxk`
- Frozen: `smdpkub1`
- LoRA: `zgldg88c`
- YOLO11s: `hn4hxpc1`

W&B synced scalar/configuration metadata only: zero images, datasets,
predictions, checkpoints or artifacts. Focused tests cover patch-grid sizes,
scale/flip coordinate inversion, clipping, hard/Soft-NMS, WBF, duplicate-source
handling and evaluation compatibility. The focused selection passed 26 tests;
the maintained suite passed 535 tests with 3 skips.

## 11. Conclusions and limitations

Multi-scale WBF is a genuine DINO localization improvement in threshold-
independent AP/AP75 and matched IoU, but calibration transfer leaves both DINO
arms above the false-positive requirement. The only budget-compliant Frozen
TTA configuration regresses overall quality, and no LoRA TTA row is strictly
budget compliant. These DINO results do not justify replacing the canonical
single-scale operating pipeline.

For YOLO11s, three-scale WBF provides a bounded, calibration-locked improvement
while meeting 0.420 FP/image, at about 2.9x latency. It is a useful high-cost
reference rather than a change to the DINO architecture.

Limitations are single-run deterministic TTA, repeatedly inspected val600,
absence of scene-disjoint calibration/evaluation, only one small GT, and
process-level rather than per-configuration peak memory. No holdout or test set
was accessed, and no temporal/multi-view claim is made.
