# DINOv3 Full-MVR FCOS Regression-Loss Audit

Date: 2026-10-28
Status: completed analysis; no training or inference performed

## Scope and evidence

This audit asks whether the current box-regression objective plausibly contributes
to the Full-MVR FCOS model's weak high-IoU localization. It reuses the saved
val600 per-GT diagnostics from the paper-alignment audit (600 images, 749 GT) and
the existing train5000 checkpoint/configuration. The diagnostics are post-top-k
and post-NMS observations; they cannot, by themselves, prove that the loss caused
an error.

Machine-readable outputs are under
`$LOGXY_ARTIFACT_ROOT/outputs/error_analysis/mvr_fcos_regression_loss_audit_20261028/`.

## Verified current objective

| Component | Verified implementation |
|---|---|
| Regression output | `softplus(raw_ltrb)` |
| Regression target | positive-location L/T/R/B distances divided by stride 16 |
| Box loss | `SmoothL1(log1p(pred), log1p(target), beta=0.25)` |
| Reduction | PyTorch mean over all positive L/T/R/B scalars (4N) |
| Weight in total loss | 2.0 |
| Centerness weighting of box loss | none |
| Per-GT balancing | none; a GT contributes once per assigned positive location |
| Total objective | mean focal classification + `2 * box_loss` + positive-only BCE centerness |
| Gradient clipping | global norm 5.0 |

Code references: `scripts/train_dinov3_detector_head.py:125-130` and
`scripts/train_dinov3_mvr_fcos.py:425-444`.

The completed 20-epoch Full-MVR checkpoint used LR 3e-4, weight decay 1e-4,
focal alpha/gamma 0.75/2, and seed 20261012. At epoch 20, the raw box loss was
0.015881 (weighted contribution 0.031761, about 5.08% of the total), while
centerness contributed about 94.82%. Loss shares are not equivalent to gradient
shares, but they show that regression is a small numerical part of the objective.

## Positive assignment and supervision

Targets use stride-16 cell centers, an inside-box constraint, a 1.5-stride center
sampling radius, smallest-area overlap resolution, and a nearest-center fallback.
All 6,431 train5000 GT received supervision. Mean positive locations per GT were
7.10/7.77/8.25/8.29 for visibility 20/40/70/100; fallback counts were 4/1/0/2.
Thus no missing-target bug was found, although heavily occluded GT receive
slightly fewer regression samples. Overlapping GT are not per-GT balanced.

## Existing IoU-family support

- The active MVR trainer exposes no IoU, GIoU, DIoU, or CIoU box-loss option.
- `scripts/train_dinov3_lora_fcos.py` already contains an optional additive GIoU
  term: Smooth L1 plus `lambda_iou * (1 - GIoU)`. It is tested in
  `tests/test_fcos_giou_loss.py`, but is not wired into MVR training.
- No FCOS DIoU or CIoU implementation was found.
- A prior train400 additive-GIoU comparison produced AP +0.0021, AP75 -0.0005,
  AR@100 +0.0028, and R20 +0.0230. It did not improve high-IoU localization, so
  repeating the same additive lambda=1 experiment is not recommended.

## Saved-prediction localization results

### Best post-NMS candidate IoU

| Group | GT | Mean IoU | IoU >= 0.50 | IoU >= 0.75 |
|---|---:|---:|---:|---:|
| All | 749 | 0.7132 | 704 (94.0%) | 323 (43.1%) |
| Visibility 20 | 174 | 0.6481 | 146 (83.9%) | 41 (23.6%) |
| Visibility 40 | 170 | 0.6875 | 159 (93.5%) | 54 (31.8%) |
| Visibility 70 | 193 | 0.7384 | 190 (98.4%) | 102 (52.8%) |
| Visibility 100 | 212 | 0.7644 | 209 (98.6%) | 126 (59.4%) |

Thirty-seven of the 45 IoU-below-0.50 cases (82.2%) are visibility 20/40.

| Project size bin (max side) | GT | Mean IoU | IoU >= 0.50 | IoU >= 0.75 |
|---|---:|---:|---:|---:|
| Small (<96 px) | 120 | 0.6698 | 110 (91.7%) | 35 (29.2%) |
| Medium (96-192 px) | 339 | 0.7285 | 319 (94.1%) | 162 (47.8%) |
| Large (>=192 px) | 290 | 0.7134 | 275 (94.8%) | 126 (43.4%) |

Under fixed descriptive rules (center error above 0.15 GT diagonals; scale error
when width or height ratio is outside 0.75-1.33), the 45 strict localization
failures comprise 22 scale-dominant, 21 mixed center-and-scale, and 2
center-dominant cases. Therefore 43/45 involve box-scale mismatch. These are
descriptive post-processing categories, not causal loss labels.

## Gradient diagnostic

A synthetic autograd check held relative distance error at 25%. Because both
`log1p` and `softplus` compress gradients, the absolute gradient with respect to
the raw prediction is strongly distance-dependent. For 25% overprediction it is
0.1617 at target distance 2 stride units, but only 0.0212 at 32 stride units
(7.6x smaller). Very short distances are also weak (0.0399 at 0.25 units).
This objective therefore emphasizes intermediate side distances and provides
relatively weak correction for large side errors despite equal relative error.

## Finding

The regression loss is a credible contributor to poor AP75: failures are mostly
scale-related, the objective does not directly optimize overlap, and its raw-box
gradient is attenuated for large and very short distances. It is not the only
bottleneck. Stride-16 representation, occlusion ambiguity, ranking/NMS, and the
unequal number of positive cells per GT remain confounders. No coordinate,
decode, or missing-positive implementation bug was confirmed.

## One recommended controlled experiment

Compare the current loss with a **pure positive-location GIoU replacement**:

1. Control: current mean Smooth L1 on log L/T/R/B distances.
2. Experimental: mean `1 - GIoU` on boxes decoded at each positive location;
   remove Smooth L1 rather than adding GIoU to it.
3. Initialize both from the same completed Frozen Full-MVR checkpoint and train
   for two train5000 epochs using identical cached features, ordering, seed,
   optimizer, assignment, architecture, and inference.
4. Before training, use a fixed training-only batch to set the experimental box
   coefficient once so its initial box-head gradient norm matches the control's
   coefficient-2.0 gradient norm. Do not tune this coefficient on calibration or
   validation data. This isolates loss geometry from a trivial loss-scale change.
5. Select thresholds on calibration200 only; evaluate locked val600 identically.

This differs materially from the unsuccessful additive-GIoU train400 test: it
replaces the compressed distance objective and controls initial gradient scale.

Primary decision metrics are AP75, AR@100, IoU>=0.75 candidate coverage, and
R20/R40 at an actual FP/image <=0.425. A **GO** to a 20-epoch comparison requires
at least +0.015 absolute AP75 and +0.02 absolute IoU>=0.75 coverage, no more than
0.003 AR@100 loss, no more than 0.01 R20/R40 loss, and compliance with the actual
FP budget. Otherwise the result is **NO-GO**. The two arms should require roughly
30 minutes total on the observed M4 MPS setup and about 1.2 GiB peak MPS driver
memory; GIoU adds negligible model memory.

Because val600 has been inspected repeatedly, any positive result remains
development evidence and needs confirmation on a fresh scene-disjoint set.

## Validation

Focused regression-audit, GIoU, MVR, and evaluation tests: **25 passed**.

## Follow-up outcome

The recommended two-epoch pure-GIoU experiment was completed. It improved AP75
from 0.2254 to 0.2386 and IoU>=0.75 coverage from 316 to 322, but failed the
predeclared GO criteria: the gains were too small, calibration-locked FP/image
overshot to 0.4633, score-IoU correlation decreased, and aggregate scale-error
incidence did not improve. Decision: **NO-GO for 20 epochs**. See
`docs/reports/dinov3_mvr_fcos_giou_loss_pilot_2026-10-28.md`.
