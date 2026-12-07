# Phase 16A.14 — Uncertainty Estimation

**Date:** 2026-12-07
**Status:** completed saved-prediction study; no training or checkpoint changes

## Scope and provenance

The study reused Phase 16A.1 RGB and Phase 16A.2 thermal per-view predictions
for canonical, 0.75x, 1.25x and horizontal-flip views. It evaluated Frozen
Full-MVR FCOS, LoRA Full-MVR FCOS and YOLO11s on RGB calibration200/val600 and
thermal calibration100/val600. All filtering cutoffs were selected on the
corresponding calibration split; no holdout1200, test1376, POP test or protected
ForestBelongings labels were accessed.

Historical confidence calibration, learned quality scores, anomaly methods,
ForestBelongings filters, TTA fusion and domain adaptation were audited but not
repeated. Saved predictions support confidence, TTA score disagreement, TTA
box disagreement and Frozen–LoRA disagreement. They do not retain separate
classification and centerness logits, so method B is blocked. No verified
training-reference cache in the identical detection feature space supports
method F without new feature extraction, so feature-distance uncertainty was
not executed. The unweighted combined score failed its predeclared calibration
AURC gate for all six models and is reported as unsuccessful, not deployable.

## Definitions

View association uses the best box with IoU >=0.50 in the common original-image
frame. Missing views contribute score zero and IoU zero. False-positive error
means a prediction is not a one-to-one IoU>=0.50 TP. An unmatched prediction
that still overlaps a GT at IoU>=0.50 is a duplicate and is counted separately.
Localization error means a one-to-one IoU>=0.50 match whose IoU is below 0.75.
Detection coverage is the fraction of original operating-point predictions
retained. AURC is FP risk integrated over low-to-high uncertainty retention.
These are empirical disagreement scores, not calibrated Bayesian uncertainty.

## Calibration-locked operating results

| Model | Method | AP | AP75 | Recall | R20 | R40 | FP/img | FP removed | TP lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB Frozen | baseline | .3429 | .2330 | .8638 | .6667 | .8412 | .4933 | 0 | 0 |
| RGB Frozen | confidence | .3386 | .2330 | .8491 | .6207 | .8353 | **.4050** | 53 | 11 |
| RGB Frozen | TTA box | .3354 | .2334 | .8398 | .6149 | .8059 | **.4167** | 46 | 18 |
| RGB LoRA | baseline | .3576 | .2720 | .8732 | .7011 | .8471 | .5000 | 0 | 0 |
| RGB LoRA | confidence | .3553 | .2685 | .8665 | .6839 | .8412 | .4417 | 35 | 5 |
| RGB LoRA | TTA box | .3516 | .2694 | .8478 | .6552 | .8176 | .4317 | 41 | 19 |
| RGB YOLO11s | baseline | .5437 | .5677 | .9119 | .7989 | .8824 | **.4067** | 0 | 0 |
| RGB YOLO11s | TTA box | .5438 | .5679 | .9119 | .7989 | .8824 | **.3617** | 27 | 0 |
| Thermal Frozen | baseline | .5421 | .5622 | .9967 | 1.000 | 1.000 | **.2383** | 0 | 0 |
| Thermal Frozen | confidence | .5421 | .5622 | .9917 | 1.000 | 1.000 | **.2050** | 20 | 3 |
| Thermal LoRA | baseline | .5769 | .6095 | .9983 | 1.000 | 1.000 | **.3650** | 0 | 0 |
| Thermal LoRA | confidence | .5769 | .6095 | .9983 | 1.000 | 1.000 | **.2817** | 50 | 0 |
| Thermal YOLO11s | baseline | .6235 | .7775 | .9750 | .9812 | .9901 | .7550 | 0 | 0 |
| Thermal YOLO11s | confidence | .6235 | .7775 | .9733 | .9765 | .9901 | .6667 | 53 | 1 |

Calibration transfer failed to bring RGB LoRA or thermal YOLO below 0.425
FP/image. Confidence filtering was the strongest overall FP-error ranking
signal. TTA box filtering was useful for RGB YOLO (27 FP removed with no TP
loss), but did not improve DINO operating trade-offs over confidence.

## Error identification and risk–coverage

| Model | Confidence FP AUROC | TTA-box FP AUROC | Confidence loc AUROC | TTA-box loc AUROC | Confidence AURC |
|---|---:|---:|---:|---:|---:|
| RGB Frozen | .9848 | .9685 | .7013 | **.7080** | .9324 |
| RGB LoRA | .9854 | .9718 | **.7217** | .7168 | .9338 |
| RGB YOLO11s | .9684 | .9523 | .7784 | **.7924** | .3939 |
| Thermal Frozen | .9979 | .9972 | .5508 | **.6054** | .9297 |
| Thermal LoRA | **.9989** | .9960 | .5720 | **.6366** | .9221 |
| Thermal YOLO11s | **.9858** | .9847 | .7123 | **.7405** | .3964 |

TTA score variance was substantially weaker for FP ranking than confidence.
Frozen–LoRA disagreement was also weaker (FP AUROC .8849/.8874 RGB and
.9594/.9550 thermal). TTA box disagreement improved localization-error AUROC
for RGB Frozen, RGB YOLO and all thermal references, but the gains did not
consistently translate to better FP-budget operating points. Combined scores
improved some localization AUROCs but had worse calibration AURC than
confidence, so none passed the combination gate.

## Misses, visibility and size

RGB Frozen/LoRA had 45/47 of 749 GT without any saved canonical IoU>=0.50
candidate; another 92/81 had a candidate but were missed by operating scoring
or one-to-one selection. Thermal Frozen/LoRA had zero proposal-absent GT and
only 5/3 scoring/selection misses. Prediction-level uncertainty cannot recover
proposal-absent people.

Confidence filtering reduced RGB Frozen R20 from .6667 to .6207 and RGB LoRA
R20 from .7011 to .6839, showing that low-visibility TPs are disproportionately
vulnerable to rejection. Thermal R20/R40 remained 1.0 for both DINO arms.
RGB val600 has only one COCO-small GT, so tiny-person conclusions are
unsupported. Thermal val600 has 84 COCO-small GT: confidence-filtered small
recall was .9524 Frozen, .9881 LoRA and .9643 YOLO. These size bins are COCO
area bins, not the RGBTDronePerson <16-pixel definition.

## Corruption and cost

Phase 16A.12 saved predictions supplied 30 clean/corrupted conditions. Mean
retained confidence uncertainty had only weak pooled Pearson correlation with
AP loss (r=.2931). It rose clearly for RGB YOLO sensor noise/haze, including
haze uncertainty .4588 versus clean .3940 with AP loss .0889, but failed as a
universal shift indicator: thermal YOLO uncertainty decreased under several
degrading corruptions. Confidence still ranked candidate FP errors strongly.
Synthetic corruptions therefore do not establish an operational shift alarm.

Confidence filtering adds only linear CPU scoring. TTA disagreement requires
the additional 0.75x, 1.25x and flip passes already measured in Phases 16A.1
and 16A.2; dual-model disagreement requires a second checkpoint inference.
Their modest operating gains do not justify those 3–4x or 2x inference costs
for the canonical pipeline.

## W&B, local evidence and limitations

Accepted online runs after tie-safe metric recomputation: primary `ac37ued2`,
corruption `lsxlv1vs`, and aggregate `s2p8qujj`. The aggregate run contains nine native tables and nine native
charts. Only aggregate scalar/table evidence was synced; local galleries and
raw predictions were not uploaded. Galleries are under
`/Users/canberk/Desktop/LogXY/outputs/phase16a14_uncertainty_estimation_20261207_tiefixed/models/`.
The final cumulative export at
`/Users/canberk/Desktop/LogXY/experiment_tracking/exports/exports/20261207T184430Z/`
contains 290 authenticated W&B runs, 305 normalized benchmark rows, zero
metric discrepancies, and a verified 22-sheet workbook with a dedicated
`Uncertainty` sheet. All 22 sheets rendered successfully and the formula-error
scan returned zero matches.
The prior Phase 16A.13 export remains unchanged.

Limitations are post-NMS saved candidate pools, non-pristine development
val600, correlated thermal sequences, no bootstrap claim across independent
scenes, uncalibrated disagreement values, and absent raw cls/centerness and
eligible feature-distance inputs. The canonical architecture and every
historical checkpoint remain unchanged.

## Validation

The focused uncertainty tests passed (4/4), including tie-safe aggregate
ranking behavior. The maintained repository suite passed with 641 tests and
3 skips. Python compilation, JSON parsing, CSV/registry column consistency,
`git diff --check`, workbook rendering, and the workbook formula-error scan
also passed. Unscoped root-level pytest collection remains unsuitable because
it includes preserved external DEIMv2 tests and legacy YOLO demos whose
optional `tensorboard`/`ultralytics` dependencies are not installed in the
DINOv3 environment; these are outside the maintained `tests/` suite.
