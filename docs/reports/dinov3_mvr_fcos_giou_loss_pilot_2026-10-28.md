# Frozen Full-MVR FCOS Pure-GIoU Pilot

Date: 2026-10-28
Status: completed, **NO-GO for 20 epochs**

## Question

Does replacing the historical
`SmoothL1(log1p(softplus(raw_ltrb)), log1p(target_ltrb))` loss with pure GIoU
improve high-IoU localization in the original shared Frozen Full-MVR FCOS head?

## Controlled protocol

- Both arms start from the same completed 20-epoch Frozen Full-MVR checkpoint
  (SHA-256 `6c12d9b4...e3b6d9`).
- Same train5000 manifest/caches, seed 20261012, deterministic order, shared
  architecture, AdamW LR 3e-4, weight decay 1e-4, clipping 5.0, focal and
  centerness losses, and two additional epochs (10,000 optimizer steps).
- The SmoothL1 control is the verified, already-completed shared continuation
  from the decoupled-head pilot; it was not rerun.
- The experimental arm uses mean positive-location `1 - GIoU` only. The
  coefficient was fixed before training by matching the final FCOS box
  predictor's gradient norm on the first 64 samples of deterministic epoch-1
  train order. SmoothL1/GIoU norms were 0.061436/0.293170, resolving the GIoU
  coefficient to 0.419115 from the baseline coefficient 2.0.
- Thresholds were selected independently per model on calibration200 and then
  applied unchanged to val600. The additional strict matched-FP table is a
  val600-selected diagnostic and is not an independent operating point.
- Decoding remained confidence floor 0.001, top-300, NMS IoU 0.50; matching is
  one-to-one at IoU 0.50.

## Training stability and cost

| Arm | Runtime | Peak MPS memory | Epoch-2 raw box loss | Epoch-2 weighted box |
|---|---:|---:|---:|---:|
| SmoothL1 control | 822.7 s | 1.099 GiB | 0.01427 | 0.02854 |
| Pure GIoU | 878.9 s | 1.107 GiB | 0.16881 | 0.07075 |

Both runs had 50,525 positive cells, seven center fallbacks, 121 multi-GT
overwrites per epoch, finite losses, and identical data exposure. GIoU cost
6.8% more training time. Initial predictor gradients were matched, but the
epoch-average weighted GIoU term remained numerically larger; it was not
retuned after observing training.

## Val600 COCO and localization metrics

| Model | AP | AP50 | AP75 | AR@100 | IoU>=0.50 | IoU>=0.75 | score-IoU rho | ms/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmoothL1 | 0.3427 | 0.7842 | 0.2254 | 0.4810 | 702 | 316 | 0.1960 | 14.88 |
| Pure GIoU | 0.3487 | 0.7942 | 0.2386 | 0.4822 | 699 | 322 | 0.1923 | 14.28 |
| Delta | +0.0061 | +0.0101 | +0.0132 | +0.0012 | -3 | +6 | -0.0037 | -0.60 |

The apparent latency difference is small single-run measurement noise; model
architecture and parameter count are unchanged.

Median absolute log width error improved 0.1277 to 0.1202, but height error
worsened 0.0920 to 0.0939 and median center error worsened 0.0569 to 0.0584 GT
diagonals. Candidates outside the 0.75-1.33 width/height band increased from
162 to 164. Strict IoU<0.50 errors increased from 47 to 50; scale-dominant plus
mixed errors were 44 for both. Pure GIoU therefore did not broadly correct the
measured box-scale bottleneck.

## Calibration-locked operating point

| Model | Calibration threshold | Recall | Precision | R20 | R40 | R70 | R100 | Actual FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmoothL1 | 0.59 | 0.8251 | 0.7087 | 0.6034 | 0.7941 | 0.9067 | 0.9575 | 0.4233 |
| Pure GIoU | 0.58 | 0.8398 | 0.6935 | 0.6494 | 0.8000 | 0.9223 | 0.9528 | **0.4633** |

The GIoU threshold selected under calibration200's 0.425 budget does **not**
transfer within budget on val600. Its recall gain cannot be claimed at the
required operating constraint.

## Exploratory actual-FP-matched diagnostic

Thresholds in this table are selected from the predefined sweep on val600 only
to understand the tradeoff. They are explicitly test-set-selected.

| Budget | SmoothL1 recall / R20 / R40 / FP | GIoU recall / R20 / R40 / FP |
|---:|---:|---:|
| 0.15 | 0.6822 / 0.4425 / 0.6118 / 0.1400 | 0.6969 / 0.4655 / 0.6176 / 0.1467 |
| 0.25 | 0.7250 / 0.4885 / 0.6529 / 0.2133 | 0.7610 / 0.5517 / 0.6824 / 0.2233 |
| 0.35 | 0.7850 / 0.5517 / 0.7353 / 0.3400 | 0.7984 / 0.5862 / 0.7471 / 0.3200 |
| 0.425 | 0.8251 / 0.6034 / 0.7941 / 0.4233 | 0.8331 / 0.6494 / 0.7824 / 0.4183 |

At the exploratory 0.425 comparison, GIoU gains six net detections (+0.0080
recall) and +0.0460 R20 but loses 0.0118 R40. At the calibration-locked 0.425
settings it has 31 GIoU-only and 20 control-only detected GT, but this comparison
also includes the GIoU FP-budget overshoot.

## Decision

**NO-GO for a 20-epoch pure-GIoU comparison.** The predeclared GO criteria are
not met:

- AP75 gain is +0.0132, below the required +0.015.
- IoU>=0.75 coverage gains only 6/749 (+0.0080), below +0.02.
- AR@100 is preserved, but score-IoU correlation does not improve.
- Calibration-locked GIoU exceeds 0.425 FP/image.
- At exploratory matched FP, R40 falls by 0.0118, beyond the allowed 0.01.
- Aggregate scale-error incidence does not improve.

Pure GIoU has a useful R20 signal, but it does not demonstrate a sufficiently
large or well-calibrated localization improvement to justify 20 epochs. Val600
has also been repeatedly inspected, so any future loss work requires a stronger
mechanistic change and fresh scene-disjoint confirmation.

## Artifacts and validation

- Training: `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/giou_loss_pilot/train5000_giou_cont_e2_seed20261012_20261028/`
- Evaluation: `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/giou_loss_pilot/evaluation_calibration200_val600_20261028/`
- Localization: `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/giou_loss_pilot/localization_analysis_val600_20261028/`
- Focused loss, architecture, evaluation, and diagnostics tests: **35 passed**.
