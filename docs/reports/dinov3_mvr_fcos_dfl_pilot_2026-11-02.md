# Frozen Full-MVR FCOS pure-DFL pilot

Date: 2026-11-02
Status: **COMPLETED — NO-GO**

## Controlled experiment

The historical shared Frozen Full-MVR FCOS was compared with a minimal pure
Distribution Focal Loss (DFL) variant using 33 support points (`0..32` stride
units). Both arms started from the same 20-epoch Full-MVR checkpoint, reset
their regression predictors with seed `20293044`, used the same train5000
manifest, cached features, sample order, AdamW settings, seed `20261012`, and
two-epoch budget. Classification, geometric centerness, all-cell assignment,
MVR, preprocessing, scoring, top-300 and NMS were unchanged.

The DFL coefficient was fixed from the same 64 training-only samples. Initial
box-predictor gradient norms were 0.79085 (Smooth L1) and 1.12634 (DFL), giving
a DFL coefficient of 1.40428. No validation data influenced this coefficient.
The maximum observed target was 30.461; no target was clipped or out of range.

## Val600 results

COCO metrics use all saved canonical predictions. Operating thresholds were
selected independently on calibration200. The nominal 0.425 calibration
operating point overshot the budget on val600 for both arms and is reported
without retrospective threshold adjustment.

| Metric | Smooth L1 reset control | DFL `reg_max=32` | Delta |
|---|---:|---:|---:|
| AP | 0.3527 | 0.3386 | -0.0141 |
| AP50 | 0.7976 | 0.7833 | -0.0143 |
| AP75 | 0.2724 | 0.2269 | **-0.0455** |
| AR@100 | 0.4830 | 0.4790 | -0.0040 |
| Post-NMS IoU>=0.75 coverage | 341/749 (45.53%) | 315/749 (42.06%) | **-3.47 pp** |
| Raw-grid IoU>=0.75 coverage | 538/749 (71.83%) | 544/749 (72.63%) | +0.80 pp |
| Score/best-GT-IoU Spearman | 0.1887 | 0.2360 | +0.0474 |
| Pre-NMS top-300 score/IoU Spearman | 0.4205 | 0.3729 | -0.0476 |
| Head latency | 11.31 ms/image | 14.49 ms/image | +28.1% |

At the calibration-0.425 choices, Smooth L1 used threshold 0.58 and DFL used
0.56. Actual val600 FP/image was 0.440 and 0.505 respectively, so **neither
satisfies the locked <=0.425 requirement**.

| Calibration-0.425 operating point | Smooth L1 | DFL |
|---|---:|---:|
| Recall | 0.8358 | 0.8331 |
| R20 | 0.6149 | 0.6322 |
| R40 | 0.8176 | 0.8059 |
| Precision | 0.7034 | 0.6731 |
| FP/image on val600 | 0.440 | 0.505 |

For context, the separately predeclared calibration-0.35 point transferred
within the hard ceiling for both arms: Smooth L1/DFL FP/image was 0.3783/0.3967,
recall 0.8131/0.8171, R20 0.5862/0.6034 and R40 0.7824/0.7824. This diagnostic
does not compensate for the AP75 and localization regressions.

## Localization diagnostics

Best saved-candidate box geometry became slightly smaller under DFL.

| Diagnostic | Smooth L1 | DFL |
|---|---:|---:|
| Mean best-candidate IoU | 0.7110 | 0.7095 |
| Median width / GT width | 0.9592 | 0.9432 |
| Median height / GT height | 0.9834 | 0.9697 |
| Median area / GT area | 0.9393 | 0.9103 |
| Visibility-20 IoU>=0.75 | 49/174 (28.16%) | 40/174 (22.99%) |
| Visibility-40 IoU>=0.75 | 58/170 (34.12%) | 59/170 (34.71%) |
| Visibility-70 IoU>=0.75 | 104/193 (53.89%) | 92/193 (47.67%) |
| Visibility-100 IoU>=0.75 | 130/212 (61.32%) | 124/212 (58.49%) |

DFL marginally improved raw-grid high-IoU availability, but those candidates
did not survive ranking/NMS as effectively. It therefore did not convert the
small raw localization opportunity into final high-IoU detections.

## Stability and cost

Both runs were finite and completed without MPS OOM. Smooth L1/DFL training
took 798.4/795.9 seconds and peaked at 1.1623/1.1629 GB MPS driver memory. DFL
used 944,230 parameters versus 923,622 for control. However, DFL hit the fixed
gradient clip on 3,565 and 2,970 of 5,000 steps in epochs 1 and 2, versus 35 and
12 for control. Maximum pre-clip norms were 40.87/46.41 for DFL versus
9.53/7.90 for control. This is a material optimization-stability regression.

## Decision

**NO-GO.** DFL fails every primary localization criterion: AP75 fell by
0.0455 instead of improving by at least 0.015, post-NMS IoU>=0.75 coverage fell
3.47 points instead of improving by 2 points, AR@100 regressed by 0.0040, the
calibration-locked DFL point reached 0.505 FP/image, and clipping was pervasive.
Do not scale this pure-DFL configuration or combine it with another change.

## Artifacts

- Implementation: `src/forestpersons/dinov3_dfl.py`
- Trainer: `scripts/train_dinov3_mvr_dfl_pilot.py`
- Evaluation support: `scripts/evaluate_mvr_sampling_experiment.py`
- Diagnostics: `scripts/analyze_mvr_dfl_pilot.py`
- Tests: `tests/test_mvr_fcos_dfl.py`
- Checkpoints: `outputs/dinov3_mvr/dfl_pilot/train5000_*_rerun1/`
- Evaluation: `outputs/dinov3_mvr/dfl_pilot/evaluation_calibration200_val600_seed20261012_rerun2/`
- Per-GT diagnostics: `outputs/dinov3_mvr/dfl_pilot/localization_diagnostics_val600_seed20261012_rerun1/`
