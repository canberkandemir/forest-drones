# DINOv3 Full-MVR FCOS box-scale calibration pilot

Date: 2026-11-02
Status: **COMPLETED — narrow GO**

## Completed-experiment verification

The prior ranking oracle exactly reproduced 46,586 canonical FCOS predictions and showed that top-k/NMS removes valid candidates, but rank-only oracle ordering recovered only 4/40 known cases at the operational FP budget. Full-MVR class-only, weak-centerness, top-k, NMS-0.60, Soft-NMS and local-consensus post-processing were already evaluated. Local consensus and predicted-IoU centerness improved ranking metrics but exceeded the FP budget on their locked evaluations. The separate train400 IoU-quality branch, RoI rescoring, decoupled towers, stride-8, FPN, 1008 resolution, GIoU/CIoU and central-top4 assignment were previously NO-GO or insufficient.

The existing predicted-IoU-centerness checkpoint was checked first. On calibration200, its locked 0.425 point was worse than its matched geometry control: recall 0.8611 vs 0.8730, R20 0.7541 vs 0.7705, R40 0.7414 vs 0.7931, AP 0.3890 vs 0.3926, with 0.420 vs 0.370 FP/image. Calibration therefore selected the control. Per protocol, the quality checkpoint was not newly evaluated on holdout1200.

## Bottleneck separation

- Coordinate conversion: previous synthetic and artifact audits found no scaling/decoding bug.
- Box localization: 43/45 strict failures involved scale mismatch; raw Full-MVR high-IoU coverage remains limited.
- Ranking/NMS: valid boxes are lost, but prior oracle and post-processing studies show that retaining them also raises background detections and does not solve confidence calibration.

## Selected pilot

A global, center-preserving box-scale correction was estimated from calibration200 only. Greedy one-to-one prediction/GT matches at IoU>=0.50 gave 235 pairs. The median GT/prediction ratios were locked as:

- width scale: `1.0424345392`
- height scale: `0.9981245423`

Factors were clamped to [0.8, 1.25], applied after canonical NMS, and did not alter scores, ranking, NMS, model weights or candidate counts. Calibration improved AP75 0.2960→0.3045, AP 0.3959→0.4053, AR@100 0.4956→0.5028 and R40 0.8276→0.8448 at 0.410 FP/image, so the predeclared gate passed and holdout1200 was evaluated once.

## Locked holdout1200

Threshold-independent metrics:

| Method | AP | AP50 | AP75 | AR@100 | post-NMS IoU>=.50 | post-NMS IoU>=.75 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.3628 | 0.8133 | 0.2741 | 0.4823 | 1356/1461 | 657/1461 |
| Scale-corrected | **0.3695** | **0.8157** | **0.2767** | **0.4880** | **1362/1461** | **659/1461** |

The calibration-0.425 threshold (0.57) drifted to 0.4458 FP/image for both arms and therefore fails the operational ceiling. The predeclared calibration-0.35 threshold (0.59) remained valid:

| Method | Recall | Precision | R20 | R40 | R70 | R100 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.8371 | 0.7310 | **0.6305** | 0.7758 | 0.9067 | 0.9866 | 0.3750 |
| Scale-corrected | 0.8371 | 0.7310 | 0.6158 | **0.7909** | 0.9067 | 0.9866 | 0.3750 |

At this operating point, seven GT were recovered and seven were lost. Recoveries by visibility were 1/5/1/0 for 20/40/70/100; losses were 6/0/1/0. Thus the correction improves R40 and aggregate localization metrics but trades away visibility-20 detections.

## Decision

**Narrow GO as an optional calibration-only localization correction.** It meets the stated criterion through reproducible AP/AP75/AR gains, unchanged overall recall and FP/image 0.375 at the valid locked point. It is not a demonstrated visibility-20 improvement and should not replace the canonical baseline by default. The next development action is an independent scene-grouped validation of this fixed scale transform; no additional training or scale tuning is justified before that test.

Artifacts:

- implementation: `src/forestpersons/box_scale_calibration.py`
- evaluator: `scripts/evaluate_mvr_box_scale_calibration.py`
- tests: `tests/test_box_scale_calibration.py`
- results: `outputs/dinov3_mvr/box_scale_calibration_20261102/`
