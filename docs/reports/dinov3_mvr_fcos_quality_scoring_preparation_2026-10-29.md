# Frozen Full-MVR FCOS quality-aware centerness preparation

Date: 2026-10-29
Status: **COMPLETED — NO-GO**

## Verified pilot result

The predicted-IoU-centerness arm completed two matched train5000 epochs in
833.5 seconds with finite losses and 1.18 GiB peak MPS driver memory. It used
50,525 all-cell positives per epoch; mean detached IoU targets were 0.8269 and
0.8341. Thresholds were selected only on calibration200 and applied unchanged
to val600.

| Metric | Geometry control | Predicted-IoU centerness | Delta |
|---|---:|---:|---:|
| AP | 0.3427 | 0.3613 | +0.0186 |
| AP50 | 0.7842 | 0.8218 | +0.0376 |
| AP75 | 0.2254 | 0.2691 | +0.0437 |
| AR@100 | 0.4810 | 0.4874 | +0.0064 |
| Recall | 0.8251 | 0.8465 | +0.0214 |
| R20 | 0.6034 | 0.6724 | +0.0690 |
| R40 | 0.7941 | 0.8176 | +0.0235 |
| FP/image | 0.4233 | **0.4550** | +0.0317 |
| raw IoU>=0.50 coverage | 734/749 | 735/749 | +1 |
| raw IoU>=0.75 coverage | 527/749 | 533/749 | +6 |
| pre-NMS top-300 score-IoU Spearman | 0.4095 | 0.4676 | +0.0581 |

The quality arm recovered 34 GT instances missed by control and lost 18 at the
locked threshold. Inference latency was unchanged at approximately 0.0148
seconds/image. Ranking and localization signals improved, but the locked
FP/image ceiling failed. **Decision: NO-GO for further training under the
current operational budget.**

## Audit finding

Weak score/localization alignment is real but secondary. Frozen Full-MVR saved
predictions have score-IoU Spearman near 0.20, and raw holdout diagnostics found
155 misses whose valid boxes were removed by top-k/NMS. With fixed boxes on
calibration200, weaker centerness weighting improved AP75 from 0.2960 to 0.3061
but did not improve controlled-budget recall; Soft-NMS increased AR@100 from
0.4956 to 0.5198 without an operating-point recall gain. Locked postprocessing
did not establish a holdout improvement and exceeded the FP budget.

A previous separate 161-parameter IoU-quality branch learned a moderate IoU
signal (raw-candidate Spearman 0.499) but its quality-aware train400 result
reduced AP/AP75/recall and recovered none of the known ranking failures. This
rules out repeating that multiplicative branch. The evidence supports only one
low-cost, distinct pilot—not a claim that scoring is the dominant AP/AR limit.

## Optional method

`--centerness-target predicted_iou` trains the existing centerness output on
the detached IoU between its location's current predicted L/T/R/B box and the
assigned GT box. It adds no parameters and keeps the canonical inference score
`sqrt(class_probability * centerness_probability)`. Smooth L1, all-cell
assignment, shared FCOS, top-300, NMS, caches, and decoding are unchanged.
`geometry` remains the default and reproduces historical BCE exactly.

The evaluator now reports two separate diagnostic families:

- **box geometry:** best IoU>=0.50/0.75 over every decoded raw grid box, before
  thresholding, top-k, or NMS;
- **ranking:** score-IoU Spearman within the canonical pre-NMS top-300, plus
  AP/AP75/AR and locked operating metrics after normal postprocessing.

This separation is necessary because shared-tower continuation can change box
outputs indirectly even though the regression objective is unchanged.

## Validation

Focused tests cover aligned IoU geometry, exact historical BCE equivalence,
detached quality targets, finite centerness gradients, empty positives,
configuration validation, fixed-box raw coverage/ranking diagnostics, MVR
compatibility, and existing postprocessing: **20 passed**.

## Matched pilot

Reuse the completed two-epoch all-cell/geometry-centerness Smooth L1 control.
Train one predicted-IoU-centerness arm for two train5000 epochs from the same
20-epoch Frozen Full-MVR checkpoint with identical caches, order, seed, AdamW,
LR, clipping, and loss weights. Select thresholds on calibration200 only and
apply unchanged to val600.

Report AP/AP75, AR@100, raw IoU>=0.75 coverage, pre-NMS top-300 score-IoU
correlation, Recall, R20/R40, precision, and actual FP/image. A GO requires a
meaningful ranking gain (Spearman >=+0.05 and AP75 >=+0.01), AR@100 loss <=.003,
R20/R40 loss <=.01, and actual FP/image <=.425. Report raw-box coverage changes
separately; no ranking claim may be based on improved geometry alone.

## Commands (not executed)

```bash
cd "/Users/canberk/Documents/LogXY Project"
export PYTHONPATH="$PWD/src:$PWD"
export LOGXY_ARTIFACT_ROOT="/Users/canberk/Desktop/LogXY"
PY="$LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python"

"$PY" scripts/train_dinov3_mvr_fcos.py \
  --arm mvr --tower-mode shared \
  --regression-loss smooth_l1_log --regression-assignment all \
  --centerness-target predicted_iou \
  --initial-checkpoint "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt" \
  --root "$LOGXY_ARTIFACT_ROOT/data" \
  --manifest "$LOGXY_ARTIFACT_ROOT/outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json" \
  --final-cache-root "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_detector/features/train_5000_seed20261012_short672" \
  --mvr-cache-root "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/features/train5000_layers3_6_9_short672" \
  --output-dir "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/quality_scoring_pilot/train5000_predicted_iou_centerness_cont_e2_seed20261012_20261029" \
  --epochs 2 --lr 3e-4 --weight-decay 1e-4 --box-loss-weight 2.0 \
  --focal-alpha 0.75 --focal-gamma 2.0 --gradient-clip 5.0 \
  --seed 20261012 --device mps --expected-samples 5000

"$PY" scripts/evaluate_mvr_sampling_experiment.py \
  --root "$LOGXY_ARTIFACT_ROOT/data" \
  --calibration-manifest "$LOGXY_ARTIFACT_ROOT/outputs/subsets/forestpersons_val_fusion_calibration_200_seed20261015_manifest.json" \
  --holdout-manifest "$LOGXY_ARTIFACT_ROOT/outputs/subsets/forestpersons_val_600_seed20261010_manifest.json" \
  --calibration-final-cache "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_detector/features/calibration200_short672" \
  --calibration-mvr-cache "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/features/calibration200_layers3_6_9_short672" \
  --holdout-final-cache "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_detector/features/val_600_short672" \
  --holdout-mvr-cache "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/features/val600_layers3_6_9_short672" \
  --target-name val600 \
  --model "baseline=$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/decoupled_fcos_pilot/train5000_shared_cont_e2_seed20261012_20261028/dinov3_head.pt" \
  --model "predicted_iou=$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/quality_scoring_pilot/train5000_predicted_iou_centerness_cont_e2_seed20261012_20261029/dinov3_head.pt" \
  --output-dir "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/quality_scoring_pilot/evaluation_calibration200_val600_20261029" \
  --device mps
```

Estimated cost: one 2-epoch cached-feature arm, 14–16 minutes, approximately
1.1 GiB peak MPS memory, and under 70 MiB training output. Evaluation with raw
geometry diagnostics should take about 2–4 minutes and under 20 MiB. No feature
extraction or control retraining is required.
