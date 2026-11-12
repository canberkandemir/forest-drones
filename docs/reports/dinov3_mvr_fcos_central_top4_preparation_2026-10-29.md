# Frozen Full-MVR FCOS central-top4 assignment pilot

Date: 2026-10-29
Status: **COMPLETED — NO-GO**

## Verified result

The central-top4 arm completed two matched train5000 epochs in 855.3 seconds.
Classification retained 50,525 positive cells per epoch; regression and
centerness supervision used 25,010 cells per epoch. Thresholds were selected on
calibration200 and applied unchanged to val600.

| Metric | All-cell Smooth L1 control | Central top-4 | Delta |
|---|---:|---:|---:|
| AP | 0.3427 | 0.3223 | -0.0204 |
| AP50 | 0.7842 | 0.7580 | -0.0261 |
| AP75 | 0.2254 | 0.2012 | -0.0242 |
| AR@100 | 0.4810 | 0.4650 | -0.0160 |
| IoU>=0.75 GT coverage | 316/749 | 298/749 | -18 |
| locked threshold | 0.59 | 0.62 | — |
| Recall | 0.8251 | 0.7837 | -0.0414 |
| R20 | 0.6034 | 0.5690 | -0.0345 |
| R40 | 0.7941 | 0.7235 | -0.0706 |
| FP/image | 0.4233 | 0.4567 | +0.0333 |

Score-IoU Spearman correlation increased from 0.1960 to 0.2497, but this did
not translate into better localization or controlled-budget detection. At the
locked operating points the central model gained 12 GT and lost 43 relative to
the control. It fails every primary GO guardrail and exceeds 0.425 FP/image.
**Decision: NO-GO for 20 epochs; retain the production all-cell assignment.**

## Chosen change

The completed assignment audit found no correctness bug, but measured weaker
and less-centered supervision for small and low-visibility people. The smallest
supported experiment is therefore **regression-only central top-4 selection**:

- classification keeps every production positive location unchanged;
- smallest-area final ownership and fallback behavior are unchanged;
- Smooth L1 box loss and centerness BCE use at most four final-owned locations
  nearest each GT center;
- inference, architecture, caches, decoding, NMS, optimizer, and losses remain
  unchanged.

`build_fcos_targets_with_regression_mask` reproduces production targets and
constructs a separate regression mask after ownership resolution. The trainer
exposes `--regression-assignment {all,central_topk}` and
`--regression-topk-per-gt`; `all` remains the historical default. Run configs,
checkpoints, resume validation, and epoch logs record the selected mode and
both classification-positive and regression-positive counts.

Focused tests verify unchanged targets/classification masks, nearest-cell
selection, final smallest-area ownership, fallback preservation, finite and
properly localized box/centerness gradients, invalid configuration handling,
historical MVR compatibility, and CLI loading: **23 passed**.

## Matched experiment

Reuse the completed two-epoch shared Smooth L1 continuation as control:

`outputs/dinov3_mvr/decoupled_fcos_pilot/train5000_shared_cont_e2_seed20261012_20261028/dinov3_head.pt`

Train one new arm from the same 20-epoch source checkpoint, with the same
train5000 manifest/caches, seed, order, AdamW settings, two epochs, shared head,
Smooth L1, and sampling budget. Select thresholds on calibration200 only and
apply unchanged to val600.

Primary GO criteria are the audit's predeclared values: AP75 gain >=0.015,
IoU>=0.75 coverage gain >=15/749, AR@100 loss <=0.003, R20/R40 loss <=0.01,
actual FP/image <=0.425, and no additional GT without regression supervision.
Failure of any guardrail is NO-GO. Val600 is repeatedly inspected, so a GO
would still require independent confirmation.

## Executed commands

```bash
cd "/Users/canberk/Documents/LogXY Project"
export PYTHONPATH="$PWD/src:$PWD"
export LOGXY_ARTIFACT_ROOT="/Users/canberk/Desktop/LogXY"
PY="$LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python"

"$PY" scripts/train_dinov3_mvr_fcos.py \
  --arm mvr --tower-mode shared \
  --regression-loss smooth_l1_log \
  --regression-assignment central_topk --regression-topk-per-gt 4 \
  --initial-checkpoint "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt" \
  --root "$LOGXY_ARTIFACT_ROOT/data" \
  --manifest "$LOGXY_ARTIFACT_ROOT/outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json" \
  --final-cache-root "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_detector/features/train_5000_seed20261012_short672" \
  --mvr-cache-root "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/features/train5000_layers3_6_9_short672" \
  --output-dir "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/positive_assignment_pilot/train5000_central_top4_cont_e2_seed20261012_20261029" \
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
  --model "central_top4=$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/positive_assignment_pilot/train5000_central_top4_cont_e2_seed20261012_20261029/dinov3_head.pt" \
  --output-dir "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/positive_assignment_pilot/evaluation_calibration200_val600_20261029" \
  --device mps
```

Expected new cost: one arm, approximately 14–16 minutes on MPS, about 1.1 GiB
peak MPS driver memory, under 70 MiB training output, and under 20 MiB
evaluation output. No feature extraction or control retraining is required.
