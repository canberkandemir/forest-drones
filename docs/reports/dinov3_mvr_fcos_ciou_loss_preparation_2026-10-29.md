# Frozen Full-MVR FCOS CIoU loss ablation

Date: 2026-10-29
Status: **COMPLETED — NO-GO**

## Verified result

One matched CIoU arm was initialized from the same 20-epoch Frozen Full-MVR
checkpoint as the existing Smooth L1 control and trained for two epochs on the
same cached train5000 features. The run used the predeclared deterministic
64-sample gradient match, which resolved the CIoU coefficient to
`0.4247274788`. Epoch losses were 0.66583 and 0.66350; total epoch time was
916.8 seconds. Thresholds were selected on calibration200 and applied unchanged
to val600.

| Metric | Smooth L1 control | Pure CIoU | Delta |
|---|---:|---:|---:|
| AP | 0.3427 | 0.3365 | -0.0062 |
| AP50 | 0.7842 | 0.7774 | -0.0068 |
| AP75 | 0.2254 | 0.2186 | -0.0068 |
| AR@100 | 0.4810 | 0.4738 | -0.0072 |
| IoU>=0.75 GT coverage | 316/749 | 311/749 | -5 |
| score-IoU Spearman | 0.1960 | 0.2028 | +0.0069 |
| locked threshold | 0.59 | 0.58 | — |
| Recall | 0.8251 | 0.8318 | +0.0067 |
| R20 | 0.6034 | 0.6264 | +0.0230 |
| R40 | 0.7941 | 0.8000 | +0.0059 |
| FP/image | 0.4233 | 0.4967 | +0.0733 |

CIoU fails the predeclared GO criteria: AP75, AR@100, and high-IoU coverage
all regress, while the calibration-locked operating point exceeds the 0.425
FP/image ceiling. Its small recall gains therefore do not demonstrate a
controlled-budget improvement. **Decision: NO-GO for a 20-epoch CIoU run.**
The next step is not another regression-loss expansion; retain Smooth L1 and
use the completed assignment/localization audits to prioritize a separately
approved, minimal assignment experiment or improved localization-quality
ranking study.

## Audit conclusion

The historical shared Frozen Full-MVR FCOS head optimizes mean Smooth L1 on
`log1p(softplus(raw_ltrb))` and `log1p(target_ltrb)`, over positive L/T/R/B
scalars, with coefficient 2.0. Centerness is a separate positive-only BCE and
does not weight regression. Assignment uses inside-box, radius-1.5 center
sampling, smallest-area ownership, and a nearest-center fallback.

Pure GIoU is already implemented and has already been tested. Its two-epoch
pilot improved AP75 only from 0.2254 to 0.2386 and IoU>=0.75 coverage from 316
to 322, reduced score-IoU correlation, did not reduce aggregate scale errors,
and transferred to 0.4633 FP/image. It was a NO-GO. The decoupled tower was
also a NO-GO: AP75 0.2356, AR@100 0.4776, and 319 IoU>=0.75 GT did not improve
over the original source model sufficiently, despite score-IoU correlation
increasing from 0.196 to 0.229 relative to its continued control.

Among the 45 strict Frozen-MVR localization failures, 43 involve scale error:
22 are scale-dominant and 21 mix center and scale error. Only two are purely
center-dominant. Therefore DIoU's center-only addition is less well aligned
with the evidence. Plain IoU supplies no explicit center or aspect-ratio term,
and GIoU has already been rejected. The one new candidate is **pure CIoU**,
which adds normalized center-distance and aspect-ratio penalties to IoU.

## Implementation

`complete_iou_loss_from_ltrb` decodes positive FCOS distances around their
feature-cell origin, computes IoU, normalized center distance, and the standard
CIoU aspect-ratio term, and returns their mean loss. Degenerate distances are
clamped for geometry, and the adaptive aspect coefficient is detached while
gradients continue through IoU, center distance, and aspect error.

The MVR trainer now accepts `--regression-loss ciou`. Historical
`smooth_l1_log` remains the default and is bit-for-bit unchanged. As with the
existing pure-GIoU protocol, CIoU's coefficient is fixed before training by
matching the final LTRB predictor's gradient norm to coefficient-2 Smooth L1 on
the first 64 samples in deterministic epoch-1 order. The selected loss,
samples, norms, and resolved coefficient are written to the run configuration
and checkpoint. No architecture, assignment, classification, centerness,
decoding, NMS, or checkpoint format was changed.

Focused tests cover identical boxes, aspect mismatch, center displacement,
degenerate targets, finite gradients, zero positives, historical default
equivalence, and deterministic gradient matching: **23 passed** across CIoU,
GIoU, decoupled-head, and regression-audit suites.

## Matched experiment

Reuse the completed shared SmoothL1 continuation as the control because it has
the exact source checkpoint, train5000 manifest, seed, data order, optimizer,
two-epoch budget, and caches required here. Train only one new CIoU arm from:

`outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt`

Source SHA-256:
`6c12d9b4d19eb42808ba2550065d5605f96901ad38b88abbf9e429b013e3b6d9`.

Select thresholds on calibration200 only, then apply them unchanged to val600.
Report AP, AP75, AR@100, IoU>=0.75 coverage, score-IoU Spearman correlation,
Recall, R20/R40, precision, and actual FP/image. A GO to 20 epochs requires:

- AP75 gain at least 0.015 over the matched SmoothL1 control;
- at least 15 additional IoU>=0.75 GT out of 749;
- AR@100 loss no greater than 0.003;
- R20 and R40 loss no greater than 0.01;
- actual val600 FP/image no greater than 0.425;
- no decrease in score-IoU correlation.

Val600 is repeatedly inspected, so any positive result remains development
evidence and requires fresh scene-disjoint confirmation.

## Exact execution commands

```bash
cd "/Users/canberk/Documents/LogXY Project"
export PYTHONPATH="$PWD/src:$PWD"
export LOGXY_ARTIFACT_ROOT="/Users/canberk/Desktop/LogXY"
PY="$LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python"

"$PY" scripts/train_dinov3_mvr_fcos.py \
  --arm mvr \
  --tower-mode shared \
  --regression-loss ciou \
  --gradient-match-samples 64 \
  --initial-checkpoint "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt" \
  --root "$LOGXY_ARTIFACT_ROOT/data" \
  --manifest "$LOGXY_ARTIFACT_ROOT/outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json" \
  --final-cache-root "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_detector/features/train_5000_seed20261012_short672" \
  --mvr-cache-root "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/features/train5000_layers3_6_9_short672" \
  --output-dir "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/ciou_loss_pilot/train5000_ciou_cont_e2_seed20261012_20261029" \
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
  --model "ciou=$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/ciou_loss_pilot/train5000_ciou_cont_e2_seed20261012_20261029/dinov3_head.pt" \
  --output-dir "$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/ciou_loss_pilot/evaluation_calibration200_val600_20261029" \
  --device mps
```

Expected cost for the one new arm is about 15 minutes, 1.1 GiB peak MPS driver
memory, and under 70 MiB of checkpoint/log storage. Evaluation should take
under one minute and add roughly 20 MiB. No feature regeneration is required.
