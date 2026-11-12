# Full-MVR box-scale correction: independent scene validation

Date: 2026-11-02
Status: **COMPLETED — NO-GO**

## Independence and protocol

The fixed correction was evaluated on
`forestpersons_val_scene_disjoint_216_20261027_manifest.json`: 216 images, 586
GT people and two scenes (`168_FPV_Person_summer_forest` and
`322_FPV_Person_summer_forest`). Direct manifest comparison found zero image
ID, filename or scene overlap with train5000, calibration200, holdout1200 and
val600. The manifest was previously used by the vegetation-augmentation
confirmation, so it is independent of this box-scale selection but is not a
globally untouched final test.

The width/height factors (`1.04243453917332`, `0.9981245423282251`) came only
from 235 calibration200 matches. Neither the factors nor the fixed confidence
threshold (`0.59`) used scene216. The original Frozen Full-MVR train5000
checkpoint was run once from existing scene216 caches; no backbone inference,
training, NMS change or retuning was performed. Both arms therefore use the
same canonical top-300, NMS 0.50, scores, confidence threshold and IoU 0.50
matching. The transform remains post-NMS and optional.

## Independent results

| Method | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image | IoU>=.75 coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | **0.4360** | 0.8976 | **0.3354** | **0.5391** | 0.8823 | 0.7419 | 0.6316 | 0.4861 | **311/586** |
| Corrected | 0.4299 | **0.9030** | 0.3272 | 0.5326 | **0.8840** | 0.7419 | 0.6316 | 0.4815 | 307/586 |

The locked operating threshold exceeded the required 0.425 FP/image ceiling
for both methods on this shifted two-scene set. Correction recovered one
visibility-70 GT and lost none at IoU 0.50, but it reduced AP by 0.0061, AP75
by 0.0082, AR@100 by 0.0065 and high-IoU coverage by four GT. R20 and R40 were
unchanged. Thus it did not reproduce the holdout localization gains.

## Paired scene results and uncertainty

| Scene | Images / GT | AP delta | AP75 delta | AR delta | Recall delta | IoU>=.75 delta |
|---|---:|---:|---:|---:|---:|---:|
| 168 summer forest | 103 / 250 | +0.0008 | +0.0008 | +0.0008 | +0.0040 | +3 |
| 322 summer forest | 113 / 336 | -0.0117 | -0.0160 | -0.0119 | 0.0000 | -7 |

Only two independent scene clusters exist. A scene-cluster confidence interval
would therefore be unstable and potentially misleading; per-scene paired
effects are reported instead of image-level pseudo-replication. The correction
did not reduce R20 on scene216, but the earlier holdout1200 reduction and the
absence of an independent R20 gain mean that low-visibility safety is not
established.

## Decision

**NO-GO for adoption or default activation.** The independent test fails the
FP budget and does not reproduce AP/AP75/AR or IoU>=.75 improvements. Keep the
implementation optional only for reproducibility; do not retune it on
scene216. Any future reconsideration requires more independent scene groups,
not another calibration pass on existing evaluation data.

Artifacts:

- cached-head inference: `outputs/dinov3_mvr/box_scale_independent_scene216_20261102_inference/`
- fixed-transform evaluation: `outputs/dinov3_mvr/box_scale_independent_scene216_20261102/`
- evaluator: `scripts/evaluate_mvr_box_scale_independent.py`
