# Frozen Full-MVR DETR-head bounded pilot

Date: 2026-11-03
Status: **COMPLETED — NO-GO FOR AUTOMATIC 20-EPOCH SCALING**

## Controlled design

This experiment replaced only the detector head. Both arms used the same
train5000 manifest, seed `20261012`, cached DINOv3 blocks 3/6/9/12, and the
same trained Full-MVR readout loaded from
`train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt`. The readout was frozen
and verified to receive no gradients.

- Control: freshly initialized canonical shared FCOS head, Smooth L1 LTRB,
  geometric centerness, all-cell assignment.
- DETR: 384-to-192 token projection, deterministic 2-D sine/cosine positions,
  three pre-norm decoder layers, six heads, 100 learned queries, person versus
  no-object classification, and normalized sigmoid `cxcywh` regression.
- Matching/loss: Hungarian costs 1/5/2 for classification/L1/GIoU; loss weights
  1/5/2, no-object coefficient 0.1, and auxiliary losses at decoder layers 1/2.
- Optimization: four epochs, batch size 1, AdamW LR `3e-4`, weight decay
  `1e-4`, no schedule, gradient clipping at 5.0.
- Evaluation: operating thresholds selected only on calibration200 for
  FP/image <=0.425; one locked evaluation on val600. DETR uses no NMS. FCOS
  retains canonical top-300 and NMS 0.50.

Focused tests passed **7/7**. Real MPS smokes verified finite forward/backward,
one-to-one matching, empty targets, independent x/y transforms, frozen-readout
isolation, and checkpoint creation. The first DETR smoke exposed and fixed only
a criterion-buffer device-placement bug before any optimizer step.

## Locked val600 result

Val600 contains 600 images and 749 annotated people.

| Metric | Fresh FCOS control | DETR head |
|---|---:|---:|
| Calibration threshold | 0.59 | 0.45 |
| AP | 0.3311 | 0.0019 |
| AP50 | 0.7897 | 0.0085 |
| AP75 | 0.2146 | 0.0002 |
| AR@100 | 0.4561 | 0.1332 |
| Recall @ locked threshold | 0.8224 | 0.0093 |
| Precision | 0.7048 | 0.0293 |
| R20 | 0.6092 | 0.0057 |
| R40 | 0.7765 | 0.0000 |
| R70 | 0.9016 | 0.0104 |
| R100 | 0.9623 | 0.0189 |
| FP/image | **0.4300** | **0.3867** |
| Candidate IoU>=0.50 coverage | 0.9226 | 0.4005 |
| Candidate IoU>=0.75 coverage | 0.3912 | 0.0668 |
| Mean best candidate IoU | 0.6975 | 0.4429 |
| Inference latency/image | 11.9 ms | 20.3 ms |

The FCOS threshold met 0.425 FP/image on calibration200 but transferred to
0.430 on val600, so the strict val600 ceiling is flagged as an overshoot. DETR
met the ceiling but failed all accuracy criteria. At locked thresholds, FCOS
detected 611 GT not detected by DETR, DETR detected two GT not detected by
FCOS, and five were detected by both.

DETR IoU>=0.75 coverage by visibility was 3.45%/7.06%/9.33%/6.60% for
20/40/70/100, versus FCOS 28.16%/24.71%/40.93%/58.02%. The deficit is therefore
not limited to confidence thresholding: query boxes themselves remain poorly
localized after four epochs.

## Optimization and cost

| Epoch | FCOS loss / box | DETR loss / L1 / GIoU | FCOS clipped | DETR clipped |
|---:|---:|---:|---:|---:|
| 1 | 0.6867 / 0.0395 | 8.9504 / 0.1837 / 0.8868 | 135/5000 | 5000/5000 |
| 2 | 0.6451 / 0.0232 | 8.0089 / 0.1446 / 0.7996 | 3/5000 | 5000/5000 |
| 3 | 0.6357 / 0.0196 | 7.5809 / 0.1300 / 0.7743 | 1/5000 | 5000/5000 |
| 4 | 0.6297 / 0.0172 | 6.8762 / 0.1078 / 0.6984 | 1/5000 | 5000/5000 |

DETR is learning—the losses decrease monotonically—but all 20,000 optimizer
steps were clipped. This is a persistent optimization-scale limitation, not a
non-finite-gradient failure. FCOS/DETR training took 27.8/38.5 minutes and
observed peak MPS driver memory was 1.08/1.13 GiB. Trainable parameter counts
were 524,646 and 1,949,190 respectively.

## Decision

**NO-GO for automatically launching the 20-epoch comparison.** The bounded
DETR run misses every predeclared continuation criterion by a large margin:
AP75 is lower by 0.2144, IoU>=0.75 coverage is lower by 32.44 percentage
points, R20/R40 collapse, and overall AP/recall regress substantially. DETR's
known slow convergence means this is not proof that the architecture can never
work, but a 20-epoch continuation would be an optimization study requiring a
predeclared learning-rate/loss-normalization investigation rather than the
matched experiment authorized here. No such follow-up was started.

## Artifacts

- FCOS: `outputs/dinov3_mvr/detr_head_pilot_train5000_fcos_e4_seed20261012_20261102/`
- DETR: `outputs/dinov3_mvr/detr_head_pilot_train5000_detr_e4_seed20261012_20261102/`
- Evaluation: `outputs/dinov3_mvr/detr_head_pilot_e4_cal200_val600_20261103/`
- Implementation: `src/forestpersons/dinov3_mvr_detr.py`
- Training/evaluation: `scripts/train_dinov3_mvr_detr_pilot.py`,
  `scripts/evaluate_dinov3_mvr_detr_pilot.py`
- Tests: `tests/test_dinov3_mvr_detr.py`
