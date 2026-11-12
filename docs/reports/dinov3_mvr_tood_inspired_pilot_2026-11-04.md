# Frozen Full-MVR TOOD-inspired head pilot

Date: 2026-11-04
Status: **COMPLETED — NO-GO**

## Scope

This is a controlled TOOD-inspired pilot, not a reproduction of TOOD. The
paper's relevant new idea is to learn task-interactive features and then derive
task-specific classification/localization representations that reduce their
spatial mismatch. The project had already tested separate towers, central-top4
supervision, task-aligned YOLO assignment, an IoU-quality branch, predicted-IoU
centerness and post-processing reranking. Those mechanisms were not repeated.

The implemented MPS-safe head contains:

- the canonical shared FCOS projection/tower and predictors, initialized from
  the same trained Frozen Full-MVR FCOS checkpoint as the control;
- three shared intermediate tower stages;
- image-conditioned residual layer mixing independently for classification and
  regression;
- zero-initialized task-specific 1x1 residual adapters;
- a zero-initialized regression-feature-to-classification-logit residual;
- regression-derived centerness and unchanged canonical
  `sqrt(class_probability * centerness)` inference scoring.

At initialization, its three outputs exactly equal the source FCOS outputs.
TOOD's deformable spatial sampling is omitted because deformable-convolution
backward is unsupported on the available MPS stack. Task Alignment Learning
assignment and its soft labels are omitted because this project already tested
task-aligned assignment in the YOLO branch and central restricted assignment
in Full-MVR FCOS without meeting acceptance criteria. All-cell FCOS assignment,
geometric centerness, Smooth L1(log1p LTRB), preprocessing and NMS remain
unchanged.

Reference: Feng et al., *TOOD: Task-Aligned One-Stage Object Detection*, ICCV
2021, <https://arxiv.org/abs/2108.07755>.

## Validation and matched design

Four new focused tests cover exact FCOS initialization equivalence, dynamic
mixing at different grid sizes, output shapes, finite gradients and invalid
inputs. Together with the existing MVR tests, **13 tests passed**. The first
real smoke exposed and fixed an integration issue where an inference-mode
feature tensor was passed into a trainable head; cloning it outside
`inference_mode` preserves the frozen extractor and allows head autograd. Both
two-image MPS optimizer smoke tests then completed with finite losses and
gradients.

Both bounded arms used the same deterministic 400-image prefix of the
authoritative train5000 manifest, two epochs, 800 optimizer steps, seed
20261104, short side 672, AdamW 3e-4, weight decay 1e-4, box weight 2.0, focal
alpha/gamma 0.75/2.0 and gradient clipping 5.0. DINOv3 and the trained Full-MVR
readout were frozen. The FCOS control and TOOD head started with exactly equal
predictions; only the head was trained.

| Training item | FCOS control | TOOD-inspired |
|---|---:|---:|
| Trainable parameters | 524,646 | 576,971 |
| New TOOD parameters | 0 | 52,325 |
| Epoch-1 loss | 0.6143 | 0.6227 |
| Epoch-2 loss | 0.6076 | 0.6153 |
| Positive cells / epoch | 4,140 | 4,140 |
| Fallbacks / overwrites | 0 / 16 | 0 / 16 |
| Training runtime | 398.4 s | 399.8 s |
| Peak MPS driver memory | 2.450 GB | 2.450 GB |

## Calibration and val600

Thresholds were selected only on calibration200 at FP/image <=0.425: 0.55 for
control (0.415 FP/image) and 0.44 for TOOD (0.420 FP/image). No val600 threshold
was selected retrospectively.

| val600 metric | FCOS control | TOOD-inspired | Delta |
|---|---:|---:|---:|
| AP | 0.3548 | 0.3297 | -0.0251 |
| AP50 | 0.7972 | 0.7960 | -0.0012 |
| AP75 | 0.2345 | 0.1958 | **-0.0387** |
| AR@100 | 0.4824 | 0.4530 | **-0.0294** |
| Recall | 0.8478 | 0.8331 | -0.0147 |
| R20 | 0.6437 | 0.6782 | +0.0345 |
| R40 | 0.8176 | 0.7882 | -0.0294 |
| R70 | 0.9223 | 0.8964 | -0.0259 |
| R100 | 0.9717 | 0.9387 | -0.0330 |
| Precision | 0.7087 | 0.6933 | -0.0154 |
| Actual FP/image | 0.435 | 0.460 | +0.025 |
| Raw IoU>=0.75 coverage | 524/749 | 507/749 | -17 |
| Post-NMS IoU>=0.75 coverage | 320/749 | 289/749 | **-31** |
| Pre-NMS top-300 score/IoU Spearman | 0.434 | 0.389 | -0.045 |
| Mean normalized center error | 0.0690 | 0.0699 | +0.0009 |
| Width log-ratio error | 0.1615 | 0.1668 | +0.0053 |
| Height log-ratio error | 0.1302 | 0.1493 | +0.0190 |

The calibration operating points did not transfer under the hard val600 FP
ceiling for either arm, and TOOD overshot further. At the locked operating
points, TOOD recovered 21 GT missed by control but lost 32 control detections;
603 were common.

Post-NMS IoU>=0.75 counts changed from control to TOOD as follows: visibility
20, 53 to 51; visibility 40, 51 to 47; visibility 70, 91 to 80; visibility
100, 125 to 111. Across all GT, TOOD improved best post-NMS IoU by more than
0.01 for 190 instances and worsened it for 403. The R20 operating-point gain
therefore came from score/threshold behavior rather than improved accurate-box
coverage.

Measured head latency was 10.1 ms/image for control and 8.5 ms/image for TOOD
when evaluated sequentially on the same frozen features. The small reversed
difference is measurement noise/MPS scheduling, not evidence that the larger
head is intrinsically faster. The full two-head val600 pass took 298.1 s and
peaked at 2.44 GB MPS driver memory.

## Decision

**NO-GO.** The lightweight T-Head variant reduced AP75, AR@100, raw and
post-NMS high-IoU coverage, score-IoU alignment, R40 and overall recall, while
also exceeding FP/image 0.425. Its isolated R20 gain does not compensate for
the localization and operating-budget regressions. The development gate
failed, so holdout1200 and scene-disjoint216 were intentionally not evaluated.
No 20-epoch extension or rescue search is justified.

## Artifacts

- Implementation: `src/forestpersons/dinov3_tood.py`
- Training: `scripts/train_dinov3_mvr_tood_pilot.py`
- Evaluation: `scripts/evaluate_dinov3_mvr_tood_pilot.py`
- Tests: `tests/test_dinov3_tood.py`
- Outputs: `outputs/dinov3_mvr/tood_pilot/`
