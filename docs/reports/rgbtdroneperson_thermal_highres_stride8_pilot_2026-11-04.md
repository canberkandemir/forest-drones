# RGBTDronePerson High-Resolution Thermal Feature Branch Pilot

**Date:** 2026-11-04
**Decision:** **GO for the stride-8 thermal-detail hypothesis; no automatic full4900 run.**

## Controlled design

The new branch extracts genuine image-space detail from the resized thermal
image using a small three-stage CNN at stride 8. The CNN detail is fused with
the frozen, cached Full-MVR stride-16 context after a 1x1 projection and
bilinear spatial alignment. Interpolation supplies context only; it is not
treated as new spatial detail. The resulting map is decoded by canonical FCOS
at stride 8.

Three arms were compared:

1. the existing stride-16 thermal Full-MVR+FCOS baseline;
2. stride-8 thermal CNN-only;
3. stride-8 thermal CNN plus frozen Full-MVR context.

The baseline was reused because it has exactly the same train400 records,
seed, two epochs, optimizer, losses and calibration100 protocol. Both new arms
used identical image order hashes, 200 optimizer steps, 17,293 positive cells
per epoch, and byte-identical common initialization. Shape/assignment/decode/
gradient tests passed (13 focused/new-plus-existing tests), followed by a real
two-image MPS optimizer smoke test. Historical checkpoints were not changed.

Evaluation used the fixed 1,172-image, 11,641-GT near-duplicate-filtered
validation protocol, which is **not verified scene-disjoint**. Confidence
thresholds came only from calibration100. Visibility labels are unavailable.

## Results

| Metric | Stride-16 Full-MVR | CNN-only stride 8 | CNN + MVR stride 8 |
|---|---:|---:|---:|
| Threshold | 0.430 | 0.635 | 0.645 |
| AP | 0.00053 | 0.02969 | **0.04774** |
| AP50 | 0.00295 | 0.12870 | **0.20420** |
| AP75 | 0.00009 | 0.00256 | **0.00449** |
| AR@100 | 0.02018 | 0.14990 | **0.16948** |
| Recall | 0.00301 (35 TP) | 0.02216 (258 TP) | **0.03479 (405 TP)** |
| Precision | 0.0748 | 0.4708 | **0.5753** |
| FP/image | 0.3695 | 0.2474 | 0.2551 |
| `<16 px` recall | 0.00132 (9/6819) | 0.01789 (122/6819) | **0.02185 (149/6819)** |
| `16-32 px` recall | 0.00543 (26/4784) | 0.02843 (136/4784) | **0.05351 (256/4784)** |
| Pre-NMS IoU>=0.50 | 0.1178 | 0.5948 | **0.6872** |
| Pre-NMS IoU>=0.75 | 0.0056 | 0.1292 | **0.1466** |
| Post-NMS IoU>=0.50 | 0.0851 | 0.4698 | **0.5384** |
| Post-NMS IoU>=0.75 | 0.0040 | 0.0546 | **0.0580** |

All arms met FP/image <=0.425. Against the stride-16 operating point,
CNN-only recovered 252 GT and lost 29; CNN+MVR recovered 399 and lost 29 (six
baseline matches were retained). Full-MVR context therefore adds measurable
value over the high-resolution CNN alone: +0.01805 AP, +0.01958 AR@100, +147
operating-point TP and stronger pre-NMS coverage.

The large gap between CNN+MVR post-NMS IoU50 coverage (53.84%) and locked
operating recall (3.48%) shows that proposal generation is no longer the only
bottleneck. Score calibration/ranking after only train400/two epochs remains
weak. Thresholds were not retuned on validation.

## Cost and limitations

- Total parameters: 616,614 per new arm; CNN-only had 554,854 parameters with
  gradients because its context projection is intentionally inactive.
- Training: 70.7 s CNN-only and 57.3 s CNN+MVR for two epochs/200 steps.
- Cached-context branch/head evaluation: 0.0358/0.0362 s per image.
- Observed evaluation MPS allocation: 1.13 GB; smoke allocation: 1.15 GB.
- Frozen DINOv3/Full-MVR feature extraction is excluded from the reported
  cached-context latency and remains necessary for the context arm.
- Only 400 training pairs and one seed were used. The evaluation set is
  repeatedly examined and not scene-disjoint, so this is development evidence,
  not an independent benchmark.
- The source FCOS tower/predictors were reused where shapes allowed; the new
  detail/fusion layers and changed-input FCOS projection were initialized
  separately.

## Decision

The pilot satisfies every predeclared GO condition: large gains in tiny and
overall recall, AP/AR and proposal coverage; FP/image below 0.425; and modest
branch overhead. **GO for the high-resolution thermal-detail architecture
hypothesis.** It is not yet evidence to resume RGB-thermal Fusion or claim a
competitive detector.

The next controlled action, requiring separate approval, is one matched
thermal-only full-train4900 run comparing CNN-only and CNN+MVR with model
selection/calibration restricted to training-derived data. A fresh sequence-
disjoint evaluation split remains desirable. Do not add RGB Fusion until the
thermal representation is independently stabilized.

## Reproducibility

- Module: `src/forestpersons/thermal_highres.py`
- Runner: `scripts/run_rgbtdroneperson_thermal_highres_pilot.py`
- Tests: `tests/test_thermal_highres.py`
- Config: `configs/rgbtdroneperson_thermal_highres_stride8_pilot_20261104.json`
- Results: `outputs/rgbtdroneperson/thermal_highres_stride8_pilot_20261104`
