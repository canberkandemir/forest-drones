# RGBTDronePerson Thermal Quality-Aware Ranking Pilot

**Date:** 2026-11-05
**Status:** **COMPLETED — GO as an optional ranking improvement; not a localization fix**

## Controlled protocol

The train4685 thermal stride-8 CNN + frozen DINOv3 Full-MVR + FCOS detector
and every predicted box coordinate were frozen. A 10,817-parameter MLP learned
a soft maximum-GT-IoU target from 160-dimensional fused stride-8 cell features,
the existing class/centerness scores, and normalized proposal geometry. The
final predeclared score was
`sqrt(original_score * predicted_IoU)`. Training used soft-target BCE for three
epochs on proposals from 1,000 training images; 200 disjoint training-derived
images monitored learning. Ignore-overlapping proposals were excluded.

Fit, monitor and calibration groups were separated using ten-frame filename
groups. Calibration100 alone selected each arm's threshold under 0.425
FP/image. The near-duplicate-filtered val1172 set was evaluated once and was
not used to train the MLP or choose thresholds. It is not verified
scene-disjoint.

Three fixed conditions were compared:

1. **Original:** original FCOS score for hard NMS and final ranking.
2. **Quality rerank:** original hard-NMS selection, then quality-aware ranking.
3. **Quality NMS:** quality-aware hard-NMS ordering and final ranking.

Candidate floor 0.001, top-300, NMS IoU 0.50, maximum 100 detections and box
coordinates were identical. The control AP reproduced the completed run within
5.9e-7.

## Results on locked val1172

| Arm | Threshold | AP | AP50 | AP75 | AR@100 | Recall | `<16 px` recall | `16–32 px` recall | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.655 | 0.12730 | 0.45483 | 0.02214 | 0.27931 | 0.12508 | 0.09488 | 0.16911 | 0.34898 |
| Quality rerank | 0.625 | 0.12858 | 0.45400 | 0.02256 | 0.27946 | 0.13710 | 0.10705 | 0.18102 | 0.36860 |
| Quality NMS | 0.625 | **0.13090** | **0.46254** | **0.02272** | 0.27892 | **0.14183** | **0.11087** | **0.18708** | 0.38652 |

Quality NMS gained 195 net operating true positives: 500 GT were recovered and
305 original GT were lost. Quality reranking gained 140 net: 464 recovered and
324 lost. Both remain below the locked FP budget.

## Ranking and NMS diagnostics

| Arm | score–IoU Spearman | post-NMS IoU50 coverage | post-NMS IoU75 coverage | IoU50 loss from top-300 | IoU75 loss from top-300 |
|---|---:|---:|---:|---:|---:|
| Original | 0.3864 | 0.7390 | **0.1460** | 0.0983 | 0.1594 |
| Quality rerank | **0.5659** | 0.7390 | 0.1458 | 0.0983 | 0.1597 |
| Quality NMS | 0.5513 | **0.7408** | 0.1426 | **0.0965** | 0.1629 |

The MLP clearly improved score–IoU alignment and operating recall. Quality NMS
also recovered 0.18 percentage points of IoU50 post-NMS coverage. However,
IoU75 post-NMS coverage fell by 0.34 points and AP75 improved by only 0.00059.
The result is therefore a ranking gain, not evidence that box localization has
been solved. AR@100 was effectively unchanged/slightly lower.

## Correctness and cost

- Six focused tests passed, covering feature/cell mapping, empty proposals,
  soft IoU labels, deterministic sampling, score ordering, NMS and gradients.
- The real MPS smoke test had finite loss/gradients; detector trainable
  parameters were zero and peak MPS driver allocation was 1.06 GiB.
- Monitor score–IoU Spearman reached 0.7318 after three epochs.
- Cached-context detector processing measured 33.80 ms/image. Computing the
  quality predictor plus all three postprocessing arms together added 2.33
  ms/image. This is not a new uncached end-to-end detector benchmark; the prior
  detector's measured end-to-end latency remains 0.255 s/image.

## Decision

**GO, narrowly:** retain quality-aware NMS as an optional thermal operating
mode. It gives a reproducible +1.68 percentage-point recall gain, +1.60 points
for `<16 px`, +1.80 points for 16–32 px, a small AP gain, and satisfies the FP
budget with negligible incremental compute.

Do **not** present it as an AP75/localization solution or automatically launch
another ranking/NMS search. The high-IoU coverage regression and large
recovered/lost turnover require independent sequence-disjoint confirmation if
this mode becomes operational. RGB–thermal Fusion remains registration-blocked.

## Artifacts

- Implementation: `src/forestpersons/thermal_quality.py`
- Runner: `scripts/run_rgbtdroneperson_thermal_quality_pilot.py`
- Tests: `tests/test_thermal_quality.py`
- Configuration: `configs/rgbtdroneperson_thermal_quality_ranking_pilot_20261105.json`
- Results: `outputs/rgbtdroneperson/thermal_quality_ranking_pilot_20261105`
- Quality checkpoint SHA-256:
  `dd307dbf171c7ca11953af79c5e74e50cee2a18c3da52c0e8c9480b003e63ecc`
