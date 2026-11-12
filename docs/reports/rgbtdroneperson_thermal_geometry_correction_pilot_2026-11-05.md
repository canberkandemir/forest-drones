# RGBTDronePerson Thermal Bounding-Box Geometry Correction Pilot

**Date:** 2026-11-05
**Status:** **COMPLETED — NO-GO; close global thermal geometry modification**

## Protocol and provenance

The full thermal stride-8 CNN + frozen DINOv3 Full-MVR + FCOS detector, its
quality predictor, candidate floor/top-300 budget, scores and all checkpoints
were frozen. A dedicated 400-image training-only fit split excluded every
ten-frame group used by the quality fit, quality monitor and calibration100.
It had zero UID or group overlap with those development partitions.

Maximum-cardinality/maximum-IoU Hungarian matching at IoU>=0.50 produced
3,856 proposal/GT pairs. Independent width and height factors were the median
of `log(GT_dimension / predicted_dimension)` ratios. No factor sweep was run,
and the predeclared [0.75, 1.25] interval was a fail-fast validity check rather
than a clamp.

- width multiplier: **0.9678846** (paired bootstrap 95% interval
  0.96181–0.97569)
- height multiplier: **0.9238009** (0.91812–0.92907)

The transform preserves candidate centers unless a corrected box must shift to
remain inside the image. It is applied before the unchanged hard NMS and boxes
are clipped to the thermal canvas. Calibration100 alone selected thresholds;
near-duplicate-filtered val1172 remained locked until the factors were fixed.
This split is not verified scene-disjoint.

## Four-arm locked evaluation

| Arm | Threshold | AP | AP50 | AP75 | AR@100 | Recall | `<16 px` recall | `16–32 px` recall | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.655 | 0.12730 | 0.45483 | 0.02214 | **0.27931** | 0.12508 | 0.09488 | 0.16911 | 0.34898 |
| Quality NMS | 0.625 | **0.13090** | **0.46254** | **0.02272** | 0.27892 | **0.14183** | **0.11087** | **0.18708** | 0.38652 |
| Geometry + original score | 0.660 | 0.10835 | 0.41415 | 0.01500 | 0.25884 | 0.10910 | 0.08696 | 0.14151 | 0.39249 |
| Geometry + Quality NMS | 0.630 | 0.11337 | 0.42619 | 0.01545 | 0.26214 | 0.12404 | 0.10207 | 0.15635 | 0.42406 |

All arms satisfy the numerical FP ceiling, although geometry + Quality NMS is
only 0.00094 FP/image below it. Relative to its corresponding original-score
control, geometry recovered 15 operating GT and lost 201 (net -186). Relative
to Quality NMS, geometry + Quality NMS recovered 19 and lost 226 (net -207).
The stale quality estimate therefore does not rescue the geometry correction.

## Localization effects

| Arm geometry | raw IoU50 | raw IoU75 | top-300 IoU75 | post-NMS IoU50 | post-NMS IoU75 | median width / height / area ratio | median center error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.8825 | **0.3413** | **0.3055** | **0.7390** | **0.1460** | 1.042 / 1.027 / 1.073 | 1.288 px |
| Corrected | **0.8918** | 0.3324 | 0.2885 | 0.7180 | 0.1218 | 1.029 / 0.967 / **0.997** | 1.293 px |

The correction made the aggregate median area ratio almost exactly one and
increased raw IoU50 coverage by 0.93 percentage points. Nevertheless, raw
IoU75 fell 0.89 points, top-300 IoU75 fell 1.69 points and post-NMS IoU75 fell
2.42 points. Thus a normalized median area does not imply better per-instance
geometry. The train-fit matches mix tiny people, 16–32 px people and merged
crowd regions whose size biases differ; one global transform over-corrects
many already useful boxes. Candidate/NMS relationships also change after
shrinking boxes.

## Quality compatibility, correctness and cost

The fixed quality MLP uses original normalized proposal geometry. For the
combined arm, its scores were intentionally computed before correction and
then held fixed. They are therefore **stale estimates** of corrected-box IoU;
the combined result is reported transparently and is not a newly calibrated
quality model.

Eleven focused geometry/quality tests passed. They cover center preservation,
boundary clipping, tiny/empty/degenerate boxes, deterministic robust fitting,
factor fail-fast behavior, IoU targets, sorting, NMS and gradients. Factor
fitting took 12.7 seconds. Peak MPS driver allocation was 1.05 GiB. The shared
cached-context detector pass measured 31.0 ms/image; all four arms plus
geometry and diagnostic coverage calculations took 14.4 ms/image. The latter
is an analysis-time upper bound, not a clean single-arm deployment latency.
No model parameters or additional persistent feature caches were introduced.

## Decision

**NO-GO.** AP75, AP, AR, overall recall, tiny recall, 16–32 px recall and
accurate-box coverage all regress. The apparent improvement in aggregate area
ratio is not sufficient, and the result is not explained by threshold changes:
threshold-independent AP/AP75 and raw/top-300 coverage also worsen.

Per the experiment specification, close global thermal geometry modifications.
Do not tune factors on val1172, retrain the quality MLP for corrected boxes, or
launch another scale sweep. Quality NMS remains the strongest optional thermal
postprocessing arm, with the independent-evaluation limitation documented in
its report.

## Artifacts

- Implementation: `src/forestpersons/thermal_box_correction.py`
- Runner: `scripts/run_rgbtdroneperson_thermal_geometry_pilot.py`
- Tests: `tests/test_thermal_box_correction.py`
- Configuration: `configs/rgbtdroneperson_thermal_geometry_correction_pilot_20261105.json`
- Results: `outputs/rgbtdroneperson/thermal_geometry_correction_pilot_20261105`
- Fit provenance: `fit_manifest.json`, `fit_matches.csv`, `factors.json`
