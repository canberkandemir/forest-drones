# RGBTDronePerson Tiny-Object Resolution Investigation

**Date:** 2026-11-04
**Decision:** **NO-GO** for scaling 2x2 tiled inference; next Fusion training remains paused.

## Scope and protocol

This investigation reused the frozen DINOv3 ViT-S/16, trained Full-MVR
readout, and the existing two-epoch RGBTDronePerson thermal FCOS head. No
weights were trained or changed. The predeclared pilot used four 2x2 thermal
tiles with 20% overlap, short side 672, canonical
`sqrt(classification * centerness)` scoring, top-300 candidates per tile,
class-agnostic global NMS at 0.5, and maxDet=100. Its confidence threshold was
selected on the existing train-derived calibration100 only. Evaluation used
the same 1,172-image, 11,641-GT near-duplicate-filtered validation set as the
Fusion pilot; this set is **not verified scene-disjoint**.

## Resolution bottleneck

The evaluation GT width/height medians are 9/15 native pixels (10th-90th
percentiles: 7-15 and 11-20). At full-image short side 672 these medians occupy
only about 0.74 x 1.23 stride-16 cells; 91.8% of GT widths are below one native
16-pixel cell and 58.6% have both dimensions below 16 pixels. The 2x2 tiles
are 356x285 pixels and receive a 2.358x input scale, raising the medians to
about 1.33 x 2.21 cells. This is genuine input sampling density, not feature
interpolation.

The failure starts before final thresholding. Among top-300 pre-NMS
candidates, full-image IoU>=0.50/0.75 coverage was 11.78%/0.56%; tiled coverage
was 11.55%/0.50%. Post-NMS, all-score maxDet=100 coverage fell to 8.51%/0.40%
and 6.02%/0.19%, respectively. Thus both representation/localization and
ranking/NMS are limiting; the tiny thermal signal is not converted into
reliably localized candidates.

Tiling specifically improved pre-NMS IoU50 coverage for native targets below
16 pixels (10.95% to 16.37%) but severely reduced it for 16-32-pixel targets
(13.04% to 4.79%). This indicates scale/context distribution shift rather than
a uniform resolution gain. RGB-thermal alignment cannot explain this result:
the experiment used thermal only.

## Matched results

| Metric | Full thermal | Thermal 2x2 | Change |
|---|---:|---:|---:|
| AP | 0.000527 | 0.000284 | -0.000242 |
| AP50 | 0.002951 | 0.001943 | -0.001008 |
| AP75 | 0.000089 | 0.000009 | -0.000080 |
| AR@100 | 0.020179 | 0.013375 | -0.006804 |
| Recall @ IoU50 | 0.003007 (35/11641) | 0.001632 (19/11641) | -16 TP |
| FP/image | 0.3695 | 0.3541 | -0.0154 |
| Tiny `<16` recall | 0.001320 (9/6819) | 0.002346 (16/6819) | +7 TP |
| Small `16-32` recall | 0.005435 (26/4784) | 0.000627 (3/4784) | -23 TP |
| Pre-NMS IoU50 coverage | 0.11777 | 0.11554 | -0.00223 |
| Pre-NMS IoU75 coverage | 0.00558 | 0.00498 | -0.00060 |

The calibration-locked tiled threshold was 0.47 and met the 0.425 FP/image
budget. It recovered 19 GT not found by full-image inference but lost all 35
full-image operating-point TPs. AP is threshold-independent and also
regressed, so the result is not an operating-threshold artifact.

Tiled inference took 0.926 s/image and 1.27 GB peak MPS driver memory. The
historical full-image artifact retained only cached-head latency (0.0114
s/image), so a strict end-to-end latency ratio is unavailable; four backbone
passes necessarily make tiling substantially slower.

## Candidate approaches

| Approach | Evidence and expected benefit | M4/deployment cost | Verdict |
|---|---|---|---|
| Genuine stride-8 path | Could retain native thermal edges before ViT patchification. The historical ForestPersons stride-8 adapter only upsampled stride-16 features and created no detail. | Roughly 4x spatial head tensors; a new image-level path and training are required. | Scientifically distinct, but not the smallest immediate pilot. |
| Higher full-image resolution | 1008 gives only about 1.11x1.85 cells for the median GT; 1344 gives about 1.48x2.46. The present tiles already supplied an equivalent short side near 1207 and did not improve aggregate candidate coverage. | Approximately 2.25x tokens at 1008 and 4x at 1344; higher latency/memory. ForestPersons 1008 was already NO-GO. | Low expected value alone. |
| 2x2 tiled inference | Adds real sampling density with existing weights and no training. | Four backbone passes; tile-boundary/context shift. | **Tested here: NO-GO.** |
| Lightweight high-resolution thermal fusion | A stride-4/8 thermal stem could preserve local edges while DINOv3 supplies global/context features; it directly addresses sub-patch people. | New trainable branch/cache path; moderate memory, one extra small stem. | Best future hypothesis, but requires a separately approved architecture pilot. |
| Alternative tiny-object detector | A P2/stride-4 detector may fit the data better than ViT-S/16. | New model and training; weak continuity with the DINOv3 Fusion objective. | Defer unless the DINOv3 objective is relaxed. |

## Decision

**NO-GO** for 2x2 thermal tiling and for resuming full RGB-thermal Fusion with
the current stride-16 representation. Tiling improved a few sub-16-pixel
cases but reduced AP, AP75, AR@100, total recall, and pre-NMS high-IoU
coverage. The next defensible experiment is a bounded thermal-only
high-resolution local branch (stride 4 or 8) fused with frozen DINOv3 context,
with a matched current thermal head and the same calibration100/validation1172
protocol. It should proceed only with explicit approval and must improve
pre-NMS IoU50 coverage and operating recall while retaining FP/image <=0.425;
otherwise Phase 4 should move to a dataset with larger targets or a dedicated
tiny-object detector.

## Reproducibility

- Implementation: `src/forestpersons/tiny_object_tiling.py`
- Runner: `scripts/run_rgbtdroneperson_thermal_tiling_pilot.py`
- Tests: `tests/test_tiny_object_tiling.py` (8 focused/new-plus-existing tiling tests passed)
- Results: `outputs/rgbtdroneperson/thermal_tiny_object_tiling_pilot_20261104`
- Smoke: `outputs/rgbtdroneperson/thermal_tiny_object_tiling_smoke_20261104`

RGBTDronePerson has no visibility labels, so R20/R40-style metrics cannot be
reported without inventing supervision.
