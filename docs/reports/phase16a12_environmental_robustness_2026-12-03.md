# Phase 16A.12 — Environmental Robustness

**Date:** 2026-12-03
**Status:** completed bounded primary matrix
**Scope:** inference-only controlled corruption stress test; no model training or checkpoint changes

## Historical audit

Phase 11 measured pose, visibility and acquisition subgroups; Phase 15 measured
cross-dataset shift; Phases 16A.1/16A.2 evaluated test-time augmentation;
Phases 16A.7–16A.10 changed training; and Phase 16A.11 screened thermal
preprocessing. None provided the same fixed-checkpoint, clean-threshold versus
independently recalibrated corruption matrix. Those experiments were therefore
not repeated.

## Protocol

The primary matrix was frozen before evaluation. RGB and thermal images were
streamed from the preserved manifests, transformed in memory, and never written
as new datasets. The representative settings were Gaussian blur radius 1,
horizontal motion blur length 7, additive normalized noise sigma 0.03,
downsample/restore scale 0.50, JPEG quality 40, and contrast/brightness
0.65/0.85. RGB additionally used bounded synthetic haze strength 0.35. Haze
was not applied to thermal imagery.

Primary operating metrics use each model's unchanged clean-domain threshold.
Secondary thresholds were selected independently on calibration200 (RGB) or
calibration100 (thermal) after applying the same corruption. Evaluation used
RGB val600 or thermal val600 exactly once per fixed configuration. Synthetic
noise and haze are controlled stress tests, not calibrated physical sensor or
atmospheric models.

Four canonical checkpoints were evaluated: RGB YOLO11s, RGB Frozen DINOv3
ViT-S/16 + Full-MVR + FCOS, thermal YOLO11s train1000 `last.pt`, and thermal
Frozen DINOv3 train1000. Checkpoint hashes and full paths are in the benchmark
JSON. The first thermal YOLO run accidentally used `best.pt`; it is preserved
locally but excluded. An interrupted RGB Frozen run and a pre-inference import
failure are also excluded.

## RGB val600 results — fixed clean threshold

| Model | Corruption | AP | AP75 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | clean | 0.5547 | 0.5751 | 0.9119 | 0.7989 | 0.8824 | 0.4067 |
| YOLO11s | Gaussian | 0.5626 | 0.5728 | 0.9146 | 0.7874 | 0.9000 | 0.3767 |
| YOLO11s | motion | 0.5486 | 0.5681 | 0.8972 | 0.7529 | 0.8647 | 0.3583 |
| YOLO11s | noise | 0.5159 | 0.5134 | 0.8625 | 0.6609 | 0.8529 | 0.4900 |
| YOLO11s | resolution 0.50 | 0.5612 | 0.5730 | 0.9132 | 0.7816 | 0.9000 | 0.3833 |
| YOLO11s | JPEG 40 | 0.5488 | 0.5641 | 0.9132 | 0.7931 | 0.8824 | 0.4300 |
| YOLO11s | contrast/brightness | 0.5382 | 0.5525 | 0.8812 | 0.7471 | 0.8529 | 0.3500 |
| YOLO11s | synthetic haze | 0.4658 | 0.4566 | 0.7957 | 0.6437 | 0.7412 | 0.3183 |
| Frozen MVR | clean | 0.3533 | 0.2362 | 0.8638 | 0.6667 | 0.8412 | 0.4933 |
| Frozen MVR | Gaussian | 0.3619 | 0.2591 | 0.8665 | 0.6897 | 0.8294 | 0.4750 |
| Frozen MVR | motion | 0.3505 | 0.2339 | 0.8558 | 0.7069 | 0.7941 | 0.5300 |
| Frozen MVR | noise | 0.3493 | 0.2496 | 0.8451 | 0.6437 | 0.8059 | 0.5233 |
| Frozen MVR | resolution 0.50 | 0.3604 | 0.2569 | 0.8625 | 0.6839 | 0.8294 | 0.4817 |
| Frozen MVR | JPEG 40 | 0.3521 | 0.2535 | 0.8585 | 0.6782 | 0.8353 | 0.4833 |
| Frozen MVR | contrast/brightness | 0.3501 | 0.2444 | 0.8571 | 0.6552 | 0.8588 | 0.4967 |
| Frozen MVR | synthetic haze | 0.3401 | 0.2268 | 0.8505 | 0.6379 | 0.8353 | 0.5033 |

YOLO retained its clean localization advantage. Synthetic haze was its largest
loss (AP −0.0889, AP75 −0.1185, R20 −0.1552). Noise was the next important
failure: post-NMS IoU>=0.75 coverage fell by 5.21 points and FP/image rose by
0.0833. Frozen MVR's AP was flatter, but this partly reflects its lower clean
baseline; its clean and every corrupted fixed-threshold row exceeded the
0.425 val budget. Only one RGB GT is in the COCO-small bin, so RGB small-object
recall is not interpretable; medium/large rows remain in the benchmark.

## Thermal val600 results — fixed clean threshold

| Model | Corruption | AP | AP75 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | clean | 0.7796 | 0.9435 | 0.9933 | 1.0000 | 1.0000 | 0.4817 |
| YOLO11s | Gaussian | 0.7819 | 0.9391 | 0.9900 | 1.0000 | 1.0000 | 0.2233 |
| YOLO11s | motion | 0.7352 | 0.9190 | 0.9883 | 1.0000 | 0.9967 | 0.1017 |
| YOLO11s | noise | 0.7702 | 0.9258 | 0.9783 | 0.9953 | 0.9967 | 0.1717 |
| YOLO11s | resolution 0.50 | 0.7825 | 0.9394 | 0.9900 | 1.0000 | 1.0000 | 0.2250 |
| YOLO11s | JPEG 40 | 0.7871 | 0.9454 | 0.9983 | 1.0000 | 1.0000 | 0.4600 |
| YOLO11s | contrast/brightness | 0.7474 | 0.9169 | 0.9783 | 0.9906 | 1.0000 | 0.1650 |
| Frozen MVR | clean | 0.5435 | 0.5622 | 0.9933 | 1.0000 | 1.0000 | 0.2250 |
| Frozen MVR | Gaussian | 0.5473 | 0.5637 | 0.9917 | 1.0000 | 1.0000 | 0.2283 |
| Frozen MVR | motion | 0.5329 | 0.5260 | 0.9950 | 0.9953 | 1.0000 | 0.3267 |
| Frozen MVR | noise | 0.4984 | 0.4331 | 0.9933 | 1.0000 | 1.0000 | 0.3717 |
| Frozen MVR | resolution 0.50 | 0.5489 | 0.5711 | 0.9933 | 1.0000 | 1.0000 | 0.2800 |
| Frozen MVR | JPEG 40 | 0.5256 | 0.5023 | 0.9933 | 0.9906 | 1.0000 | 0.3317 |
| Frozen MVR | contrast/brightness | 0.5350 | 0.5441 | 0.9950 | 1.0000 | 1.0000 | 0.1850 |

Thermal YOLO remained strongest. Motion blur caused its largest AP loss
(−0.0444), while contrast/brightness caused the largest AP75 loss (−0.0267).
Frozen MVR was most sensitive to noise: AP/AP75 fell by 0.0452/0.1292,
post-NMS IoU>=0.75 coverage fell 9.17 points, and FP/image rose 0.1467.
Thermal R20/R40 remained nearly saturated because this bounded val split and
models already have very high IoU=0.50 recall; AP75 and candidate localization
are the more discriminating measures. Thermal small-object GT denominator is
84; mean corrupted small recall was 0.9802 for YOLO and 0.9702 for Frozen MVR.

## Mean matched-corruption performance

The mean uses exactly the six corruption families shared by RGB and thermal;
clean and RGB-only haze are excluded.

| Dataset | Model | Mean AP | Mean AP75 | Mean AP retention | Mean AP75 retention | Mean recall | Mean FP/image |
|---|---|---:|---:|---:|---:|---:|---:|
| RGB | YOLO11s | 0.5459 | 0.5573 | 0.9841 | 0.9690 | 0.8970 | 0.3981 |
| RGB | Frozen MVR | 0.3541 | 0.2496 | 1.0022 | 1.0564 | 0.8576 | 0.4983 |
| Thermal | YOLO11s | 0.7674 | 0.9309 | 0.9843 | 0.9866 | 0.9872 | 0.2244 |
| Thermal | Frozen MVR | 0.5313 | 0.5234 | 0.9775 | 0.9309 | 0.9936 | 0.2872 |

Retention must be interpreted with clean quality: RGB Frozen's mean AP75 above
100% does not surpass YOLO; several mild transforms happen to improve its low
clean AP75. Thermal Frozen shows the clearest localization sensitivity.

## Calibration, proposals and postprocessing

Independent recalibration often corrected confidence shifts but did not
guarantee that the 0.425 calibration budget transferred to val600. All seven
corrupted RGB YOLO rows landed between 0.4267 and 0.4450 FP/image after
recalibration. RGB Frozen remained above budget except motion blur (0.4217).
Thermal Frozen stayed below budget for every fixed and recalibrated row.
Thermal YOLO clean and JPEG remained above budget; the other corruptions
reduced its number of retained detections and false positives.

Raw grid-candidate diagnostics are available for DINOv3. Thermal Frozen noise
reduced raw IoU>=0.75 coverage from 0.9117 to 0.8950, but post-NMS coverage
fell more sharply from 0.7367 to 0.6450, indicating both localization damage
and ranking/postprocessing loss. YOLO's current evaluation adapter exposes
post-NMS detections only, so raw YOLO candidate coverage is unavailable rather
than estimated. Paired recovered/lost counts for every corruption are stored
in the benchmark JSON.

## Runtime and resources

Clean median inference was 22.33 ms/image (RGB YOLO), 453.45 ms/image (RGB
Frozen), 17.92 ms/image (thermal YOLO), and 267.63 ms/image (thermal Frozen).
Peak MPS driver memory was 0.16, 2.04, 0.19 and 1.43 GiB respectively. RGB
motion blur was the largest transform overhead (132–164 ms/image); thermal
transforms were 2–5 ms/image. The matrix was streamed and created no feature or
corrupted-image caches.

## W&B and local evidence

Accepted online W&B runs:

- RGB YOLO: `o0bz7enq`
- RGB Frozen MVR: `lzmfboxl`
- thermal YOLO canonical: `vbl78i99`
- thermal Frozen MVR: `9mchhe8e`
- aggregate tables/charts: `y1mcipjb`

The aggregate run contains seven native tables and 16 native charts covering
RGB/thermal metrics, fixed versus recalibrated thresholds, visibility, person
size, candidate/localization coverage and matched-corruption retention. Only
aggregate scalar tables use W&B artifact-backed storage; no images, datasets,
annotations, raw predictions, caches or checkpoints were uploaded.

Local outputs are under
`/Users/canberk/Desktop/LogXY/outputs/phase16a12_environmental_robustness_20261203/`.
Each accepted model directory contains `summary.json`, `metrics.csv`, compressed
local predictions and actual same-image clean/corrupted galleries with GT and
predicted boxes. The galleries use the predeclared image index 120, avoiding
post-hoc favorable selection. Aggregate CSV/JSON files are under `aggregate/`.

## Limitations and unexecuted work

- Only one representative severity per corruption was run; severity curves
  remain unexecuted.
- LoRA matrices, RGB holdout1200, thermal test1376 and optional POP were not run
  because the bounded primary matrix already consumed the available compute
  budget. No model-specific Frozen-versus-LoRA robustness conclusion is made.
- No scene bootstrap is reported: the available frames are correlated and the
  bounded runner did not treat them as independent confidence samples.
- Optional corruption-aware training was not started; this phase remains an
  evaluation study and canonical checkpoints are unchanged.
- These results quantify controlled synthetic degradation sensitivity, not
  verified performance under real fog, calibrated thermal noise or a specific
  drone motion profile.

## Validation

- Focused corruption and robustness tests: **22 passed**.
- Maintained repository suite (`pytest -q tests`): **630 passed, 3 skipped**.
- Unscoped root-wide collection was also attempted and stopped before running
  tests because vendored DEIMv2 requires unavailable `tensorboard` and the two
  exploratory root scripts require `ultralytics`, which is intentionally not
  installed in the DINOv3 environment. These are pre-existing environment
  collection gates, not Phase 16A.12 failures.
- Python compilation, benchmark JSON/CSV consistency, registry parsing,
  checkpoint hashes, workbook render/error scan, credential scan and
  whitespace checks were completed before commit.
