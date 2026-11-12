# RGBTDronePerson Stride-8 Validation and Fusion Gate

**Date:** 2026-11-05
**Outcome:** thermal architecture **validated across two seeds**; RGB baseline
completed in its own coordinate frame; direct RGB-thermal Fusion
**BLOCKED/INCONCLUSIVE before training** by coordinate-ground-truth validity.

## Thermal seed validation

The second deterministic seed reused the same train400, calibration100 and
near-duplicate-filtered val1172 records, architecture, source initialization,
losses, optimizer and two-epoch/200-step budget. Confidence thresholds were
selected on calibration100 only. The evaluation remains not verified
scene-disjoint.

| Seed / arm | AP | AP50 | AP75 | AR@100 | Recall | `<16 px` recall | `16-32 px` recall | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261104 CNN-only | 0.02969 | 0.12870 | 0.00256 | 0.14990 | 0.02216 | 0.01789 | 0.02843 | 0.2474 |
| 20261104 CNN+MVR | **0.04774** | **0.20420** | **0.00449** | **0.16948** | **0.03479** | **0.02185** | **0.05351** | 0.2551 |
| 20261105 CNN-only | 0.03223 | 0.13631 | 0.00364 | 0.15171 | 0.02620 | 0.01833 | 0.03763 | 0.2679 |
| 20261105 CNN+MVR | **0.05024** | **0.21116** | **0.00506** | **0.16826** | **0.03969** | **0.02493** | **0.06104** | 0.2705 |

CNN+MVR improved over CNN-only in both seeds. Its AP gain was +0.01805 and
+0.01801; recall gain +0.01263 and +0.01349. Both seeds stayed below 0.425
FP/image. Pre-NMS IoU50/75 coverage for CNN+MVR was 68.72/14.66% and
67.65/14.19%, confirming that the resolution gain is reproducible under the
bounded protocol.

## True end-to-end latency

Fifty calibration images were timed after five warm-ups without feature
caches, with MPS synchronization around every stage.

| Stage | Mean ms/image |
|---|---:|
| Thermal loading/preprocessing | 9.5 |
| DINOv3 ViT-S/16 | 229.5 |
| Full-MVR readout | 5.4 |
| Stride-8 detail CNN | 8.2 |
| Context fusion + FCOS | 8.5 |
| Decode + NMS | 5.2 |
| **End-to-end** | **266.4** |

Median/p95 end-to-end latency was 260.3/305.8 ms (3.75 images/s). Observed
MPS driver allocation was 1.50 GB. DINOv3 dominates latency; the new detail
and fusion/head computation adds about 16.7 ms.

## RGB-coordinate pilot

The release has complete thermal-reference annotations for train4900/val1225,
but modality-specific visible/RGB annotations only for 1,013 official-training
images (`sub_train_visible.json`). There are no verified RGB-coordinate labels
for official validation. A bounded modality-specific pilot therefore used
400/100/513 RGB images. Paired RGB+thermal pHash connected groups (combined
Hamming <=8) never cross roles. This controls strong near-duplicates but does
not establish scene independence because the release has no scene/flight IDs.

The RGB CNN+MVR model trained for two epochs/200 steps and was calibrated only
on its 100-image training-derived split.

| Metric | RGB-coordinate result |
|---|---:|
| Images / GT | 513 / 5,705 |
| AP / AP50 / AP75 | 0.07322 / 0.28081 / 0.00999 |
| AR@100 | 0.18431 |
| Recall | 0.07975 (455 TP) |
| `<16 px` recall | 0.04281 |
| `16-32 px` recall | 0.13196 |
| FP/image | 0.3567 |
| Pre-NMS IoU50 / IoU75 | 66.19% / 17.00% |
| End-to-end inference | 0.258 s/image |

These metrics are valid only in the visible/RGB annotation frame and are not a
matched numerical comparison with thermal val1172. The first RGB training
attempt stopped before any optimizer step because an inference-mode context
tensor could not participate in a trainable projection. Replacing
`inference_mode` with `no_grad` for the frozen encoder/readout fixed the
integration issue without changing model computation; the successful retry is
preserved separately.

## Fusion gate

Direct same-coordinate Fusion comparison did not pass its prerequisite:

- full validation labels are thermal-reference only;
- visible labels cover only 1,013 official-training images;
- matched visible/thermal boxes have 12.04-pixel median and 23.31-pixel p95
  center displacement, and only 9.43% reach same-coordinate IoU>=0.50;
- there is no camera calibration, homography or per-pair verified
  RGB-to-thermal transformation;
- using annotation matches to transform predictions would introduce GT at
  inference/evaluation time.

Accordingly, no RGB-thermal Fusion model was trained. Local-window feature
matching can preserve a thermal reference path, but without a valid
common-coordinate RGB baseline it cannot satisfy the requested three-arm
matched comparison. Reusing thermal boxes as RGB labels would be scientifically
invalid.

## Decisions

- **Thermal stride-8 CNN+MVR: GO.** The Full-MVR contribution is consistent
  across two seeds and remains within the FP budget.
- **RGB stride-8 CNN+MVR: completed modality-specific pilot.** Promising but
  not directly comparable to the thermal protocol.
- **RGB-thermal Fusion: INCONCLUSIVE/BLOCKED before training.** Required next
  input is either official RGB-coordinate validation annotations plus a
  verified registration transform, or an explicitly approved thermal-reference
  Fusion-only protocol that does not claim a matched RGB arm.

No train4900 scaling, Fusion training, hyperparameter search or historical
checkpoint modification was performed.

## Artifacts

- Thermal seed 2: `outputs/rgbtdroneperson/thermal_highres_stride8_validation_seed20261105`
- End-to-end timing: `.../e2e_latency.json`
- RGB modality pilot: `outputs/rgbtdroneperson/rgb_highres_stride8_modality_pilot_20261104`
- RGB split/runner: `src/forestpersons/rgbt_split.py`,
  `scripts/run_rgbtdroneperson_rgb_highres_pilot.py`
- Latency runner: `scripts/benchmark_rgbtdroneperson_thermal_highres_e2e.py`
- Configuration: `configs/rgbtdroneperson_stride8_validation_and_rgb_pilot_20261105.json`
