# RGBTDronePerson Full-Scale Thermal Stride-8 Detector

**Date:** 2026-11-05
**Decision:** **GO — data scaling materially improves the thermal detector**

## Controlled protocol

The validated thermal stride-8 CNN + frozen DINOv3 Full-MVR + shared FCOS
architecture was preserved without augmentation or architectural changes.
The official 4,900-image train split was partitioned into the existing fixed
calibration100 and a leakage-reduced training pool. A paired-pHash distance
gate excluded 115 calibration-near-duplicate train images, leaving **4,685
training images**. Training and calibration have zero filename overlap.

The near-duplicate-filtered validation set contains 1,172 images and 11,641
human-region GT boxes. The full official 1,225-image validation set is reported
separately as a diagnostic. Neither evaluation is verified scene-disjoint.
The confidence threshold (0.655) was selected on calibration100 only under
FP/image <=0.425.

Only missing thermal Full-MVR tensors were generated: 1,725 validated caches
were reused and 4,285 thermal-only caches (7.19 GB) were added. No RGB/Fusion
cache or model was trained.

## Training

- Frozen: DINOv3 ViT-S/16 and trained Full-MVR readout.
- Trainable: stride-8 CNN detail branch, context projection/fusion and FCOS.
- 616,614 parameters; AdamW 3e-4, weight decay 1e-4, batch 1,
  accumulation 4, gradient clipping 5.0, FP32.
- Seed 20261104; two epochs; 2,344 optimizer steps.
- Loss: 1.25779 after epoch 1 and 1.04989 after epoch 2.
- Training time: 603.2 s; feature preparation: 1,058.5 s.
- Peak observed training MPS allocation: 1.15 GB.

Epoch 1 was checkpointed and evaluated before continuation. It already
improved over train400 (AP 0.08386, recall 0.08272, FP/image 0.353), so the
predeclared stability/resource gate permitted epoch 2.

## Near-duplicate-filtered validation

| Metric | Train400 seed 20261104 | Train400 seed 20261105 | Full train4685 epoch 2 |
|---|---:|---:|---:|
| AP | 0.04774 | 0.05024 | **0.12730** |
| AP50 | 0.20420 | 0.21116 | **0.45482** |
| AP75 | 0.00449 | 0.00506 | **0.02214** |
| AR@100 | 0.16948 | 0.16826 | **0.27932** |
| Recall | 0.03479 | 0.03969 | **0.12508** |
| `<16 px` recall | 0.02185 | 0.02493 | **0.09488** |
| `16–32 px` recall | 0.05351 | 0.06104 | **0.16911** |
| FP/image | 0.2551 | 0.2705 | **0.3490** |
| Pre-NMS IoU>=0.50 | 0.6872 | 0.6765 | **0.8373** |
| Pre-NMS IoU>=0.75 | 0.1466 | 0.1419 | **0.3055** |
| Post-NMS IoU>=0.50 | 0.5384 | — | **0.7390** |
| Post-NMS IoU>=0.75 | 0.0580 | — | **0.1460** |

Against the stronger train400 seed, scaling adds +0.0771 AP, +0.0171 AP75,
+0.1111 AR@100 and +0.0854 recall. Tiny recall gains +0.0700 and 16–32 px
recall +0.1081. FP/image rises but remains below 0.425.

## Official-validation diagnostic

On all 1,225 official validation images (14,460 GT), AP/AP50/AP75 was
0.12240/0.43796/0.02115, AR@100 0.26519, recall 0.11314, precision 0.77462
and FP/image 0.38857. `<16 px` and `16–32 px` recall was 0.08496 and 0.16090.
The direction and magnitude are consistent with the filtered evaluation.

## Runtime and limitations

Uncached end-to-end MPS inference over 50 calibration images was 0.2553
s/image (3.92 FPS), with 1.50 GB observed MPS allocation. This is consistent
with the train400 model's 0.2664 s/image; scaling data does not add inference
cost. Cached-context evaluation was 0.0379 s/image.

Absolute performance remains modest and AP75 is still very low because most
people are approximately 9x14 pixels. The official split likely contains
sequence/scene leakage and no verified scene IDs, so the result is strong
development evidence rather than an independent deployment benchmark.

## Decision and artifacts

**GO:** all scaling criteria passed—AP, recall, both tiny-size recalls and
proposal localization improved substantially; filtered and official
evaluations agree; FP/image remains <=0.425; and inference cost is unchanged.
Retain this checkpoint as the strongest RGBTDronePerson thermal-only baseline.
This does **not** reopen RGB-thermal Fusion, which remains blocked by failed
registration.

- Runner: `scripts/run_rgbtdroneperson_thermal_highres_full.py`
- Config: `configs/rgbtdroneperson_thermal_highres_full_train_20261105.json`
- Outputs: `outputs/rgbtdroneperson/thermal_highres_stride8_full_train_20261105`
- Checkpoint SHA-256:
  `5954ed65f1d292f6e11bf065651454c1b5e3636c4c90a608f23f3b422192cc1b`
