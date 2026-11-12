# ForestPersons Genuine Stride-8 RGB Detail + Full-MVR Pilot

**Date:** 2026-11-05
**Decision:** **NO-GO**; holdout1200 and scene216 were not run.

## Controlled experiment

This pilot transferred the successful RGBTDronePerson architecture without
repeating the historical stride-8 adapter. The old adapter learned a 2x
upsampling of stride-16 DINO features; the new branch derives stride-8 detail
directly from resized ForestPersons RGB pixels. Frozen Full-MVR stride-16
features are projected and spatially aligned as context, then fused with the
genuine RGB detail before an FCOS-style head.

The exact matched control was reused from the completed TOOD pilot. Both arms
use the same source Frozen Full-MVR checkpoint, first 400 images from the
authoritative train5000 manifest, short side 672, seed 20261104, two epochs,
400 optimizer steps per epoch, AdamW 3e-4, focal/SmoothL1/centerness losses and
calibration200/val600 protocol. Seven focused tests and a two-real-image MPS
optimizer smoke passed before training.

Frozen parameters: DINOv3 ViT-S/16 and trained Full-MVR readout. Trainable
parameters: RGB stride-8 detail CNN, context/fusion projections and compatible
FCOS tower/predictors. The source shared tower and predictors were reused where
shapes matched; the changed-input projection and detail/fusion layers were new.

## Matched val600 results

Thresholds were selected exclusively on calibration200. Both thresholds
slightly exceeded the target after transfer to val600 and are explicitly
flagged.

| Metric | Shared FCOS control | RGB stride-8 + MVR | Delta |
|---|---:|---:|---:|
| Threshold | 0.550 | 0.650 | -- |
| AP | 0.35484 | 0.22750 | -0.12734 |
| AP50 | 0.79719 | 0.65588 | -0.14131 |
| AP75 | 0.23447 | 0.08263 | -0.15184 |
| AR@100 | 0.48238 | 0.39573 | -0.08665 |
| Recall | 0.84780 | 0.68625 | -0.16155 |
| R20 | 0.64368 | 0.49425 | -0.14943 |
| R40 | 0.81765 | 0.61176 | -0.20588 |
| R70 | 0.92228 | 0.75130 | -0.17098 |
| R100 | 0.97170 | 0.84434 | -0.12736 |
| FP/image | **0.435** | **0.468** | +0.033 |
| Raw IoU>=0.50 | 735/749 (98.13%) | 720/749 (96.13%) | -15 |
| Raw IoU>=0.75 | 524/749 (69.96%) | 487/749 (65.02%) | -37 |
| Post-NMS IoU>=0.50 | 698/749 (93.19%) | 666/749 (88.92%) | -32 |
| Post-NMS IoU>=0.75 | 320/749 (42.72%) | 203/749 (27.10%) | -117 |

At the locked operating points, high-resolution inference recovered only 14
GT missed by the control while losing 135 control detections (500 shared).
Medium-object recall fell 0.7476 to 0.6333 and large-object recall 0.8885 to
0.7082. Val600 contains only one COCO-small GT, so it cannot validate a
genuinely tiny-object benefit.

Localization also worsened: normalized center error increased 0.0690 to
0.1341; mean absolute log width/height error increased 0.1615/0.1302 to
0.1925/0.1682. Score-IoU Spearman improved from 0.434 to 0.504, but better
ranking could not compensate for substantially poorer boxes.

## Training and runtime

| Item | Control | High-resolution |
|---|---:|---:|
| Trainable parameters | 524,646 | 616,614 |
| Two-epoch runtime | 398.4 s | 452.4 s |
| Positive cells/epoch | 4,140 | 4,697 |
| Observed training MPS allocation | 2.45 GB | 3.56 GB |
| Uncached end-to-end mean latency | 0.438 s/image | 0.470 s/image |
| Latency overhead | -- | +7.2% |

The matched latency benchmark used 50 calibration images after five warmups
without feature caches. Its observed peak MPS allocation was 1.76 GB.

## Interpretation and decision

The RGBTDronePerson gain does not transfer to ForestPersons. RGBT targets are
typically sub-patch (about 9x14 pixels), whereas selected val600 has only one
COCO-small target. ForestPersons already has excellent raw candidate coverage
at stride 16; replacing its proven head geometry with a newly adapted stride-8
representation reduced localization accuracy, especially at IoU 0.75.

**NO-GO.** The experiment fails every primary gate: AP/AP75, AR, overall and
visibility-specific recall regress; accurate-box coverage falls; and actual
FP/image exceeds 0.425. The modest 7.2% latency overhead is acceptable but
irrelevant given the quality loss. No further epochs, holdout1200, scene216 or
architecture rescue variants were run.

## Artifacts

- Module reused: `src/forestpersons/thermal_highres.py`
- Training: `scripts/train_forestpersons_mvr_highres_pilot.py`
- Evaluation: `scripts/evaluate_forestpersons_mvr_highres_pilot.py`
- Latency: `scripts/benchmark_forestpersons_mvr_highres_e2e.py`
- Tests: `tests/test_forestpersons_highres.py`
- Configuration: `configs/forestpersons_mvr_highres_stride8_pilot_20261105.json`
- Outputs: `outputs/dinov3_mvr/forestpersons_highres_stride8_pilot`
