# ForestPersonsIR original U-Net segmentation research baseline

Date: 2026-11-16
Status: **COMPLETED — NO-GO**

## Objective and annotation gate

This experiment tested a conventional standalone 2D U-Net on thermal imagery,
independent of DINOv3 + Full-MVR + FCOS. It is not the earlier lightweight
U-Net-style detection decoder and does not modify any Phase 1 detector.

ForestPersonsIR provides instance bounding boxes with unique annotation IDs,
pose and visibility, but zero masks, polygons, RLEs or segmentation fields.
Consequently, genuine person-segmentation Dice, IoU, mIoU and HD95 are
unavailable. The experiment is explicitly a **box-supervised original U-Net
research baseline**. Its binary weak target is the union of resized annotation
rectangles; weak-target loss is not reported as segmentation accuracy. See
`forestpersons_ir_segmentation_annotation_feasibility_2026-11-16.md`.

## Data and isolation

The existing verified development protocol was preserved:

| Split | Images / boxes | Sequence(s) | Purpose |
|---|---:|---|---|
| train | 400 / 1,109 | 060 | optimization |
| calibration | 100 / 191 | 056 | proposal/confidence selection |
| validation | 600 / 600 | 052, 073, 077 | development evaluation |

All images are readable 640×480 thermal intensities stored as three equal JPEG
channels; the U-Net consumes one luminance channel. Sequence sets are disjoint.
The previously observed independent test sequences 055/076/084 were not read,
trained on, calibrated on, evaluated, or used for decisions.

## Architecture and training

The model is a conventional U-Net with five encoder widths
16/32/64/128/256, two 3×3 convolution–BatchNorm–ReLU layers per level,
max-pooling contraction, transposed-convolution expansion, encoder–decoder skip
connections and a one-channel logits head. Input is resized to 240×320.

Only the 1,942,289 U-Net parameters are trainable. The bounded run used seed
20261116, batch size 1, two epochs/800 image exposures, AdamW (3e-4, weight
decay 1e-4), deterministic horizontal flips, gradient clipping at 5, and BCE +
soft Dice against weak rectangles. Training took 23.87 seconds; peak MPS driver
memory was 0.229 GiB. Train weak-target loss fell 1.1148→0.7417 and calibration
weak-target loss 1.0303→0.7161. These losses measure rectangle agreement only.

Checkpoint SHA-256:
`053a680d5aec0f7f4c58f3a7f0d6e3f105c450169ba765ae80f70ecec36a62bd`.

## Segmentation-to-detection protocol

Probabilities are thresholded, converted to 8-connected components, filtered by
component area and mapped to original 640×480 coordinates. Touching foreground
regions merge; fragments become separate detections; overlapping instances
cannot be separated by the binary target. Component confidence is mean
foreground probability.

Six predeclared mask-threshold/area settings were compared on calibration100
only. The selected setting was mask threshold 0.70, minimum area 4 resized
pixels, and confidence 0.88. It achieved calibration recall 0.6859 at 0.38
FP/image. The settings were then frozen for val600.

## Detection results

| Model on the same thermal val600 | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s RGB zero-shot | 0.6265 | 0.9571 | 0.7775 | 0.6935 | 0.9750 | 0.9812 | 0.9901 | 0.7550 |
| Frozen DINOv3 MVR RGB zero-shot | 0.2438 | 0.6634 | 0.0952 | 0.4038 | 0.7883 | 0.8216 | 0.7987 | **0.3400** |
| Thermal-adapted DINOv3 MVR | **0.4783** | 0.9406 | **0.3799** | **0.5813** | **0.9817** | **0.9953** | **0.9967** | **0.3950** |
| Lightweight thermal U-Net detection decoder | 0.3732 | 0.8366 | 0.2122 | 0.4928 | 0.8950 | 0.9906 | 0.9241 | 1.0767 |
| **Original U-Net, box supervised** | 0.3502 | 0.8693 | 0.1075 | 0.4287 | 0.9050 | 0.9390 | 0.9043 | **1.1100** |

The original U-Net produced 543 TP, 666 FP and 57 FN at the locked operating
point. Overall recall 95% Wilson CI is [0.8789, 0.9260]. Visibility recall and
intervals were: V20 200/213, 0.9390 [0.8984, 0.9640]; V40 274/303, 0.9043
[0.8659, 0.9325]; V70 29/35, 0.8286 [0.6732, 0.9190]; V100 40/49, 0.8163
[0.6864, 0.9002]. Lying recall was 215/231, 0.9307 [0.8905, 0.9569], and
standing recall 328/369, 0.8889 [0.8527, 0.9170]. COCO-size recall was 72/84
(0.8571) for small, 468/509 (0.9194) for medium and 3/7 (0.4286) for large.

The calibration-selected threshold does not transfer: val600 FP/image rises
from 0.38 to 1.11. A strictly non-deployable val-only diagnostic would require
confidence 0.925 to obtain recall 0.8967 at 0.4083 FP/image; this was not adopted
or used to claim success. AP75 remains very low regardless of the operating
threshold, indicating poor boundary/box geometry from rectangular weak
supervision and fragmented components.

## Runtime and qualitative analysis

U-Net-only median latency was 5.05 ms/image. A separate 100-image end-to-end
measurement including image decode, resize, U-Net and connected components was
11.28 ms median (29.65 ms p95, 88.7 FPS) with 0.151 GiB peak MPS driver memory.
These timings exclude W&B/network overhead.

The local gallery is under
`$LOGXY_ARTIFACT_ROOT/outputs/forestpersons_ir/original_unet_box_supervised_train400_e2_20261116/evaluation_cal100_val600_v2/gallery/`.
Correct cases are usually isolated high-contrast people. Failure cases show the
network activating on hot vegetation, ground and other thermal structures,
which fragment into multiple high-confidence boxes. The predicted regions are
not reliable person silhouettes and often reflect thermal saliency plus the
rectangular target bias.

## W&B provenance

All actual training/evaluation initialized online tracking before model work
and uploaded zero images, datasets, checkpoints or artifacts.

- smoke: `rejp8id7`
- training: `chrfw6qv`
- interrupted gallery-report evaluation: `azwqn1qh`
- authoritative evaluation: `5gt2hsnf`

The interrupted evaluation failed only on gallery list slicing after inference;
the bug was fixed and tested, and no checkpoint or metric was overwritten.

## Decision and recommendation

**NO-GO.** The box-supervised original U-Net fails FP/image ≤0.425, trails the
thermal-adapted DINOv3 detector in AP/AP75/AR/recall, and does not produce
credible person boundaries. The high recall does not compensate for 1.11
FP/image or AP75 0.1075.

Do not start Dino U-Net training from these rectangular targets. The next valid
segmentation step is to obtain author-provided masks or create a small,
governed, genuinely annotated mask subset with independent quality review. If
that becomes available, compare original U-Net and Dino U-Net on genuine Dice,
mask IoU/HD95 and derived detections. Without masks, continue treating the
thermal-adapted DINOv3 + FCOS MVR detector as the development reference.
