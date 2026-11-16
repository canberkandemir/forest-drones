# ForestPersonsIR segmentation-annotation feasibility

Date: 2026-11-16
Status: **COMPLETED AUDIT — BOX-SUPERVISED BASELINE SUPPORTED; GENUINE SEGMENTATION BLOCKED**

## Verified development data

The existing bounded ForestPersonsIR development dataset was inspected without
reading or evaluating the previously observed independent test sequences
055/076/084.

| Split | Images | Boxes | Sequence(s) | Visibility 20/40/70/100 | Pose standing/lying |
|---|---:|---:|---|---:|---:|
| train | 400 | 1,109 | 060 | 326/656/67/60 | 771/338 |
| calibration | 100 | 191 | 056 | 43/116/8/24 | 146/45 |
| validation | 600 | 600 | 052, 073, 077 | 213/303/35/49 | 369/231 |

The three sequence sets have zero overlap. All 1,100 selected files are
readable 640×480 RGB JPEGs whose three stored channels are equal; they encode
8-bit thermal intensity with an observed range of 6–255. The model may consume
one luminance channel without inventing RGB information.

## Annotation verdict

The 1,900 development annotations contain bounding boxes, unique annotation
IDs, pose (`standing` or `lying`), and visibility (20/40/70/100). They contain
zero non-empty `segmentation` entries and no mask, polygon, or RLE fields.
Instance boxes are distinguishable by annotation ID, but no pixel-level
instance extent or overlap ordering is available.

Therefore:

- genuine supervised person segmentation is **not supported**;
- Dice, mask IoU, mIoU, or HD95 against real person boundaries cannot be
  reported;
- a small genuine-mask subset does not exist in the accessible local release;
- author-provided masks or a separately governed manual annotation effort would
  be required for genuine segmentation research.

## Approved weak-supervision interpretation

The bounded baseline constructs a binary union of resized annotation
rectangles. This is explicitly a **box-supervised original U-Net research
baseline**, not standard supervised segmentation. Rectangle interiors include
background, touching/overlapping boxes merge in the binary target, and the
model may learn box geometry rather than visible human boundaries.

Weak-target BCE/Dice may be used only as an optimization diagnostic. Scientific
evaluation uses connected components converted back to original-image boxes and
the established person-detection protocol. Proposal parameters and confidence
are selected on calibration100 only; val600 remains development evaluation and
the locked independent test is excluded.
