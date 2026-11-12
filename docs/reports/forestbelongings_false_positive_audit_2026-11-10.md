# ForestBelongings person false-positive audit design

Date: 2026-11-10
Status: **PREPARED / ACCESS VERIFIED / BLOCKED BY LICENSE-USE CONFIRMATION**

## Objective and fixed models

Evaluate unchanged YOLO11s train5000 and Frozen Full-MVR FCOS person detectors
on the official ForestBelongings validation/test images. Use their existing
ForestPersons calibration-selected confidence thresholds; do not tune on the
ForestBelongings test split. This is cross-dataset error attribution, not a
multiclass detector experiment.

## One-to-one attribution protocol

1. Match predictions to `person` GT one-to-one at IoU 0.50.
2. Exclude predictions overlapping released `iscrowd=1` ignore regions under a
   predeclared ignore rule.
3. For each remaining false positive, compute overlap with every scored
   belonging category. Primary attribution is maximum IoU ≥0.30; predicted
   center-inside-belonging is reported only as a sensitivity analysis.
4. Assign exactly one category by highest IoU. Everything else is `other FP`.
5. Report detector/category counts, FP/image, confidence distributions, image
   examples and bootstrap uncertainty by sequence. Never call proximity alone
   a belongings confusion.

The 254 released person boxes support ordinary person TP/FN metrics but are too
sparse to turn this into a new person benchmark without sequence-aware
uncertainty. Empty frames are retained. The official sequence split prevents
exact frame-neighbor leakage and must not be replaced with a random image split.
Physical scene independence remains unverified: the same date/team/Valley Spot1
descriptor appears under train and validation sequence IDs.

## Existing reusable code

`scripts/analyze_yolo_dinov3_paired_errors.py`, canonical one-to-one matching in
`src/forestpersons/evaluation.py`, and saved-detector COCO prediction exporters
cover most mechanics. Only a small category-attribution layer and gated COCO
loader are missing. No detector training is needed.
Authenticated metadata establishes that the minimum unbiased bounded payload is
the complete validation slice: `annotations/val.json` plus 4,486 images in 35
sequences (about 1.38 GB). No image payload has been downloaded.

## Existing subgroup metadata

Current RGB ForestPersons annotations support pose `standing/sitting/lying`,
visibility 20/40/70/100, seasons `summer/winter/fall`, weather `clear/rain`, and
places `forest/valley/road`. They do **not** contain a `walking` pose. Existing
paired-error code already groups saved predictions by pose, visibility, season,
weather and place, so subgroup analysis should extend that code rather than
create another evaluator.
