# ForestBelongings false-positive supervisor experiment

Date: 2026-11-16
Status: **BLOCKED — NO IMAGE PAYLOAD AND USE AUTHORIZATION NOT RECORDED**

## Verified local state

The authenticated Hugging Face cache contains revision
`380f4c82be633135bd73dcc477efa928d5738842`, README/license metadata, and four
COCO JSON files only (12 MiB total). No ForestBelongings JPEG is present under
the Hugging Face cache, LogXY data root, or Downloads.

The annotations verify 31,897 RGB images, 40,527 total annotations and seven
categories: `person`, `clothes`, `hat`, `gloves`, `bag`, `shoes`, and `etc`.
The complete validation split is 4,486 images/35 exact sequence IDs with 6,399
annotations. Boxes are positive and image references are internally valid;
696 dataset-wide `iscrowd=1` annotations are ignore regions. Exact sequence
IDs are split-disjoint, but a date/team/Valley Spot1 descriptor spans train and
validation, so physical-scene independence remains unverified.

## Why numerical detector results were not produced

The official images are required to run YOLO11s or DINOv3 and to visually
review ambiguous detections. The minimum unbiased payload remains the full
validation image slice, approximately 1.38 GB; category-targeted downloading
would bias confusion rates. In addition, the repository is CC BY-NC-SA 4.0
with additional non-commercial trained-system restrictions. The project has a
recorded ForestPersonsIR permission confirmation, but no equivalent recorded
ForestBelongings intended-use clearance. A supervisor research priority does
not independently establish that legal permission.

Consequently, no images were downloaded, no detector inference was run, no
W&B run was created, and no numerical false-positive rates were invented.

## Annotation limitation and executable protocol after clearance

Person annotations exist but are sparse (254 scored boxes across all splits).
The JSON alone cannot prove that every visible person is exhaustively labeled.
The approved analysis must therefore keep three mutually exclusive outcomes:

1. confirmed person TP by one-to-one IoU≥0.50 matching;
2. unmatched prediction overlapping one scored belonging category at IoU≥0.30,
   subject to manual person/ambiguity review;
3. ambiguous/other prediction, never counted as confirmed belongings confusion.

Crowd/ignore overlaps are excluded. Per-category confidence distributions and
sequence-bootstrap uncertainty are reported. Existing ForestPersons thresholds
remain fixed; ForestBelongings is not used for threshold tuning.

Hard-negative training is **not justified** until image review verifies
belonging-only regions and person-label completeness. Unannotated image regions
must not be assumed person-free. If clearance is recorded, the next bounded
step is download and checksum validation of `annotations/val.json` plus all
4,486 validation JPEGs, followed by unchanged YOLO11s and Frozen Full-MVR
cross-dataset inference under W&B group `supervisor_priority_forestbelongings`.

## Decision

**BLOCKED, not NO-GO.** The scientific attribution protocol is ready, but the
required image payload and explicit intended-use authorization are absent.
There is no defensible hard-negative experiment at the current evidence level.
