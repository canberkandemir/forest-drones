# Phase 10D verified hard-negative learning and false-positive reduction

Date: 2026-11-19

Status: **DEVELOPMENT DATA AND REVIEW PACKAGES COMPLETED / SUPERVISED FILTER BLOCKED PENDING INDEPENDENT HUMAN LABELS**

## Phase 10C review verification

The preserved Phase 10C store contains all 60 cases. All are labeled
`confirmed_belonging_false_positive` by reviewer `canberk`. Provenance is
preserved: 54 rows came from one `bulk_select_all` operation, five are
`individual_legacy`, and one is an `individual_correction`. Timestamps span
2026-11-19 07:59:06–08:19:53 UTC. There are no missing, duplicate, or
conflicting records. The bulk operation is one user decision and is not
reported as 54 individual visual verifications.

These 60 selected cases remain part of the protected Phase 10B 1,179-image
partition (manifest SHA-256
`3f5852b7a5caf95714e23b7b44856a7d28db269f51e2879f6b76a002fae1935a`).
They are retained for descriptive/protected evaluation only and were not used
for fitting, feature selection, calibration, or model selection.

## Independent development data

Only the minimum required official-training payload was acquired from the
authenticated ForestBelongings revision
`380f4c82be633135bd73dcc477efa928d5738842`: 539 readable JPEGs totaling
565,150,045 bytes. Dimensions and paths match the COCO metadata; there are no
symlinks or missing files. Original images and annotations were not modified.

| Partition | Images | Person boxes | Belonging boxes | Sequences | Acquisition groups |
|---|---:|---:|---:|---:|---:|
| Training | 325 | 40 | 501 | 4 | 2 |
| Calibration | 169 | 10 | 352 | 3 | 1 |
| Development evaluation | 45 | 17 | 126 | 1 | 1 |

The four acquisition descriptors are disjoint from one another and from all
protected primary-evaluation acquisition groups. The combined manifest SHA-256
is `67bf035de93f0f95a466c6464570c4bb1eb7ac04aa4ff9eee3bb6f44f6b0d4e4`.
This is metadata-derived acquisition-group isolation, not author-verified
physical scene independence.

## Candidate generation and fixed-threshold reference

Unchanged checkpoints generated candidates at floor 0.001, NMS IoU 0.50 and
top-300. Historical operating thresholds were then evaluated on the combined
539-image development pool. Overlap with released GT remains an automatic
attribution and is not a human false-positive label.

| Model | Threshold | Person TP / GT | Recall | Belonging-overlap review candidates |
|---|---:|---:|---:|---:|
| Frozen-MVR | 0.59 | 10 / 67 | 0.1493 | 458 |
| LoRA-MVR | 0.59 | 10 / 67 | 0.1493 | 456 |
| YOLO11s | 0.04 | 14 / 67 | 0.2090 | 280 |

The raw saved candidate counts were 40,907 Frozen, 40,914 LoRA and 7,284
YOLO. Frozen/LoRA/YOLO inference took 0.4573/0.4723/0.0298 seconds per image
and peaked at 1.628/1.628/0.158 GiB MPS driver allocation. These are detector
inference measurements, not secondary-filter overhead.

## Human-review packages

Three local-only packages were created from mutually isolated groups:

| Package | Source images | Selected cases | Selected images | Human-reviewed |
|---|---:|---:|---:|---:|
| Training | 325 | 120 | 96 | 0 |
| Calibration | 169 | 60 | 43 | 0 |
| Development evaluation | 45 | 60 | 36 | 0 |

Selection is deterministic round-robin sampling over detector, automatic
outcome, belonging category, low/medium/high confidence, and detector
agreement. At most three candidates are selected per image. Packages include
person-overlap candidates, belonging overlaps, other/ambiguous candidates,
different confidence ranges, and model agreement/disagreement. Every row is
marked `unreviewed`; automatic suggestions are explicitly not human labels.
The original images, predictions, and review galleries remain outside Git.

Run each package separately, changing the port as needed:

```bash
cd "/Users/canberk/Documents/LogXY Project"
PYTHONPATH=src /Users/canberk/Desktop/LogXY/.venv-dinov3/bin/python \
  scripts/serve_forestbelongings_review.py \
  --package-dir /Users/canberk/Desktop/LogXY/outputs/forestbelongings/phase10d_development_20261119/review_packages/training \
  --reviewer canberk --host 127.0.0.1 --port 8766
```

Calibration and development-evaluation packages are the sibling directories
`calibration` and `development_evaluation`. Review packages must not be merged;
related candidates remain in their assigned acquisition partition.

## Filter status and integrity decision

Verified independent training labels are currently **0 positive and 0
negative**. The automatic person/belonging overlaps cannot substitute for
human review, and Phase 10C protected labels cannot fill the gap. Therefore:

- logistic regression was not fitted;
- the MLP and feature ablations were not run;
- no calibration threshold was selected;
- no ForestPersons filtered comparison was run;
- no protected 1,179-image filter evaluation was run;
- belonging suppression, recall/R20/R40 change, and filter overhead are not
  available.

The implemented candidate feature baseline uses only inference-time confidence
and box geometry (normalized width/height, log area, log aspect ratio), with
training-only normalization and calibration-only threshold selection. The
LoRA/Frozen checkpoints remain unchanged. A split-aware guard treats COCO IDs
as official-split scoped, while legacy Phase 10C cases default to protected
validation provenance.

## W&B and execution provenance

Actual inference and evaluation used mandatory online W&B project `logxy`,
group `phase10d_hard_negative_filtering`, with zero media/artifact uploads.

- inference: `q1cv1emw` Frozen, `8dzo7d6g` LoRA, `gbytib26` YOLO;
- evaluation: `e99fmukd` Frozen, `3c87yhl2` LoRA, `az774e40` YOLO.

An initial YOLO attempt in the DINO environment failed because `ultralytics`
was absent (`lu1v9m2h`); the successful retry used the preserved YOLO virtual
environment without installing or changing dependencies.

## Validation

Focused review, partition, feature, normalization, classifier-inference and
threshold tests passed (22/22). The maintained repository suite passed with
479 tests and 3 skips. `src`, `scripts`, and `tests` compiled successfully;
JSON/JSONL/CSV validation and `git diff --check` passed. The protected manifest
and all three detector checkpoint SHA-256 values still match their recorded
values. An unscoped root-level pytest collection was not treated as the
maintained suite because vendor DEIMv2 and exploratory YOLO scripts require
optional `tensorboard`/`ultralytics` dependencies in the DINO environment.

## Limitations and next dependency

ForestBelongings released person annotations may be incomplete, and the review
sample is deliberately stratified rather than population-random. The next
dependency is human review of the isolated training and calibration packages,
with both genuine person positives and confirmed belonging-related negatives.
Only after both classes and multiple acquisition groups are represented should
the logistic baseline be fitted. The development-evaluation package must stay
untouched until features and threshold are frozen. Phase 10D stops here and
does not proceed to Phase 11.
