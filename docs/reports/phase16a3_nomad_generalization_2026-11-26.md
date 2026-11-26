# Phase 16A.3 — NOMAD cross-dataset generalization

**Date:** 2026-11-26
**Status:** **BLOCKED at official image acquisition; protocol PREPARED**

## Verified release

The official `ArtRuss/NOMAD` repository and linked Google Drive were inspected.
NOMAD is CC BY 4.0 RGB aerial imagery: 42,825 annotated 5472×3078 frames from
100 actors, five distances (10/30/50/70/90 m), 12 collection locations and
cross-season/weather metadata. The release has 43,487 person boxes because 662
frames contain additional people; one released frame has no annotation.

Visibility is visible-body percentage, quantized to upper-bound bins
10,20,...,100. A value of 20 means more than 10% and at most 20% of the body is
visible. Native R20/R40 is therefore supportable, but equivalence to
ForestPersons annotation practice is not assumed. Activities include Walking,
Hiding, Laying and Hiding (Laying); nine water actors additionally have
Walking/Swimming/Drowning intervals. The paper uses ten random folds of ten
actors for analysis, not a canonical released train/validation/test split.

## Metadata integrity and distribution

Four official JSON files were acquired outside Git and parsed successfully:

| File | Records | SHA-256 |
|---|---:|---|
| `annotations.json` | 42,825 | `ec29299e...ad13` |
| `metadata.json` | 100 | `c51b1408...fd06` |
| `activityLabels.json` | 100 | `f5f1fff4...aca9` |
| `activityLabels_waterRoutine.json` | 9 | `81050e55...4680` |

Detectron2 `bbox_mode=1` was verified as absolute XYWH and conversion to XYXY
is explicit. All ten visibility bins occur. Full-release median box size is
30×41 px and median normalized area is 0.0071%, confirming a severe measured
scale shift relative to ForestPersons; this is descriptive, not causal.

## Fixed bounded protocol

The full image release cannot fit safely in the available 24 GiB. A 1,000-image
subset was fixed from annotations before inspecting pixels or predictions:

- calibration200: Actors 001/002, Farm, 40 images per distance;
- evaluation800: Actors 006/021/039/041/078/079/084/096, one actor from each
  of eight non-Farm released location categories, 160 images per distance;
- per actor: round-robin native visibility sampling, seed 20261126;
- calibration/evaluation are actor- and released-location-disjoint.

Evaluation has 804 boxes. Native visibility counts 10 through 100 are
85/80/76/81/81/84/79/76/82/80. Primary activities are Hiding 455, Walking 158,
Hiding-Laying 146 and Laying 41. This is a deterministic representative subset,
not a full NOMAD benchmark or official split; location metadata does not prove
physical scene independence. Frozen manifests remain local outside Git.

## Acquisition blocker

The official Drive hierarchy and all selected file IDs were resolved. The first
selected image, `Actor001_a10_f0114.jpg`, returned Google's `Quota exceeded`
HTML on eight fresh official-download attempts. Official ten-actor ZIPs were
also quota-blocked and are too large for safe extraction with current free
space. No image completed download. No unofficial mirror or resized derivative
was substituted, preserving source image quality and provenance.

Consequently no inference, target calibration, W&B run or metric was produced.
Unavailable metrics are not zero.

## Locked evaluation after access recovers

Canonical single-scale source operating points remain primary: YOLO11s 0.04,
Frozen MVR 0.59, LoRA MVR 0.59 and RT-DETR-L 0.26. RT-DETR is contextual
because its source budget is train400. Calibration200 may select a separately
reported target threshold at 0.425 FP/image; evaluation800 remains protected.
Metrics will include AP/AP50/AP75/AR@100, precision, recall, FP/image, native
visibility/distance/activity/size recall, IoU diagnostics, latency and MPS
memory. Online W&B group `phase16a3_nomad_generalization` is mandatory.

NOMAD remains useful for future Domain Adaptation because it exposes native
visibility and actor/sequence metadata, unlike SARD/POP, but adaptation must
not begin before the protected evaluation images are acquired and frozen.

## Resume acquisition

```bash
source /Users/canberk/Desktop/LogXY/.venv-dinov3/bin/activate
cd "/Users/canberk/Documents/LogXY Project"
PYTHONPATH=src python scripts/prepare_phase16a3_nomad.py \
  --annotations /Users/canberk/Desktop/LogXY/data/nomad_phase16a3/official_annotations/annotations.json \
  --metadata /Users/canberk/Desktop/LogXY/data/nomad_phase16a3/official_annotations/metadata.json \
  --activity-labels /Users/canberk/Desktop/LogXY/data/nomad_phase16a3/official_annotations/activityLabels.json \
  --water-activity-labels /Users/canberk/Desktop/LogXY/data/nomad_phase16a3/official_annotations/activityLabels_waterRoutine.json \
  --data-root /Users/canberk/Desktop/LogXY/data/nomad_phase16a3 \
  --manifest-dir /Users/canberk/Desktop/LogXY/data/nomad_phase16a3/manifests_v3 \
  --download
```

`manifests_v2` is the frozen Phase 16A.3 split and must not be regenerated.

## Validation

Four NOMAD parser/selection tests and eight related Phase 15 dataset tests
passed. The maintained repository suite passed 543 tests with 3 skips. Python
compilation, JSON/CSV parsing, registry-width validation, secret scanning and
`git diff --check` passed. The first broad test attempt used the environment's
standalone `pytest` entry point and collected with the base interpreter; it was
discarded and rerun correctly as the activated environment's
`python -m pytest` with `PYTHONPATH=.:src`.
