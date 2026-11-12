# RGBTDronePerson bounded Full-MVR FCOS Fusion pilot

Date: 2026-11-04
Decision: **NO-GO for full 4,900-image scaling**

## Protocol

This bounded pilot used 400 official-train pairs for head adaptation and 100
disjoint official-train pairs for operating-point calibration. Nine candidate
training pairs were rejected because their paired pHash distance to calibration
was at most 8. Calibration and training filenames do not overlap.

The primary evaluation contains 1,172 official-validation pairs after removing
the 53 strong train-near-duplicate pairs identified before training. It is
**near-duplicate-filtered, not verified scene-disjoint**. The complete 1,225
official-validation set is reported only as a diagnostic.

The task merges person, rider, and crowd into one human-region class. Uncertain
boxes are classification/evaluation ignore regions. The single zero-width box
is filtered. Boxes for the three 630x500 annotation canvases retain their
top-left coordinates on the decoded 640x512 images and are clipped only to the
actual image boundary. No original annotation is changed.

All arms use the frozen DINOv3 ViT-S/16 encoder, trained frozen Full-MVR
readout over layers 3/6/9/12, and the shared FCOS architecture at short-side
672. The trained ForestPersons FCOS state initializes every arm identically
(SHA-256 state digest
`8d25c2531f05fc3e36b863a0fd92542293a0cc69ad328f4e20d9a81ca6466749`),
then each FCOS head receives two matched epochs over the 400-pair pilot. This
is documented RGB-origin transfer initialization, not a native thermal model.

The 5x5 local window covers +/-32 resized pixels, slightly above the audited
30.59-pixel p95 RGB/thermal displacement. Fusion selects the best RGB cosine
match per thermal-reference patch and bounds its contribution to at most 0.5;
non-positive correspondence gives an exact thermal-only fallback. No
validation result tunes this rule.

## Primary near-duplicate-filtered result

Thresholds were selected independently per arm on calibration only, under the
FP/image <=0.425 target.

| Arm | Threshold | AP | AP50 | AP75 | AR@100 | Recall | Precision | FP/image | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thermal | 0.43 | 0.00053 | 0.00295 | 0.00009 | 0.02018 | 0.00301 | 0.0748 | 0.3695 | 35 / 433 / 11,606 |
| RGB to thermal | 0.40 | 0.00017 | 0.00085 | 0.00003 | 0.01372 | 0.00077 | 0.0150 | **0.5051** | 9 / 592 / 11,632 |
| Local-window Fusion | 0.44 | 0.00110 | 0.00625 | 0.00009 | 0.02892 | 0.00558 | 0.1199 | 0.4070 | 65 / 477 / 11,576 |

RGB-to-thermal failed the locked FP budget despite satisfying it on the small
calibration set. Thermal and Fusion satisfied the budget. Against thermal,
Fusion recovered 40 GT regions, lost 10, and gained 30 net detections. The
absolute improvements were only +0.00058 AP, +0.00329 AP50, +0.00874 AR@100,
and +0.00258 recall. AP75 was effectively unchanged.

Category recall at the locked operating point:

| Arm | Person | Rider | Crowd |
|---|---:|---:|---:|
| Thermal | 0.00185 | 0.01109 | 0.00247 |
| RGB to thermal | 0.00023 | 0.00444 | 0.00062 |
| Local-window Fusion | 0.00357 | 0.02071 | 0.00371 |

The extremely low absolute performance is consistent with the dataset's tiny
targets (validation median box approximately 9x14 pixels) being smaller than a
single stride-16 patch in at least one dimension. This bounded result tests the
Fusion hypothesis; it is not a competitive RGBTDronePerson detector.

## Complete official-validation diagnostic

On all 1,225 validation pairs, thermal/Fusion recall was 0.00242/0.00463,
AR@100 0.01718/0.02506, AP 0.00046/0.00097, and FP/image 0.3657/0.4049.
Fusion recovered 42 regions and lost 10 relative to thermal. The conclusion is
unchanged; these values are diagnostic because likely cross-split sequence
leakage remains.

## Runtime and resources

- Feature preparation: 898.4 s for 1,725 pairs (0.521 s/pair), including two
  frozen DINOv3 forwards, three Full-MVR readouts, local matching, and cache I/O.
- Cache size: 8.1 GiB.
- Observed MPS driver allocation after preparation: 1.40 GB. This PyTorch build
  lacks the MPS peak-memory API, so this is an observed allocation, not a
  guaranteed peak.
- Training: 30.5 s thermal, 21.8 s RGB-to-thermal, and 20.3 s Fusion; 200
  optimizer steps per arm.
- Cached-head evaluation: approximately 10.5-11.9 ms/image. This excludes DINO
  feature extraction and therefore is not end-to-end latency.

## Decision

**NO-GO for full 4,900-image training under this architecture.** Fusion
improved the weak thermal pilot and met the FP budget, but did not meet the
predeclared GO requirement of +0.015 AP/AR@100 or +0.02 recall. AP75 did not
improve meaningfully. Scaling the same stride-16 frozen pipeline would be an
expensive response to a representation-resolution limitation rather than
evidence-based Fusion development.

The next defensible Phase 4 action is to obtain a dataset/protocol with
verified scene grouping and sufficiently resolved person targets, or to seek
explicit approval for a tiny-object-capable common detection representation.
Do not tune the present validation set or expand this pilot automatically.

## Reproducibility

- Configuration: `configs/rgbtdroneperson_full_mvr_fusion_pilot_20261104.json`
- Implementation: `src/forestpersons/rgbt_fusion.py` and
  `scripts/run_rgbtdroneperson_fusion_pilot.py`
- Focused tests: `tests/test_rgbt_fusion.py` (4 passed)
- Outputs:
  `/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/full_mvr_fusion_pilot_20261104/`
- Machine-readable results: `evaluation/metrics.json` and
  `evaluation/metrics.csv`

Commands executed:

```bash
PYTHONPATH=src /Users/canberk/Desktop/LogXY/.venv-dinov3/bin/python \
  scripts/run_rgbtdroneperson_fusion_pilot.py prepare --device mps
PYTHONPATH=src /Users/canberk/Desktop/LogXY/.venv-dinov3/bin/python \
  scripts/run_rgbtdroneperson_fusion_pilot.py train --device mps
PYTHONPATH=src /Users/canberk/Desktop/LogXY/.venv-dinov3/bin/python \
  scripts/run_rgbtdroneperson_fusion_pilot.py evaluate --device mps
```
