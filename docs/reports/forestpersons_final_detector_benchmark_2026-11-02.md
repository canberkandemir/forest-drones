# Final ForestPersons detector benchmark consolidation

Date: 2026-11-02
Status: **COMPLETED — saved-prediction consolidation**

## Scope and provenance

This report compares the strongest saved YOLO11s, Frozen Full-MVR FCOS and
LoRA Full-MVR FCOS predictions on the same ForestPersons holdout1200 manifest:
1,200 images and 1,461 GT people (visibility 20/40/70/100:
341/330/343/447). The manifest SHA-256 is
`9278dc1f0f873fb3bc3392513831cc0d038b72eeb8445604705d9598ff9dd615`.
It has zero exact-image/SHA overlap with train5000, calibration200 and val600,
but all 50 sequence folders overlap protected manifests. It is therefore
image-disjoint, not scene-disjoint, and has been examined by previous studies.
This is a retrospective matched consolidation, not a new independent test.

| Model | Checkpoint | SHA-256 |
|---|---|---|
| YOLO11s | `outputs/yolo11_finetune/.../weights/best.pt` | `cf30fae2...cf896` |
| Frozen Full-MVR | `outputs/dinov3_mvr/frozen_vs_lora/train5000_frozen_mvr_cont_e2_seed20261012/final.pt` | `6843d1d5...6796` |
| LoRA Full-MVR | `outputs/dinov3_mvr/frozen_vs_lora/train5000_lora_r4_qv_mvr_cont_e2_seed20261012/final.pt` | `67cca34f...7400` |

No inference was rerun. All three saved prediction files cover all 1,200
images. Evaluation uses identical GT, COCO AP (IoU 0.50:0.95), AR@100 and
one-to-one IoU-0.50 operating-point matching.

## Operating points

YOLO uses its calibration200-locked 0.425-target threshold `0.04`. The MVR
calibration-0.425 threshold (`0.57`) had already been documented to transfer
above the ceiling. This final compliant table therefore uses the previously
published conservative calibration-0.35 threshold `0.59` for both MVR arms;
it was not selected or retuned during this consolidation. Because holdout1200
has already been inspected, these should not be interpreted as fresh unbiased
model-selection results.

## Matched benchmark

| Model | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | R70 | R100 | FP/image | IoU>=.75 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | **0.5710** | **0.9027** | **0.6247** | **0.6373** | **0.9062** | **0.7859** | **0.8818** | **0.9475** | 0.9843 | **0.3367** | **1012/1461** |
| Frozen MVR | 0.3628 | 0.8133 | 0.2741 | 0.4823 | 0.8371 | 0.6305 | 0.7758 | 0.9067 | **0.9866** | 0.3750 | 657/1461 |
| LoRA MVR | 0.3660 | 0.8199 | 0.2657 | 0.4838 | 0.8392 | 0.6452 | 0.7818 | 0.9038 | 0.9799 | 0.3933 | 648/1461 |

All displayed operating points satisfy FP/image <=0.425. AP/AR and IoU>=.75
coverage use the complete saved ranked post-NMS predictions and do not depend
on the displayed confidence threshold. Candidate coverage is diagnostic:
YOLO's saved floor is 0.001, while top-300 MVR outputs have effective floors
near 0.095, so pre-NMS opportunity is not compared here.

## Paired detections and visibility failures

| Pair | Both | First only | Second only | Neither |
|---|---:|---:|---:|---:|
| YOLO / Frozen MVR | 1,168 | 156 | 55 | 82 |
| YOLO / LoRA MVR | 1,174 | 150 | 52 | 85 |
| Frozen / LoRA MVR | 1,202 | 21 | 24 | 214 |

YOLO-versus-LoRA exclusive detections by visibility:

| Visibility | Both | YOLO only | LoRA only | Neither |
|---:|---:|---:|---:|---:|
| 20 | 194 | 74 | 26 | 47 |
| 40 | 245 | 46 | 13 | 26 |
| 70 | 304 | 21 | 6 | 12 |
| 100 | 431 | 9 | 7 | 0 |

LoRA retains complementary detections, including 39 visibility-20/40 people
missed by YOLO, but it misses 120 low-visibility people detected by YOLO. The
largest remaining gap is high-IoU localization: YOLO exceeds LoRA by 0.3589
AP75 and covers 364 more GT at IoU>=0.75. It also has +0.1408 R20, +0.1000 R40
and lower FP/image. This confirms that the DINOv3 gap is not merely threshold
selection; box localization and localization-aware confidence remain dominant.

## Historical results that are not directly comparable

- The familiar val600 results use a different 600-image selected subset; some
  operating thresholds were selected on val600 and are exploratory.
- The ForestPersons paper uses the full official train/validation/test splits,
  different detector variants and longer schedules. Its DINO detector is
  DETR-family DINO, not the DINOv3 representation backbone.
- Selective Fusion B uses this same holdout but is a fused operating mode, not
  one of the three standalone detectors; it is excluded from the core table.

## Recommendation

The one prioritized next direction is a **predeclared, multi-seed longer LoRA
Full-MVR adaptation study with scene-grouped calibration/evaluation**, keeping
train5000 and the architecture fixed. Current LoRA training is only a two-epoch
continuation and gives small low-visibility gains but inconsistent AP75. This
tests whether adapter optimization is undertrained before another architecture
is introduced. It must use new scene groups or cross-sequence folds, at least
three seeds, and locked thresholds. GO requires AP75 +0.03, AR@100 +0.015 and
R20 +0.03 over matched Frozen controls, FP/image <=0.425, and no AP or R40
regression greater than 0.01. Do not repeat completed FPN, stride-8,
high-resolution, IoU-loss, central-top4, quality-head, box-scale or anomaly
experiments.

Artifacts:

- evaluator: `scripts/consolidate_forestpersons_detector_benchmark.py`
- metrics: `outputs/benchmark/forestpersons_final_detectors_holdout1200_20261102/summary.json`
- table: `outputs/benchmark/forestpersons_final_detectors_holdout1200_20261102/benchmark.csv`
- paired GT outcomes: `outputs/benchmark/forestpersons_final_detectors_holdout1200_20261102/per_gt.csv`
