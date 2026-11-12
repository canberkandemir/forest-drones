# ForestPersons paper alignment and DINOv3 MVR localization audit

**Date:** 2026-10-28
**Status:** Completed, analysis only
**Scope:** ForestPersons val600 (600 images, 749 ground-truth people); no training or inference

## Conclusion

The dominant project limitation is **box localization quality**, followed by weak
localization-aware score ranking. It is not a confirmed coordinate-transform or
target-assignment bug. Frozen and LoRA MVR retain excellent candidate coverage at
IoU 0.50 (704/749 and 702/749 GT), but only 323/749 and 340/749 GT have a saved
candidate at IoU 0.75. YOLO11s reaches 501/749. The MVR score/IoU Spearman
correlations are only 0.205 and 0.209, versus 0.667 for YOLO11s.

The one recommended next experiment is a **matched decoupled FCOS tower test**:
split the current shared convolutional tower into independent classification and
regression/centerness towers, clone the trained shared-tower weights into both,
and change nothing else. Run a two-epoch train5000 cached-feature continuation
against an unchanged control. This directly tests task interference in the current
non-canonical shared tower without combining assignment, loss, resolution, or
scoring changes.

## 1. Paper protocol versus project protocol

The source paper is *ForestPersons: A Large-Scale Dataset for Under-Canopy
Missing Person Detection* (ICLR 2026), stored locally at
`$LOGXY_ARTIFACT_ROOT/docs/papers/3-forestpersons.pdf`.

| Item | Published benchmark | This project audit |
|---|---|---|
| Training data | Official train: 67,686 images, 145,816 annotations | Selected train5000 |
| Evaluation data | Official val: 18,243/37,395; test: 10,553/20,867 | Selected val600: 600/749 |
| Split construction | Sequence-level difficulty split | Selected balanced pilot subset |
| Main metrics | AP and AR averaged over IoU 0.50:0.05:0.95; AP50/AP75 | Same COCO-style AP/AR implementation plus threshold-specific IoU-0.50 metrics |
| Area ranges / maxDets | Not explicitly documented in the paper | AR@100 explicitly uses maxDets=100 |
| Preprocessing / NMS | Framework defaults; exact values not reported | Short side 672, patch-grid rounding, score threshold, top-300, NMS 0.50 |
| Operating recall | Not reported as a fixed-confidence benchmark | One-to-one IoU 0.50 recall at documented thresholds |

The project's numbers are therefore pilot results and cannot be interpreted as a
reproduction of the full-split paper benchmark. Standard COCO conventions define
AP over IoU 0.50:0.95 and AR at specified max detections, but undocumented paper
settings must not be filled in by assumption.

### Verified published Table 3 values (%)

| Detector | Val AP | AP50 | AP75 | AR | Test AP | AP50 | AP75 | AR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv11 | 65.3 | 95.4 | 76.6 | 71.5 | 65.6 | 93.4 | 75.6 | 71.7 |
| Faster R-CNN | 64.2 | 95.6 | 76.5 | 69.6 | 64.4 | 92.7 | 75.4 | 70.0 |
| Deformable R-CNN | 65.0 | 94.7 | 78.5 | 70.0 | 66.3 | 93.4 | 77.5 | 71.3 |
| DETR | 55.3 | 93.0 | 59.9 | 68.0 | 53.9 | 88.7 | 59.4 | 67.9 |
| DINO detector | 59.9 | 91.7 | 69.1 | 70.1 | 65.3 | 94.0 | 76.2 | 77.7 |

The paper's **DINO detector** is the DETR-family object detector implemented with
detrex. It is unrelated to the DINOv3 representation backbone used here. The
paper's YOLOv11 experiment uses the nano variant and 100 epochs, unlike the
project's YOLO11s train5000 pilot.

## 2. Saved-artifact comparison on identical val600 images

| Model | AP | AP50 | AP75 | AP50−AP75 | AR@100 | Fixed recall | FP/image | R20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | 0.5541 | 0.8941 | 0.5687 | 0.3254 | 0.6339 | 0.9039 @ 0.05 | 0.3467 | 0.7701 |
| Frozen Full MVR-FCOS | 0.3533 | 0.8082 | 0.2362 | 0.5720 | 0.4846 | 0.8505 @ 0.58 | 0.4167 | 0.6264 |
| LoRA Full MVR-FCOS | 0.3652 | 0.8144 | 0.2722 | 0.5421 | 0.4873 | 0.8531 @ 0.59 | 0.4000 | 0.6552 |

The large MVR AP50-to-AP75 gaps are the clearest signal that boxes often identify
the correct person but do not fit tightly enough for high-IoU evaluation.

### Recall ceiling versus IoU (AR, maxDets=100)

| IoU | YOLO11s | Frozen MVR | LoRA MVR |
|---:|---:|---:|---:|
| 0.50 | 0.9519 | 0.9399 | 0.9372 |
| 0.60 | 0.8985 | 0.8278 | 0.8318 |
| 0.70 | 0.7677 | 0.6035 | 0.5888 |
| 0.75 | 0.6689 | 0.4312 | 0.4539 |
| 0.85 | 0.4299 | 0.1162 | 0.1308 |
| 0.95 | 0.0641 | 0.0027 | 0.0013 |

### Localization geometry

| Model | Mean best IoU | GT with IoU≥.50 | GT with IoU≥.75 | Median center error / GT diagonal | Median abs log-width error | Median abs log-height error |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11s | 0.7810 | 713 | 501 | 0.0344 | 0.0666 | 0.0570 |
| Frozen MVR | 0.7132 | 704 | 323 | 0.0561 | 0.1287 | 0.0976 |
| LoRA MVR | 0.7142 | 702 | 340 | 0.0566 | 0.1283 | 0.0921 |

For visibility 20, the IoU≥0.75 counts are 82/174 for YOLO, 41/174 for Frozen
MVR, and 49/174 for LoRA MVR. For visibility 40 they are 89/170, 54/170, and
57/170. Occlusion worsens the problem, but the MVR localization deficit remains
at every visibility.

Project-specific size bins show the same pattern. For boxes with maximum side
below 96 pixels, IoU≥0.75 coverage is 55/120 for YOLO, 35/120 for Frozen MVR,
and 32/120 for LoRA MVR. COCO area bins are not informative here: val600 contains
only one COCO-small object, 210 medium, and 538 large objects in original-image
coordinates.

### Fixed-operating-point miss decomposition

| Model | Detected | Localization miss (best IoU < .50) | Confidence miss (IoU ≥ .50 below threshold) | No meaningful saved candidate |
|---|---:|---:|---:|---:|
| YOLO11s | 677 | 23 | 36 | 13 |
| Frozen MVR | 637 | 45 | 67 | 0 |
| LoRA MVR | 639 | 47 | 63 | 0 |

These are observations from saved post-processing outputs. They cannot identify
whether a candidate was removed specifically by pre-NMS top-k or NMS. Earlier raw
FCOS-candidate studies already established those stage-specific losses.

### Non-deployable localization oracle

A diagnostic oracle snapped each saved candidate with IoU≥0.10 to its best GT,
while preserving candidate scores, duplicate/background candidates, and maxDets.
It raises Frozen/LoRA MVR AP to 0.9027/0.9120 and AR@100 to 1.0. This is an
optimistic GT-assisted upper bound, not a usable detector. It confirms abundant
candidate coverage and isolates box quality as a major opportunity; it does not
prove that a learned regressor can attain that bound.

## 3. FCOS correctness audit

| Component | Verified implementation | Finding |
|---|---|---|
| Resize/scaling | Short side 672; both dimensions rounded to patch multiples; separate `scale_x`/`scale_y` restored | No bug found |
| Feature geometry | Stride 16; centers at `(index + 0.5) * stride` | Synthetic round trips pass |
| LTRB targets | Positive distances divided by stride; softplus distances decoded × stride | Consistent |
| Assignment | Inside-box + 1.5-stride center sampling; smallest-area tie break; nearest-center fallback for tiny GT | No correctness bug found; single-scale limitation remains |
| Centerness | Canonical LTRB min/max target; inference score `sqrt(class * centerness)` | Correct but can suppress occluded/offset positives |
| Regression | Smooth L1 on `log1p` distances, beta 0.25, weight 2 | Valid, but differs from canonical FCOS IoU/GIoU regression |
| Head | One shared conv tower for class, box, and centerness outputs | Architectural limitation; canonical FCOS separates class/regression towers |
| Post-processing | Threshold → top-300 → NMS 0.50 | Correct as configured; ranking quality is weak |

Focused coordinate, assignment, decoding, checkpoint, and analysis tests passed
26/26. No confirmed bbox transform, leakage, duplicate, or one-to-one matching bug
invalidates the reported metrics.

## 4. Ranked causes of the AP/AR gap

1. **Localization quality / shared-head task conflict (strong measured evidence).**
   IoU≥0.50 candidate coverage nearly matches YOLO, while IoU≥0.75 coverage,
   center accuracy, and scale accuracy are substantially worse.
2. **Score–localization mismatch (strong measured evidence).** MVR score/IoU
   correlation is about 0.21 versus 0.67 for YOLO; prior oracle and quality-head
   experiments show opportunity but no successful deployable fix yet.
3. **Training/protocol scale (certain comparison confounder).** Project models use
   train5000/val600, while paper models use the full official split; this likely
   contributes but cannot be quantified by this audit.
4. **Stride-16 and heavy occlusion (measured concentration, architectural cause
   partly hypothesized).** Small and visibility-20 people are hardest, although
   previous stride-8/FPN experiments did not improve results.
5. **Evaluation differences (certain reporting gap).** The full paper benchmark
   and selected pilot are not equivalent; this explains part of the numerical
   benchmark gap but not the paired YOLO/MVR localization gap on val600.

Prior GIoU, FPN, stride-8, RoI refinement, IoU-quality, and post-hoc reranking
experiments were reviewed and are not recommended for immediate repetition.

## 5. Single next experiment

**Decoupled FCOS classification and regression towers, matched two-arm train5000
continuation.**

- Initialize both arms from the same trained Frozen Full-MVR checkpoint.
- Control: continue the existing shared tower unchanged for two epochs.
- Experimental: clone the shared tower into separate class and regression towers;
  attach centerness to the regression tower; reuse output-layer weights.
- Keep frozen DINOv3, Full MVR, cached features, assignment, Smooth L1 loss,
  focal normalization, resolution, optimizer, seed, sample order, schedule,
  top-300, NMS, and evaluation identical.
- Primary decision metrics: AP75 and AR@100; guardrails: recall and R20 at
  FP/image≤0.425. Also compare center/scale errors and score/IoU correlation.
- Estimated local cost from prior cached-feature runs: about 25–35 minutes total
  for both two-epoch arms on MPS, plus lightweight val600 evaluation; checkpoint
  storage well below 1 GiB.

This experiment is preferred over another loss or assignment change because it
tests the most important untested deviation from canonical FCOS and isolates one
variable. A positive result must improve high-IoU metrics without sacrificing the
operating recall budget.

## Reproducible artifacts

- Analysis script: `scripts/analyze_mvr_paper_alignment_localization.py`
- Tests: `tests/test_mvr_paper_alignment_localization.py`
- Canonical output: `$LOGXY_ARTIFACT_ROOT/outputs/error_analysis/dinov3_mvr_paper_alignment_localization_20261028_rerun1/`
- Machine-readable files: `analysis_summary.json`, `model_comparison.csv`,
  `localization_by_group.csv`, `per_gt_localization.csv`
- Plots: `recall_vs_iou.png`, `best_candidate_iou_cdf.png`,
  `high_iou_coverage_by_visibility.png`

## Limitations

- val600 has been repeatedly inspected and is not an untouched benchmark.
- Only saved post-NMS/top-k predictions were used; stage-specific candidate loss
  is inherited from previous raw-candidate analyses.
- The localization oracle uses GT and is intentionally non-deployable.
- Published full-split settings omitted by the paper cannot be reconstructed with
  certainty from Table 3 alone.
