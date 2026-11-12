# DINOv3 Full-MVR confidence calibration and candidate reranking

Date: 2026-10-26
Status: completed; no training or checkpoint modification
Decision: **NO-GO**

## Objective

Test whether confidence scoring, top-k, NMS, or a lightweight candidate reranker can improve Frozen and LoRA Full-MVR FCOS recall—especially at visibility 20/40—without exceeding 0.15, 0.25, 0.35, or 0.425 false positives per image.

## Reused evidence and avoided duplication

The audit confirmed these earlier results:

- Single-scale FCOS class-only/centerness rescoring recovered candidates but failed to improve recall under the accepted FP budget.
- The FCOS ranking oracle showed large geometric opportunity before NMS, but only 4/40 known valid candidates survived a useful final-confidence budget even with oracle ordering.
- A train400 IoU-quality head did not outperform its matched control and was not scaled.
- Frozen/LoRA Full-MVR val600 predictions were post-NMS/top-300 only, so they could not support raw-stage attribution.

No completed experiment was rerun. New inference was limited to exporting the missing Full-MVR raw candidates.

## Baseline verification

The historical val600 artifacts were rechecked before this experiment:

| Metric | Frozen Full MVR | LoRA Full MVR |
|---|---:|---:|
| AP | 0.3533 | 0.3652 |
| AP50 | 0.8082 | 0.8144 |
| AP75 | 0.2362 | 0.2722 |
| AR@100 | 0.4846 | 0.4873 |
| Recall at exploratory <=0.425 FP/image | 0.8505 | 0.8531 |
| R20 | 0.6264 | 0.6552 |
| R40 | 0.8353 | 0.8235 |
| Actual FP/image | 0.4167 | 0.4000 |

The diagnostic exporter then reproduced the first ten historical val600 images exactly for both arms: Frozen 822/822 and LoRA 864/864 predictions, with zero image/order mismatch, zero coordinate difference, and zero score difference.

## Data separation

- Selection/calibration: existing `calibration200`, 200 official validation images.
- Locked evaluation: existing `holdout1200`, 1,200 official validation images and 1,461 GT people.
- Both are disjoint from train5000, val600, and each other by split-qualified filename and image ID.
- The prior holdout audit verified zero SHA-256 overlap with protected train/calibration/validation images.
- The split is **not scene-disjoint**: all 50 holdout sequence folders overlap calibration/previous validation context. Conclusions are image-disjoint, not scene-independent.
- No holdout labels were used to select a method, threshold, NMS setting, or top-k.

## Checkpoints and raw export

| Arm | Checkpoint SHA-256 | Calibration candidates | Holdout candidates | Holdout inference | Peak MPS |
|---|---|---:|---:|---:|---:|
| Frozen | `6843d1d5...6796` | 634,704 | 3,800,580 | 565.0 s (0.471 s/image) | 2.27 GiB |
| LoRA | `67cca34f...7400` | 634,704 | 3,800,580 | 558.6 s (0.466 s/image) | 2.27 GiB |

The raw dump preserves decoded boxes, class probability, centerness probability, and grid index. Preprocessing remains short-side 672 with DINOv3 layers 3/6/9/12. Original model weights and standard inference defaults were unchanged.

## Predeclared post-processing methods

| Method | Change from baseline |
|---|---|
| `baseline` | `sqrt(class * centerness)`, top-300, hard NMS 0.50 |
| `class_only` | classification probability ranks candidates |
| `weak_centerness` | `class^0.5 * centerness^0.25` |
| `topk600` | top-600 before unchanged NMS |
| `post_nms100` | maximum 100 retained detections per image |
| `nms060` | hard NMS IoU 0.60 |
| `linear_soft_nms` | linear Soft-NMS at IoU 0.50 |
| `local_consensus` | baseline score multiplied by `0.75 + 0.25 * max-neighbor-IoU`, measured among preliminary top-600 candidates |

The local-consensus method uses only model boxes/scores; it does not use GT, visibility, or image metadata. Ordinary monotonic temperature/isotonic transformations were not treated as separate ranking methods: with a threshold sweep they only relabel the threshold and cannot change ranking, NMS order, AP, or the attainable precision-recall points.

For each arm, the selected method maximized calibration recall at FP/image <=0.425; ties used R20+R40, precision, then the unchanged baseline. Frozen selected `baseline`; LoRA selected `local_consensus`.

## Calibration200 results at 0.425 FP/image

| Arm | Method | Recall | R20 | R40 | Precision | FP/image | AP | AP75 | AR@100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | baseline | **0.8849** | **0.7705** | **0.8276** | 0.7288 | 0.415 | 0.3959 | 0.2960 | 0.4956 |
| Frozen | class-only | 0.8770 | 0.7541 | 0.7931 | 0.7246 | 0.420 | 0.3974 | 0.3041 | 0.4917 |
| Frozen | weak centerness | 0.8770 | **0.7705** | 0.8103 | 0.7367 | 0.395 | **0.4012** | **0.3061** | 0.4956 |
| Frozen | top-k 600 | **0.8849** | **0.7705** | **0.8276** | 0.7288 | 0.415 | 0.3959 | 0.2960 | 0.4964 |
| Frozen | post-NMS max 100 | **0.8849** | **0.7705** | **0.8276** | 0.7288 | 0.415 | 0.3959 | 0.2960 | 0.4956 |
| Frozen | NMS 0.60 | 0.8611 | 0.7377 | 0.7931 | 0.7209 | 0.420 | 0.3963 | 0.3038 | 0.5063 |
| Frozen | linear Soft-NMS | **0.8849** | **0.7705** | **0.8276** | 0.7288 | 0.415 | 0.3962 | 0.2963 | **0.5198** |
| Frozen | local consensus | 0.8810 | 0.7541 | **0.8276** | 0.7327 | 0.405 | 0.3967 | 0.2959 | 0.4968 |
| LoRA | baseline | 0.8849 | **0.7705** | 0.8103 | 0.7336 | 0.405 | 0.3988 | 0.3054 | 0.4984 |
| LoRA | class-only | 0.8810 | 0.7541 | 0.8103 | 0.7279 | 0.415 | 0.4046 | 0.3130 | 0.4972 |
| LoRA | weak centerness | 0.8889 | **0.7705** | 0.8103 | 0.7296 | 0.415 | **0.4062** | **0.3174** | 0.5004 |
| LoRA | top-k 600 | 0.8849 | **0.7705** | 0.8103 | 0.7336 | 0.405 | 0.3988 | 0.3054 | 0.4984 |
| LoRA | post-NMS max 100 | 0.8849 | **0.7705** | 0.8103 | 0.7336 | 0.405 | 0.3988 | 0.3054 | 0.4984 |
| LoRA | NMS 0.60 | 0.8690 | 0.7541 | 0.7931 | 0.7374 | 0.390 | 0.3983 | 0.3049 | 0.5079 |
| LoRA | linear Soft-NMS | 0.8849 | **0.7705** | 0.8103 | 0.7336 | 0.405 | 0.3989 | 0.3056 | **0.5159** |
| LoRA | local consensus | **0.8929** | **0.7705** | **0.8448** | 0.7305 | 0.415 | 0.4022 | 0.3106 | 0.4972 |

Soft-NMS raises AR but does not improve the selected operating-point recall and costs about 9 ms/image versus under 0.3 ms/image for ordinary hard-NMS variants. It was not selected.

## Primary locked holdout1200 evaluation

The following thresholds are copied from calibration200. Holdout FP rates are outcomes, not retuned constraints.

| Arm/method | Calibration threshold | AP | AP50 | AP75 | AR@100 | TP | FP | FN | Recall | R20 | R40 | FP/image | <=0.425? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Frozen baseline | 0.57 | 0.3628 | 0.8133 | 0.2741 | 0.4823 | 1,239 | 535 | 222 | 0.8480 | 0.6569 | 0.7848 | 0.4458 | No |
| LoRA baseline | 0.57 | 0.3660 | 0.8199 | 0.2657 | 0.4838 | 1,247 | 556 | 214 | 0.8535 | 0.6804 | 0.7939 | 0.4633 | No |
| LoRA local consensus | 0.55 | **0.3679** | **0.8214** | **0.2689** | 0.4836 | **1,250** | 584 | **211** | **0.8556** | **0.6833** | **0.7970** | 0.4867 | No |

Local consensus rescues four GT and loses one relative to LoRA baseline: net +3 overall, +1 at visibility 20, +1 net at visibility 40, 0 at visibility 70, and +1 at visibility 100. It adds 28 FP and fails the required FP limit by a larger margin than the baseline.

Five-thousand paired image-level bootstrap replicates give:

- Overall recall difference: +0.0021; 95% CI `[-0.0007, +0.0054]`; P(diff>0)=0.8816.
- R20 difference: +0.0029; 95% CI `[0.0000, +0.0094]`; P(diff>0)=0.6334.

Neither interval establishes a reliable improvement.

### Locked thresholds at all requested budgets

Calibration-locked points drift above the intended holdout budget in several cases. At the nominal 0.15/0.25/0.35/0.425 budgets, LoRA consensus obtains recall 0.7721/0.8063/0.8392/0.8556 with actual FP/image 0.1800/0.2617/0.3758/0.4867. The corresponding LoRA baseline values are 0.7632/0.8090/0.8392/0.8535 at 0.1608/0.2692/0.3933/0.4633 FP/image. Full rows are in `holdout_locked_results.csv`.

### Post-hoc matched-budget diagnostic (not independent)

At a holdout-selected <=0.425 point, LoRA baseline reaches recall/R20/R40 0.8392/0.6452/0.7818 at 0.3933 FP/image. Local consensus reaches 0.8439/0.6569/0.7848 at 0.4150 FP/image: +7 TP and +26 FP. This is a test-set-tuned diagnostic and is not evidence of generalization.

## Raw failure analysis

At the primary locked baseline thresholds:

| Failure stage | Frozen misses | LoRA misses |
|---|---:|---:|
| Best valid raw candidate removed by NMS | 115 | 117 |
| Best valid raw candidate removed by top-k | 40 | 35 |
| Valid retained candidate below final threshold | 34 | 24 |
| Best raw candidate localized below IoU 0.50 | 33 | 38 |
| No meaningful raw overlap | 0 | 0 |

NMS/ranking is therefore a real mechanism: 155 Frozen and 152 LoRA misses have a best IoU>=0.50 candidate removed before the final threshold. However, the controlled alternatives show that preserving more boxes does not provide useful calibration; background boxes rise too, reproducing the earlier oracle conclusion.

At visibility 20, Frozen misses break down as 56 NMS, 23 top-k, 23 low-threshold, and 15 localization; LoRA has 59/20/13/17. At visibility 40, Frozen has 36/14/8/13 and LoRA 32/12/9/15. Simple post-processing does not isolate the true candidates well enough.

## Computational overhead

- Baseline hard post-processing: about 0.23–0.24 ms/image on holdout CPU.
- Local consensus: about 1.48 ms/image; roughly +1.24 ms/image over baseline.
- Linear Soft-NMS on calibration: about 8.9–9.1 ms/image.
- Detector inference remains about 0.47 s/image on MPS, so reranking overhead is small in absolute terms.

## Artifacts

- Implementation: `src/forestpersons/mvr_postprocessing.py`
- Exporter: `scripts/export_dinov3_mvr_raw_candidates.py`
- Analysis: `scripts/analyze_dinov3_mvr_postprocessing.py`
- Tests: `tests/test_mvr_postprocessing.py`
- Raw candidates and logs: `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/postprocessing_20261025/`
- Canonical analysis: `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/postprocessing_20261025/calibration200_holdout1200_analysis_canonical/`

The canonical directory contains JSON/CSV metrics, COCO predictions, per-GT paired outcomes, failure-stage diagnostics, six recall/FP plots, and real-image comparison visualizations.

## Decision and next experiment

**NO-GO.** Frozen calibration selects the unchanged baseline. LoRA local consensus gives a tiny locked recall gain but violates the FP budget, adds 28 false positives, and has a confidence interval crossing zero. Soft-NMS/top-k/NMS changes improve selected ranking metrics or AR in isolation but not reliable budget-controlled recall. More post-hoc tuning would increase leakage risk.

The single most useful next experiment is not another reranker: repeat the Frozen-versus-LoRA Full-MVR comparison with predeclared settings over additional seeds and a scene-grouped calibration/evaluation split. That tests whether the existing AP75/R20 LoRA signal is reproducible before spending effort on another detection architecture.
