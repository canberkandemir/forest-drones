# Offline patch-kNN proposalization pilot

Status: **COMPLETED — NO-GO** (2026-10-31).

## Verified inputs

Calibration200 and holdout1200 are image-disjoint and both have matching cached DINOv3 ViT-S/16 final-layer features at short-side 672. Caches store original dimensions, resize scale, 16-pixel patch grids and 384-dimensional features. The existing reference bank contains 5,000 normalized background features from 500 train images, with a one-patch safety margin and seed 20261014. Scores were reconstructed offline; no DINOv3 backbone inference or training was run.

## Proposal protocol

Score grids were thresholded, grouped with 8-connectivity, converted to union boxes of 16-pixel resized patch cells, mapped back with the cached resize scale, then filtered with IoU-0.50 NMS and a 100-proposal limit. Thresholds 0.05–0.50 were evaluated on calibration200 only. The threshold selected for the 0.425 FP/image calibration budget was 0.375 (3 TP, 43 FP, 0.215 FP/image).

## Locked holdout1200 results

| method | recall | R20 | R40 | R70 | R100 | precision | FP/image | AP | AP50 | AP75 | AR@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Patch-kNN proposals | 0.0041 | 0.0000 | 0.0091 | 0.0058 | 0.0022 | 0.0209 | 0.2342 | 0.0005 | 0.0008 | 0.0005 | 0.0021 |
| Locked LoRA detector, conf 0.59 | 0.8392 | 0.6452 | 0.7818 | 0.9038 | 0.9799 | 0.7220 | 0.3933 | 0.3546 | 0.7773 | 0.2632 | 0.4517 |
| Detector + patch-kNN union | 0.8392 | 0.6452 | 0.7818 | 0.9038 | 0.9799 | 0.6211 | 0.6233 | 0.3546 | 0.7773 | 0.2632 | 0.4517 |

The detector JSON was an unfiltered candidate dump; it was explicitly filtered at the pre-existing calibration-locked 0.59 operating point. The union preserved detector boxes, assigned anomaly proposals capped auxiliary scores, and applied the stated NMS. It recovered **0 additional people**, lost no detector TP, and added 276 false positives relative to the detector. FP/image increased from 0.3933 to 0.6233, exceeding 0.425.

## Decision and limitations

**NO-GO:** this simple patch-score-to-box mapping provides no useful complementary recall at the controlled budget. Anomaly scores can respond to unusual vegetation, shadows and other content; a 16-pixel component box is also a weak person-localization primitive. A learned localization/proposal module would be a separate experiment and is not justified by this pilot.

Outputs: `outputs/dinov3_patch_knn/proposalization_calibration200_holdout1200_20261031/summary.json`, `fixed_detector_comparison.json`, cached score grids, and `scripts/evaluate_patch_knn_proposals.py`.
