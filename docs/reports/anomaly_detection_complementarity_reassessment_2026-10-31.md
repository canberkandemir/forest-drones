# Anomaly-Detection Complementarity Reassessment

Date: 2026-10-31
Status: completed read-only artifact audit; no training, downloads, or new inference.

## Inventory and execution status

| Method | Implementation/artifacts | Status | Verified result |
|---|---|---|---|
| DINOv3 patch-kNN | `src/forestpersons/patch_knn.py`; `scripts/run_dinov3_patch_knn_anomaly.py`; `outputs/dinov3_patch_knn/val600_bank5000_seed20261014/` | COMPLETED | Patch AUROC 0.8037, AP 0.1338; R20/R40 AUROC 0.7770/0.7941 |
| RX RGB mean/std | `src/forestpersons/rx_anomaly.py`; `scripts/run_rx_anomaly_baseline.py`; `outputs/rx_anomaly/val600_rgb6_bg50000_seed20261015/` | COMPLETED | Patch AUROC 0.5787, AP 0.0314; R20/R40 AUROC 0.5499/0.5871 |
| EfficientAD | `scripts/analyze_efficientad_feasibility.py`; `outputs/efficientad_feasibility/forestpersons_20261013/` | BLOCKED_FEASIBILITY | No checkpoint or predictions; standard normal-only training set unavailable |

Patch-kNN used a 5,000-patch DINOv3 feature background bank from 500 train
images. RX used 50,000 six-dimensional RGB mean/std background patches from
500 train images. Both excluded annotated person regions with a one-patch
margin. Neither method has a learned detection checkpoint.

EfficientAD was not executed. Train5000 contains zero annotation-free images;
the official train split has only 13/67,686 annotation-free images, and empty
COCO annotation does not prove a person-free frame. Anomalib was not installed.

## Why a detector complementarity metric is not currently valid

The saved kNN/RX outputs contain aggregate `image_metrics.csv`, heatmap JPEGs,
background-bank/model metadata and patch-level summary metrics. They do not
contain per-patch score arrays in a machine-readable format, connected
components, proposal boxes, anomaly confidence scores for boxes, or COCO
prediction JSON. The existing YOLO11s and DINOv3 FCOS artifacts contain valid
box predictions, but there is no common anomaly-box representation to match
against them.

Consequently, the following requested quantities cannot be measured from the
existing artifacts without defining and rerunning a proposalization step:

- anomaly detections at FP/image approximately 0.425;
- anomaly-rescued YOLO/DINO ground truths;
- visibility-20/40 anomaly recall at IoU 0.50;
- one-to-one anomaly-box matching, AP, AR@100 or localization coverage.

The image-level CSV can show whether an image is unusual, but cannot establish
that an anomaly corresponds to a person or a detector miss. Heatmap inspection
already documents common non-person responses: unusual vegetation, shadows,
edges, blur and bright regions. No saved anomaly result should be treated as a
person detector or fused with detector boxes.

## Historical detector context

On the selected ForestPersons val600, the strongest relevant frozen detector
records are YOLO11s recall 0.9039/R20 0.7701 at 0.3467 FP/image and DINOv3 LoRA
FCOS recall 0.8465/R20 0.6667 at 0.4167 FP/image. These are valid box metrics,
but they cannot be paired with kNN/RX complementarity from the current saved
anomaly artifacts. Their different score spaces also prevent comparing raw
anomaly scores with detector confidence values.

## Single next experiment

Run one offline proposalization study using the existing cached train/val
DINOv3 features and the existing RX background model: save full patch score
arrays, threshold each score using training/calibration data only, form
connected-component boxes with a predeclared minimum area/morphology rule, and
evaluate those boxes with the canonical one-to-one IoU=0.50 evaluator. Compare
anomaly-only and detector-plus-anomaly proposals at frozen FP/image budgets,
especially 0.425, with R20/R40, AP50, AP75 and AR@100.

GO requires a net recall gain over the corresponding detector at FP/image
<=0.425, no more than 0.02 loss in overall precision, and a positive paired
gain on low-visibility GT. NO-GO is failure to meet any criterion or evidence
that gains are driven by vegetation/shadow false positives. EfficientAD should
remain deferred until reliable normal-only data exists.
