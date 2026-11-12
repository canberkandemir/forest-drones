# ForestPersons pose, environment and visibility analysis

Date: 2026-11-10
Status: **COMPLETED exploratory saved-prediction analysis**

This analysis reused 600 val images, 749 GT boxes and existing post-NMS
YOLO11s and LoRA Full-MVR FCOS predictions. No model inference or threshold
tuning was run. Fixed historical thresholds were YOLO 0.05 and DINO 0.55;
matching was one-to-one at IoU 0.50. Val600 is an established development set,
not an independent final test, and rows are not independent by scene.

| group | GT | YOLO recall | DINO recall |
|---|---:|---:|---:|
| visibility 20 | 174 | 0.7701 | 0.6667 |
| visibility 40 | 170 | 0.8765 | 0.8059 |
| visibility 70 | 193 | 0.9741 | 0.9171 |
| visibility 100 | 212 | 0.9717 | 0.9623 |
| lying | 170 | 0.9118 | 0.8294 |
| sitting | 488 | 0.9016 | 0.8504 |
| standing | 91 | 0.9011 | 0.8571 |
| summer | 594 | 0.9158 | 0.8485 |
| winter | 93 | 0.9032 | 0.8710 |
| fall | 62 | 0.7903 | 0.7903 |
| clear | 581 | 0.9019 | 0.8313 |
| rain | 168 | 0.9107 | 0.8988 |

Forest/road/valley counts were 696/21/32; both detectors reached 1.0 on the
small valley group, which is not robust evidence. The strongest consistent
failure remains visibility 20/40 rather than a single pose. Fall, road and
standing estimates have small samples and require sequence-grouped uncertainty
before scientific conclusions.

The official local annotations contain only `standing`, `sitting`, and `lying`;
there is no `walking` category to evaluate. Train annotation counts verify
visibility 20/40/70/100 and seasons summer/winter/fall. Results and galleries
are under
`$LOGXY_ARTIFACT_ROOT/outputs/error_analysis/supervisor_subgroups_val600_20261110_rerun1`.
