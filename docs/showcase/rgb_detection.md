# ForestPersons · detection under partial cover

![Holdout comparisons by method, visibility and pose](../../assets/showcase/animations/rgb.gif)

Each detector sees the same holdout images. The 200-image calibration partition is image-disjoint. Repeated historical use limits independent generalization claims. YOLO11s uses a 640-pixel input. The adapted branch collects DINOv3 ViT-S/16 blocks 3, 6, 9 and 12 and learns low-rank query and value updates. FCOS predicts class, centerness and distances to box edges.

![Ranked precision and locked recall](../../assets/showcase/rgb/detectors.svg)

[PNG version](../../assets/showcase/rgb/detectors.png)

![Recall by fraction visible](../../assets/showcase/rgb/visibility.svg)

[PNG version](../../assets/showcase/rgb/visibility.png)

![Standing, sitting and lying groups](../../assets/showcase/rgb/pose.svg)

[PNG version](../../assets/showcase/rgb/pose.png)

[Pose and visibility counts](../benchmarks/phase11_pose_season_visibility_20261119.json) · [Selective rule evidence](../benchmarks/final_selection_20261213/final_model_selection.csv)

## Distractors

![Possible confusion with clothing and equipment](../../assets/showcase/benchmarks/belongings.svg)

[PNG version](../../assets/showcase/benchmarks/belongings.png)

The [item audit](../benchmarks/phase10b_forestbelongings_evaluation_20261118.json) covers 4,486 validation frames with 1,179 in the primary subset. Only 29 released person annotations are available. The overlap screen uses IoU 0.50 for people and 0.30 for belongings. There are 817 YOLO, 1,114 frozen and 1,154 LoRA candidate overlaps. A bag beside someone or a garment on a person can overlap a valid detection. Tree clutter outside annotated items is not measured by this screen.

A [restricted local gallery](reproducibility.md) shows matched YOLO and DINO examples including misses. Publication rights for the underlying frames remain unresolved. No individual false positive is inferred from an item label.

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
