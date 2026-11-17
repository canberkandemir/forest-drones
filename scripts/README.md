# Scripts Directory

This directory contains reproducible command-line entry points for the LogXY
RGB, thermal, multimodal, anomaly, and efficiency research project.

Scripts are currently stored flat for backward compatibility. The official work
plan should be used as the organizing principle when choosing what to run.

For the path-level experiment map, see:

- `docs/experiment_registry/README.md`
- `docs/experiment_registry/experiments.csv`

## Phase 1 — Dataset Preparation

- `create_forestpersons_train_subset.py`
- `create_forestpersons_val_subset.py`
- `download_forestpersons_subset.py`
- `download_forestpersons_subset_verified.py`
- `update_manifest_hf_sizes.py`
- `visualize_forestpersons.py`

Prefer `download_forestpersons_subset_verified.py` for reproducible subset
downloads. Do not download the full ForestPersons dataset without explicit
approval.

## Phase 2 — Published And Reproduced Baselines

YOLO11:

- `evaluate_yolo11_forestpersons.py`
- `run_yolo11_validation_grid.py`
- `prepare_yolo_forestpersons.py`
- `summarize_yolo11_finetune.py`

COCO/evaluation adapters:

- `evaluate_forestpersons_framework.py`
- `evaluate_external_coco_results.py`
- `export_forestpersons_coco_subset.py`

CUDA/MMDetection preparation:

- `mmdet_infer_forestpersons.py`
- `prepare_colab_smoke_bundle.py`
- `verify_mmdet_cuda_env.py`

Anomaly baselines:

- `run_rx_anomaly_baseline.py`

## Phase 3 — DINOv3 Development

- `benchmark_dinov3_features.py`
- `cache_dinov3_features.py`
- `train_dinov3_detector_head.py`
- `evaluate_dinov3_detector.py`
- `analyze_dinov3_assignments.py`
- `analyze_dinov3_errors.py`
- `run_dinov3_patch_knn_anomaly.py`

Later scripts extend this stable interface for MVR ablations, LoRA, ANN2SNN,
localization diagnostics, decoder pilots, thermal adaptation, and saved-output
analysis. Consult the registry rather than inferring execution status from a
script's presence: prepared and NO-GO implementations remain intentionally
available for reproducibility.

The completed ForestPersonsIR thermal LoRA workflow uses
`train_dinov3_lora_mvr_fcos.py`,
`evaluate_forestpersons_ir_zero_shot.py --detector dinov3_online_mvr`, and
`analyze_dinov3_mvr_frozen_vs_lora.py`. The evaluator supports
`--calibration-only` for checkpoint selection without opening validation; its
online checkpoint metadata records the LoRA and training configuration in W&B.
Phase 5 data scaling adds `prepare_forestpersons_ir_scaling.py` for deterministic
nested train400/train1000/train3000 manifests and
`summarize_forestpersons_ir_scaling.py` for inference-free aggregation of the
six calibration-locked evaluations. The latter labels validation-only
matched-FP curves as diagnostics and never accesses the locked test split.

## Phase 4 — Multi-View Fusion

Canonical source: `src/forestpersons/multiview.py`.

- `prepare_forestpersons_multiview_benchmark.py`
- `evaluate_dinov3_multiview_benchmark.py`
- `evaluate_dinov3_selective_multiview_fusion.py`
- `train_dinov3_learnable_multiview_fusion.py`
- `audit_aos_stage1.py`
- `validate_aos_f8_geometry.py`

ForestPersons fusion experiments are complete. AOS raw-view reprojection
remains geometry-blocked. RGBTDronePerson thermal and fusion pilots are indexed
in the registry and retain their original coordinate-validity limitations.

## Phase 5 — Efficiency and Deployment Feasibility

Profiling, FP16 correctness, reduced-depth DINOv3, and ANN2SNN scripts are
preserved. These are feasibility experiments, not evidence of deployed energy
savings. See the corresponding Phase 5 reports before rerunning them.

## Phase 2 — Segmentation Research

The first independent original U-Net baseline lives under
`scripts/segmentation/`, with reusable implementation in
`src/forestpersons/segmentation/`. It uses explicitly box-derived weak targets
because ForestPersonsIR has no verified masks. Consult its README and report
before execution. Dino U-Net and nnU-Net remain gated on valid mask
supervision; do not repurpose completed detection scripts or silently change
their protocols.

Phase 3A genuine-mask preparation adds `validate_genuine_dataset.py` and
`evaluate_genuine_masks.py`. Both require an explicit versioned manifest.
The evaluator requires W&B (online by default) and logs scalar metrics only.
No locally absent dataset is downloaded or represented by synthetic box masks.

The Phase 3B ISIC workflow uses `prepare_isic2016.py`,
`train_isic2016_original_unet.py` and `evaluate_isic2016_original_unet.py`.
Preparation removes duplicate training records while preserving the complete
official test. Training/evaluation require online W&B and never upload data,
masks, galleries or checkpoints.

## Preservation Rules

Do not rename scripts casually. Many reports, notebooks, tests, and progress
notes refer to current script paths. If scripts are later grouped into
subdirectories, preserve compatibility through wrappers or explicit migration
notes and rerun the test suite.
