# Training Workflows (Historical Subsets & Full Official Partitions)

All actual training runs require **mandatory online W&B tracking**
(`--wandb-mode online`) and **FP32 reference precision** by default. Never
silently change epochs, image sizes, learning rates, precision, seeds, or
budgets when reproducing a historical experiment.

## 1. Cached-Feature Training vs. Online Image-Based Training

| Mode | Entry Point | When to Use | Storage / Speed Trade-off |
|---|---|---|---|
| **Cached-feature training** | `scripts/cache_dinov3_features.py` → `scripts/cache_dinov3_mvr_features.py` → `scripts/train_dinov3_mvr_fcos.py` | **Frozen DINOv3 backbone only** (Full-MVR, standalone `block9`, etc.). Extracts blocks `3,6,9,12` once per image. | Fast head sweeps/epochs; requires disk space under `$LOGXY_FEATURE_CACHE_ROOT`. Incompatible with LoRA. |
| **Online image-based training** | `scripts/train_dinov3_lora_mvr_fcos.py`, `scripts/train_dino_unet.py`, `scripts/train_phase13_yolo11s.py`, `scripts/train_phase16a6_thermal_yolo.py` | **Required for LoRA** (q/v adapters alter backbone activations), multi-scale/crop augmentation, `DinoUNetInspired` (image-space `SpatialPriorPyramid`), and `YOLO11s`. | Zero feature cache disk footprint; higher per-epoch compute and GPU VRAM. |

## 2. Frozen DINOv3 + Full-MVR + FCOS

### A. Cached-feature workflow (RGB or Thermal, subset or full official train)
```bash
# Step 1: Cache final layer (block 12)
python scripts/cache_dinov3_features.py \
  --manifest "$TRAIN_MANIFEST" \
  --image-root "$IMAGE_ROOT" \
  --cache-root "$LOGXY_FEATURE_CACHE_ROOT/final_672" \
  --short-side 672 --device auto

# Step 2: Cache intermediate MVR blocks (3, 6, 9)
python scripts/cache_dinov3_mvr_features.py \
  --manifest "$TRAIN_MANIFEST" \
  --image-root "$IMAGE_ROOT" \
  --final-cache-root "$LOGXY_FEATURE_CACHE_ROOT/final_672" \
  --mvr-cache-root "$LOGXY_FEATURE_CACHE_ROOT/mvr_369_672" \
  --layers 3,6,9 --short-side 672 --device auto

# Step 3: Train Full-MVR FCOS (set --expected-samples to exact manifest count)
python scripts/train_dinov3_mvr_fcos.py \
  --arm mvr \
  --root "$DATASET_ROOT" \
  --manifest "$TRAIN_MANIFEST" \
  --final-cache-root "$LOGXY_FEATURE_CACHE_ROOT/final_672" \
  --mvr-cache-root "$LOGXY_FEATURE_CACHE_ROOT/mvr_369_672" \
  --mvr-layers 3,6,9,12 \
  --expected-samples "$NUM_TRAIN_IMAGES" \
  --epochs 20 --lr 3e-4 --seed 20261012 \
  --device auto \
  --output-dir "$LOGXY_OUTPUT_ROOT/runs/frozen_full_mvr_n${NUM_TRAIN_IMAGES}" \
  --wandb-mode online
```
*For the capacity-matched Phase 16C.3 standalone `block9` variant, pass `--mvr-layers 9 --mvr-aggregate-channels 256`.*

### B. Online Frozen Full-MVR workflow (standard for Thermal & Domain Adaptation)
```bash
python scripts/train_dinov3_lora_mvr_fcos.py \
  --arm frozen \
  --fresh-mvr-head \
  --canonical-final-layer \
  --root "$LOGXY_DATA_ROOT/forestpersons_ir/full_official" \
  --manifest "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/manifests/train_full_core.json" \
  --expected-samples "$NUM_TRAIN_IMAGES" \
  --epochs 3 --gradient-accumulation 4 --short-side 672 \
  --lr-head 3e-4 --seed 20261116 \
  --device auto \
  --output-dir "$LOGXY_OUTPUT_ROOT/runs/thermal_frozen_full_mvr" \
  --wandb-mode online
```
*For mixed-domain POP + ForestPersonsIR replay, pass `--init-online-checkpoint "$LOGXY_CHECKPOINT_ROOT/thermal/frozen_full_mvr_train1000.pt"`, `--source-root`, `--source-manifest`, and `--allow-missing-visibility`.*

## 3. LoRA DINOv3 + Full-MVR + FCOS (Rank-4 q/v)

```bash
python scripts/train_dinov3_lora_mvr_fcos.py \
  --arm lora \
  --fresh-mvr-head \
  --canonical-final-layer \
  --root "$DATASET_ROOT" \
  --manifest "$TRAIN_MANIFEST" \
  --expected-samples "$NUM_TRAIN_IMAGES" \
  --epochs 20 --gradient-accumulation 4 --short-side 672 \
  --lr-lora 1e-4 --lr-head 3e-4 \
  --lora-rank 4 --lora-alpha 16.0 --lora-dropout 0.05 \
  --seed 20261012 \
  --device auto \
  --output-dir "$LOGXY_OUTPUT_ROOT/runs/lora_full_mvr_n${NUM_TRAIN_IMAGES}" \
  --wandb-mode online
```
*Historical canonical RGB LoRA (`rgb_lora_full_mvr`) continued for `2` epochs from the trained Frozen MVR head via `--init-mvr-checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/frozen_full_mvr_fcos.pt"` (`--expected-samples 5000`). Historical thermal LoRA (`thermal_lora_full_mvr_train3000`) trained online on `ForestPersonsIR train3000`.*

## 4. YOLO11s (RGB & Thermal — Separate `requirements-yolo.txt` Environment)

### A. RGB YOLO11s (Historical `5000` or Full Official ForestPersons)
```bash
python scripts/train_phase13_yolo11s.py \
  --data-yaml "$LOGXY_OUTPUT_ROOT/yolo_datasets/forestpersons_full_rgb/forestpersons_yolo.yaml" \
  --model "$LOGXY_CHECKPOINT_ROOT/pretrained/yolo11s.pt" \
  --output-dir "$LOGXY_OUTPUT_ROOT/runs/rgb_yolo11s_full" \
  --budget "$NUM_TRAIN_IMAGES" \
  --expected-val-images "$NUM_CAL_IMAGES" \
  --epochs 50 --batch 16 --imgsz 640 --workers 8 --seed 20261012 \
  --device auto \
  --wandb-mode online
```
*(Historical reproduction: `--budget 5000 --expected-val-images 200 --epochs 20 --batch 8`.)*

### B. Thermal YOLO11s (Historical `400/1000/3000` or Full Official ForestPersonsIR)
HSV color jitter is disabled automatically (`hsv_h=hsv_s=hsv_v=0.0`); final epoch `last.pt` is the predeclared checkpoint:
```bash
python scripts/train_phase16a6_thermal_yolo.py \
  --data-yaml "$LOGXY_OUTPUT_ROOT/yolo_datasets/forestpersons_ir_full_thermal/thermal_yolo.yaml" \
  --model "$LOGXY_CHECKPOINT_ROOT/pretrained/yolo11s.pt" \
  --output-dir "$LOGXY_OUTPUT_ROOT/runs/thermal_yolo11s_full" \
  --budget "$NUM_TRAIN_IMAGES" \
  --expected-val-images "$NUM_CAL_IMAGES" \
  --epochs 50 --batch 16 --imgsz 640 --workers 8 --seed 20261116 \
  --device auto \
  --wandb-mode online
```
*(Historical `thermal_yolo11s_train1000` reproduction: `--budget 1000 --expected-val-images 100 --epochs 20 --batch 8`.)*

## 5. DinoUNetInspired (RGB Detection & Thermal Pseudo-Mask Detection)

### A. Historical Phase 16C.6 2-Arm Thermal Pilot (`box_mask` vs `thermal_pseudo_mask` on `train400`)
```bash
python scripts/run_phase16c6_dino_unet_thermal.py \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons_ir/pilot_400_100_600_20261110" \
  --output-dir "$LOGXY_OUTPUT_ROOT/runs/phase16c6_repro" \
  --epochs 10 --batch-size 4 --lr 3e-4 --seed 20261210 \
  --device auto --wandb-mode online
```

### B. Full-Dataset Thermal `DinoUNetInspired` (Box-Constrained Otsu Pseudo-Mask)
```bash
python scripts/train_dino_unet.py \
  --modality thermal \
  --mask-mode thermal_pseudo_mask \
  --image-root "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/images" \
  --train-annotations "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/annotations/train.json" \
  --train-manifest "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/manifests/train_full_core.json" \
  --calibration-annotations "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/annotations/train.json" \
  --calibration-manifest "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/manifests/calibration_disjoint.json" \
  --val-annotations "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/annotations/val.json" \
  --val-manifest "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/manifests/val_official.json" \
  --image-size 256 320 --epochs 25 --batch-size 16 --eval-batch-size 16 \
  --num-workers 8 --lr 3e-4 --seed 20261210 \
  --device auto --precision fp32 \
  --output-dir "$LOGXY_OUTPUT_ROOT/runs/dino_unet_thermal_pseudomask_full" \
  --wandb-mode online
```
*(Swap `--mask-mode box_mask` for the matched rectangular box-mask ablation. Pass `--test-annotations` and `--test-manifest` ONLY for final locked evaluation.)*

### C. Full-Dataset RGB `DinoUNetInspired` (Box-Mask Detection on ForestPersons)
```bash
python scripts/train_dino_unet.py \
  --modality rgb \
  --mask-mode box_mask \
  --image-root "$LOGXY_DATA_ROOT/forestpersons/images" \
  --train-annotations "$LOGXY_DATA_ROOT/forestpersons/annotations/train.json" \
  --train-manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/train_full_core.json" \
  --calibration-annotations "$LOGXY_DATA_ROOT/forestpersons/annotations/train.json" \
  --calibration-manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/calibration_disjoint.json" \
  --val-annotations "$LOGXY_DATA_ROOT/forestpersons/annotations/val.json" \
  --val-manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/val_official.json" \
  --image-size 384 512 --epochs 25 --batch-size 16 --eval-batch-size 16 \
  --num-workers 8 --lr 3e-4 --seed 20261210 \
  --device auto --precision fp32 \
  --output-dir "$LOGXY_OUTPUT_ROOT/runs/dino_unet_rgb_boxmask_full" \
  --wandb-mode online
```
*(Input `--image-size H W` must be divisible by 16. On CUDA GPUs with Tensor Cores, `--precision bf16` or `--precision fp16` may be tested separately after establishing an FP32 reference.)*

## 6. Checkpoint Resume & State Verification

Before claiming an **exact resumed run**, verify that the checkpoint preserves:
1. Model/trainable weights (`model_state`, `head_state`/`lora_state`, or `trainable_state`).
2. Optimizer state (`optimizer_state`, and `scaler_state` if FP16).
3. Scheduler state (if used; `train_dinov3_mvr_fcos.py`, `train_dinov3_lora_mvr_fcos.py`, and `train_dino_unet.py` use constant LR with deterministic per-epoch `torch.Generator().manual_seed(seed + epoch)` ordering).
4. Manifest SHA-256 and exact hyperparameter match (enforced automatically by `--resume` in `train_dinov3_mvr_fcos.py`, `train_dinov3_lora_mvr_fcos.py`, and `train_dino_unet.py`).

### Interrupted Clean-B400 LoRA External CUDA Task
- Checkpoint: `resume_candidates/clean_b400_lora_epoch6_latest.pt` (SHA-256 `4787ce972834d215166976bac0c05b6d0186cc4f8abe3cbf55c0473cf4b69f46`, completed epoch 6 of 20 on Apple M4 before wall-time/memory stop).
- Recommended hardware: Single CUDA GPU with **≥24 GB VRAM** (FP32 reference).
- Before passing `--resume` to `scripts/train_dinov3_lora_mvr_fcos.py`, inspect the saved keys (`arm`, `completed_epoch`, `manifest_sha256`, `initial_head_sha256`, `training_config`, `lora_config`, `optimizer_state`) and match every CLI flag and manifest digest exactly. If the exact original manifest is unavailable, start a clean full-dataset or clean-B400 run from scratch rather than forcing a mismatched resume.
