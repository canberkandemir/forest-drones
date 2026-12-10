# Inference Workflows

All standalone inference uses `scripts/infer_logxy.py` (supports `mvr`,
`yolo11s`, and `dino_unet` across RGB and thermal modalities, single images or
folders, optional `2x2` / `full+2x2` SAHI tiling, optional box visualization,
runtime/memory reporting, and optional mandatory online W&B tracking).

## 1. Pre-Inference Checklist

1. Verify checkpoint SHA-256 against `configs/checkpoints.json` using
   `scripts/logxy_validate.py checkpoints`.
2. Confirm `--model`, `--modality`, `--threshold`, and (for `dino_unet`)
   `--mask-threshold` match the checkpoint's manifest entry.
3. Ensure `--output` does **not** already exist (`infer_logxy.py` refuses to
   overwrite outputs).
4. For tracked research inference runs, pass `--track-wandb --wandb-mode online`
   (never upload raw images, overlays, or prediction JSONs to W&B).

## 2. Preprocessing & Output Format

- **RGB (`--modality rgb`):** Images opened as 3-channel RGB (`Image.convert("RGB")`).
- **Thermal (`--modality thermal`):** Images normalized via single-channel
  grayscale replicated to 3 identical channels (`Image.convert("L").convert("RGB")`).
- **Output JSON:** List of `{"image": "<path>", "detections": [{"box": [x1, y1, x2, y2], "confidence": float}, ...]}` records in source image pixel coordinates.
- **Stdout summary:** Reports `images`, `total_detections`,
  `detections_per_image`, `device`, `precision`, `model`, `modality`,
  `sahi_tiles`, `wall_seconds`, `ms_per_image`, and `peak_memory_bytes`.
- **Visualization (`--visualize-dir`):** Saves local `<stem>_pred.png` overlays
  with bounding boxes and confidence scores.

## 3. Verified Commands by Model & Scenario

### A. Single RGB image — Frozen Full-MVR (`threshold=0.59`)
```bash
python scripts/infer_logxy.py \
  --model mvr --modality rgb --device auto --precision fp32 \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/frozen_full_mvr_fcos.pt" \
  --input /path/to/rgb_frame.jpg \
  --threshold 0.59 --nms-threshold 0.50 --topk 300 --short-side 672 \
  --output "$LOGXY_OUTPUT_ROOT/inference/rgb_frozen_single.json" \
  --visualize-dir "$LOGXY_OUTPUT_ROOT/inference/vis_rgb_frozen" \
  --track-wandb --wandb-mode online
```

### B. Folder RGB inference — LoRA Full-MVR (`threshold=0.59`)
`infer_logxy.py` automatically detects rank-4 q/v LoRA online checkpoints:
```bash
python scripts/infer_logxy.py \
  --model mvr --modality rgb --device auto --precision fp32 \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/lora_r4_qv_full_mvr_fcos.pt" \
  --input /path/to/rgb_folder/ \
  --threshold 0.59 --nms-threshold 0.50 --short-side 672 \
  --output "$LOGXY_OUTPUT_ROOT/inference/rgb_lora_folder.json" \
  --track-wandb --wandb-mode online
```

### C. Single / Folder Thermal inference — Frozen Full-MVR (`threshold=0.61`)
```bash
python scripts/infer_logxy.py \
  --model mvr --modality thermal --device auto --precision fp32 \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/thermal/frozen_full_mvr_train1000.pt" \
  --input /path/to/thermal_image_or_folder \
  --threshold 0.61 --nms-threshold 0.50 --short-side 672 \
  --output "$LOGXY_OUTPUT_ROOT/inference/thermal_frozen.json" \
  --track-wandb --wandb-mode online
```

### D. Thermal LoRA Full-MVR (`threshold=0.58`)
```bash
python scripts/infer_logxy.py \
  --model mvr --modality thermal --device auto --precision fp32 \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/thermal/lora_r4_qv_full_mvr_train3000.pt" \
  --input /path/to/thermal_image_or_folder \
  --threshold 0.58 --nms-threshold 0.50 --short-side 672 \
  --output "$LOGXY_OUTPUT_ROOT/inference/thermal_lora.json" \
  --track-wandb --wandb-mode online
```

### E. YOLO11s (RGB `0.04` or Thermal `0.02`, inside YOLO venv)
```bash
# RGB YOLO11s
python scripts/infer_logxy.py \
  --model yolo11s --modality rgb --device auto --precision fp32 \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/yolo11s_train5000_best.pt" \
  --input /path/to/rgb_folder/ \
  --threshold 0.04 --nms-threshold 0.50 --yolo-imgsz 640 \
  --output "$LOGXY_OUTPUT_ROOT/inference/rgb_yolo11s.json" \
  --track-wandb --wandb-mode online

# Thermal YOLO11s
python scripts/infer_logxy.py \
  --model yolo11s --modality thermal --device auto --precision fp32 \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/thermal/yolo11s_train1000_last.pt" \
  --input /path/to/thermal_folder/ \
  --threshold 0.02 --nms-threshold 0.50 --yolo-imgsz 640 \
  --output "$LOGXY_OUTPUT_ROOT/inference/thermal_yolo11s.json" \
  --track-wandb --wandb-mode online
```
*(YOLO supports `--precision fp32` or CUDA-only `--precision fp16`; `bf16` is rejected explicitly.)*

### F. DinoUNetInspired (Thermal Pseudo-Mask or RGB Box-Mask)
```bash
python scripts/infer_logxy.py \
  --model dino_unet --modality thermal --device auto --precision fp32 \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/thermal/dino_unet_pseudo_mask_ir400.pt" \
  --input /path/to/thermal_image_or_folder \
  --threshold 0.60 --mask-threshold 0.30 --min-area 8 \
  --dino-unet-size 256 320 --nms-threshold 0.50 \
  --output "$LOGXY_OUTPUT_ROOT/inference/dino_unet_thermal.json" \
  --visualize-dir "$LOGXY_OUTPUT_ROOT/inference/vis_dino_unet" \
  --track-wandb --wandb-mode online
```
*Note: For `thermal_dino_unet_pseudo_mask` (`Phase 16C.6`), `mask_threshold=0.30, threshold=0.60` came from `cal100` and produced `2.77` FP/img on `val600`. Use stricter thresholds or recalibrate on multi-sequence data before operational deployment. If a checkpoint saved `image_size` (e.g., from `train_dino_unet.py`), `infer_logxy.py` uses it automatically.*

### G. High-Altitude Thermal SAHI Tiled Inference (`2x2` or `full+2x2`)
```bash
# Standalone folder/image SAHI inference
python scripts/infer_logxy.py \
  --model mvr --modality thermal --device auto --precision fp32 \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/domain_adaptation/thermal_mixed_replay_1to1.pt" \
  --input /path/to/high_altitude_thermal_folder/ \
  --threshold 0.52 --nms-threshold 0.50 --short-side 672 \
  --sahi-tiles full+2x2 --sahi-overlap 0.20 \
  --output "$LOGXY_OUTPUT_ROOT/inference/thermal_sahi_full2x2.json" \
  --track-wandb --wandb-mode online

# Reproduce Phase 16C.5 POP cal200 -> dev200 SAHI benchmark
python scripts/run_phase16c5_thermal_sahi.py \
  --pop-root "$LOGXY_DATA_ROOT/pop_song_2024" \
  --source-checkpoint "$LOGXY_CHECKPOINT_ROOT/thermal/frozen_full_mvr_train1000.pt" \
  --mixed-checkpoint "$LOGXY_CHECKPOINT_ROOT/domain_adaptation/thermal_mixed_replay_1to1.pt" \
  --output-dir "$LOGXY_OUTPUT_ROOT/runs/phase16c5_sahi_repro" \
  --overlap 0.20 --device auto --wandb-mode online
```
