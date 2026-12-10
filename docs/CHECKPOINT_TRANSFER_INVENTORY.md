# LogXY Checkpoint Transfer Inventory

**Date:** 2026-12-10  
**Machine-readable manifest:** [`configs/checkpoints.json`](../configs/checkpoints.json)  
**Policy:** Trained checkpoints are **never** committed to GitHub. Transfer these files separately through an approved encrypted channel into `$LOGXY_CHECKPOINT_ROOT`, preserving the portable destination paths below, then verify every SHA-256 hash before running inference or evaluation.

---

## 1. Transfer Inventory (11 Reference/Pilot Checkpoints + 1 Optional Resume Candidate)

Source paths are relative to the author's local `$LOGXY_ARTIFACT_ROOT` archive. Portable destination paths are relative to the external researcher's `$LOGXY_CHECKPOINT_ROOT`.

| Tier | Checkpoint ID | Status | Portable Destination (`$LOGXY_CHECKPOINT_ROOT/...`) | Source Relative Path (`$LOGXY_ARTIFACT_ROOT/...`) | Bytes | Size (MiB) | SHA-256 | Required Backbone | Locked Threshold |
|---|---|---|---|---|---:|---:|---|---|---|
| `core` | `rgb_frozen_full_mvr` | Validated reference | `rgb/frozen_full_mvr_fcos.pt` | `outputs/dinov3_mvr/frozen_vs_lora/train5000_frozen_mvr_cont_e2_seed20261012/final.pt` | 11,337,029 | 10.81 | `6843d1d519adb2fc26fd13827774c3b8c5c06a3ac6516ac4b394e1edc3f46796` | `facebook/dinov3-vits16-pretrain-lvd1689m` | `0.59` (RGB) |
| `core` | `rgb_lora_full_mvr` | Validated reference | `rgb/lora_r4_qv_full_mvr_fcos.pt` | `outputs/dinov3_mvr/frozen_vs_lora/train5000_lora_r4_qv_mvr_cont_e2_seed20261012/final.pt` | 12,432,325 | 11.86 | `67cca34f29ae99d11a6b945203a4820d33e942442aa4502d961875a211807400` | `facebook/dinov3-vits16-pretrain-lvd1689m` | `0.59` (RGB) |
| `core` | `rgb_yolo11s_train5000` | Validated reference | `rgb/yolo11s_train5000_best.pt` | `outputs/yolo11_finetune/train_runs/yolo11s_forestpersons_train5000_seed20261012_img640_b8_e50/weights/best.pt` | 75,959,523 | 72.44 | `cf30fae2b6fc08c84a26c9310114fb15fe60e844b6e510d09003372f785cf896` | None (standalone Ultralytics) | `0.04` (RGB) |
| `core` | `thermal_frozen_full_mvr_train1000` | Validated reference | `thermal/frozen_full_mvr_train1000.pt` | `outputs/forestpersons_ir/phase5_thermal_scaling_20261116/train1000_frozen_steps750/final.pt` | 11,187,397 | 10.67 | `62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650` | `facebook/dinov3-vits16-pretrain-lvd1689m` | `0.61` (Thermal) |
| `core` | `thermal_lora_full_mvr_train3000` | Validated reference | `thermal/lora_r4_qv_full_mvr_train3000.pt` | `outputs/forestpersons_ir/phase5_thermal_scaling_20261116/train3000_lora_r4_steps750/final.pt` | 12,173,509 | 11.61 | `1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383` | `facebook/dinov3-vits16-pretrain-lvd1689m` | `0.58` (Thermal) |
| `core` | `thermal_yolo11s_train1000` | Validated reference | `thermal/yolo11s_train1000_last.pt` | `outputs/forestpersons_ir/phase16a6_thermal_yolo_20261126/train1000_e20_seed20261116/weights/last.pt` | 19,161,242 | 18.27 | `92258ecd8701c4f252e780ad55cfac4513cfab0d573dc6081b981b298f2e9245` | None (standalone Ultralytics) | `0.02` (Thermal) |
| `core` | `thermal_pop_adapted_full_mvr` | Validated reference | `domain_adaptation/pop_adapted_full_mvr.pt` | `outputs/phase16a5_domain_adaptation_20261126/train100_frozen_head_50steps/final.pt` | 11,127,749 | 10.61 | `4d1061b0e1b29969832e6866c138d43b40da99de143cf2a977e5b6ea96165d62` | `facebook/dinov3-vits16-pretrain-lvd1689m` | Target-cal (`POP`) |
| `extended` | `thermal_mixed_replay_1to1` | Validated reference | `domain_adaptation/thermal_mixed_replay_1to1.pt` | `outputs/phase16a5_1_mixed_domain_adaptation_20261126/mixed_1to1_train100_source100/final.pt` | 11,128,069 | 10.61 | `0dd192abcb742bf8be770ab3e1ac4f427aee43c478c82f3e3e000a2253db5a94` | `facebook/dinov3-vits16-pretrain-lvd1689m` | `0.52` (POP) / `0.61` (IR) |
| `extended` | `thermal_dino_unet_box_mask` | Experimental pilot | `thermal/dino_unet_box_mask_ir400.pt` | `outputs/phase16c6_dino_unet_thermal/dino_unet_box_mask/dino_unet_trainable.pt` | 11,743,231 | 11.20 | `4810e3633e019fa84ba8d9c1e01309258080520439a8d1ef6374d1d3ccc92b15` | `facebook/dinov3-vits16-pretrain-lvd1689m` | `mask 0.30 / score 0.70` |
| `extended` | `thermal_dino_unet_pseudo_mask` | Experimental pilot (cal open) | `thermal/dino_unet_pseudo_mask_ir400.pt` | `outputs/phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt` | 11,743,231 | 11.20 | `2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161` | `facebook/dinov3-vits16-pretrain-lvd1689m` | `mask 0.30 / score 0.60` (cal open) |
| `extended` | `rgb_clean_b400_block9` | Validated reference | `rgb/clean_b400_block9_fcos.pt` | `outputs/phase16c3_block9_12_fusion/clean_b400_block9_e20/dinov3_head.pt` | 11,126,641 | 10.61 | `3c73b3646f3f7ae3d871f309c7caf9e4c0629dd7cf61937db61ab26f128c76f9` | `facebook/dinov3-vits16-pretrain-lvd1689m` | `0.62` (clean-B400) |
| `resume` | `rgb_clean_b400_lora_epoch6_interrupted` | Interrupted (ep 6/20) | `resume_candidates/clean_b400_lora_epoch6_latest.pt` | `outputs/phase16a16_few_shot_completion_20261208/train400_lora_mvr_e20_seed20261012/latest.pt` | 12,157,451 | 11.59 | `4787ce972834d215166976bac0c05b6d0186cc4f8abe3cbf55c0473cf4b69f46` | `facebook/dinov3-vits16-pretrain-lvd1689m` | Non-final (resume only) |

**Total transfer payload:**
- **Core tier only (7 files):** `153,378,774` bytes (`146.27 MiB`).
- **Core + Extended (11 files):** `199,119,946` bytes (`189.90 MiB`).
- **All 12 files (including interrupted clean-B400 LoRA resume candidate):** `211,277,397` bytes (`201.49 MiB`).

---

## 2. Separately Obtained Upstream Weights & Artifacts (Not in Transfer Bundle)

1. **DINOv3 ViT-S/16 backbone (`facebook/dinov3-vits16-pretrain-lvd1689m`):** Fetch directly from Hugging Face on the external cluster using an authorized HF account/token after accepting Meta's upstream license.
2. **Pretrained Ultralytics `yolo11s.pt`:** Downloaded automatically by Ultralytics (or placed under `$LOGXY_CHECKPOINT_ROOT/pretrained/yolo11s.pt`) when running YOLO training from scratch.
3. **Datasets (`$LOGXY_DATA_ROOT`):** Acquire directly from official sources (`etri/ForestPersons`, `etri/ForestPersonsIR`, `etri/ForestBelongings`, `POP`, `AIResQ` Zenodo `17405074`, `WiSARD`, `AOS` Zenodo `4024677`/`6382373`).

---

## 3. Post-Transfer Verification Commands

```bash
export PYTHONPATH="$PWD/src:$PWD"
export LOGXY_CHECKPOINT_ROOT="/path/to/transferred/checkpoints"

# Verify all 11 core + extended checkpoints
python scripts/logxy_validate.py checkpoints \
  --manifest configs/checkpoints.json \
  --checkpoint-root "$LOGXY_CHECKPOINT_ROOT" \
  --tier all

# Or verify only the 7 core reference checkpoints
python scripts/logxy_validate.py checkpoints \
  --manifest configs/checkpoints.json \
  --checkpoint-root "$LOGXY_CHECKPOINT_ROOT" \
  --tier core

# Optional: verify interrupted clean-B400 LoRA resume candidate SHA-256
sha256sum "$LOGXY_CHECKPOINT_ROOT/resume_candidates/clean_b400_lora_epoch6_latest.pt"
# Expected: 4787ce972834d215166976bac0c05b6d0186cc4f8abe3cbf55c0473cf4b69f46
```
