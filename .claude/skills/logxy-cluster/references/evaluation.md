# Evaluation Workflows & Metric Protocols

All verified evaluators share `src/forestpersons/evaluation.py` (exact COCO
AP/AP50/AP75/AR@100, visibility-stratified recall `R20/R40/R70/R100`,
precision, F1, `FP/image`, FROC curves, and confidence sweeps).

## 1. Mandatory Protocol Guardrails

1. **Reference false-positive budget:** `0.425` FP/image (exact historical
   reference budget across RGB and thermal comparisons).
2. **Calibration-only threshold selection:** Select confidence (and mask)
   thresholds **exclusively** on a disjoint calibration split (`calibration200`
   on RGB, `calibration100` sequence `056` on ForestPersonsIR, `F13–F14` on
   POP, or the disjoint calibration manifest from
   `prepare_full_dataset_manifests.py`). **Never** tune thresholds on
   validation or protected test partitions.
3. **Descriptive FROC vs. calibration-locked deployment thresholds:**
   - **FROC @ 0.425 FP/image (descriptive):** Oracle post-hoc operating point on
     the evaluation split showing ranking/localization capability independent of
     threshold transfer drift.
   - **Calibration-locked operating point (deployment-relevant):** Freezes the
     threshold chosen on the disjoint calibration split and reports actual
     transferred `Recall`, `Precision`, `F1`, and `FP/image` on `val`/`test`.
   Always report **both** and never present a descriptive FROC score as a
   calibration-locked operating result.
4. **High IoU50 recall ≠ accurate localization:** A model can achieve `>95%`
   recall at `IoU >= 0.50` while still producing coarse bounding boxes
   (`AP75 < 0.35`). Always inspect `AP`, `AP75`, `AR@100`, and size-stratified
   IoU50/IoU75 localization coverage alongside IoU50 recall.
5. **Keep protocols separate:** Never compare `ForestPersons holdout1200` (RGB),
   `ForestPersonsIR val600`/`test1376` (thermal), `POP dev200`/`test900`
   (high-altitude thermal), `AIResQ 1988` (independent zero-shot thermal), and
   `ForestBelongings` (conservative confuser attribution) as if matched.
6. **Search-and-Rescue (SAR) Extended Metric Suite (Adopted 2026-12-11, `evaluate_sar_detection_suite`):**
   - Because our primary application is aerial search and rescue under dense
     vegetation, prioritize: (1) recall under fixed FP budgets (`0.15`, `0.25`,
     `0.30`, `0.35`, `0.425` FP/image), (2) heavily occluded & small people,
     (3) independent scene generalization (never mixing pooled and fold-averaged
     LOSO metrics), (4) sufficient spatial localization, and (5) computational
     efficiency.
   - Report standard COCO `AP` (`0.50:0.05:0.95`), `AP50`, `AP75`, `AR@100`
     **strictly separate from `AP25`** (never merge `AP25` into COCO `AP` and
     never claim a lower IoU threshold is a model improvement).
   - Perform independent one-to-one matching and separate FP accounting at
     `IoU ∈ {0.25, 0.50, 0.75}` (`Recall@IoU25/50/75`, `FROC@IoU25` and
     `FROC@IoU50` across all 5 FP budgets), plus median/mean **center
     localization error** (`px` and GT-diagonal normalized) and
     **predicted-to-GT box area ratio**. Applies to `MR-18C`, `MR-23`, and all
     subsequent experiments while preserving historical metrics verbatim.

## 2. Verified Evaluation Commands

### A. ForestPersons RGB — Cached Frozen Full-MVR (`evaluate_dinov3_mvr_fcos.py`)
```bash
python scripts/evaluate_dinov3_mvr_fcos.py \
  --root "$LOGXY_DATA_ROOT/forestpersons" \
  --manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/val_official.json" \
  --final-cache-root "$LOGXY_FEATURE_CACHE_ROOT/final_672" \
  --mvr-cache-root "$LOGXY_FEATURE_CACHE_ROOT/mvr_369_672" \
  --baseline-checkpoint "$BASELINE_CKPT" \
  --mvr-checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/frozen_full_mvr_fcos.pt" \
  --output-dir "$LOGXY_OUTPUT_ROOT/eval/rgb_frozen_full_mvr" \
  --device auto --wandb-mode online
```

### B. ForestPersons RGB — Calibration-Locked YOLO11s (`evaluate_phase13_yolo11s.py`)
```bash
python scripts/evaluate_phase13_yolo11s.py \
  --root "$LOGXY_DATA_ROOT/forestpersons" \
  --calibration-manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/calibration_disjoint.json" \
  --evaluation-manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/val_official.json" \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/yolo11s_train5000_best.pt" \
  --budget 5000 --fp-budget 0.425 \
  --output-dir "$LOGXY_OUTPUT_ROOT/eval/rgb_yolo11s_locked" \
  --device auto --wandb-mode online
```

### C. ForestPersonsIR Thermal — Frozen, LoRA, or YOLO11s (`evaluate_forestpersons_ir_zero_shot.py`)
Use `--detector dinov3_online_mvr` for online Frozen/LoRA Full-MVR checkpoints,
`--detector dinov3_mvr` for cached-style MVR checkpoints, or `--detector yolo11s`:
```bash
# Calibration + val600 evaluation
python scripts/evaluate_forestpersons_ir_zero_shot.py \
  --detector dinov3_online_mvr \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons_ir/pilot_400_100_600_20261110" \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/thermal/lora_r4_qv_full_mvr_train3000.pt" \
  --output-dir "$LOGXY_OUTPUT_ROOT/eval/ir_lora_val600" \
  --device auto --wandb-mode online

# Locked official test1376 evaluation with fixed calibration threshold
python scripts/evaluate_forestpersons_ir_zero_shot.py \
  --detector dinov3_online_mvr \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons_ir/official_test_1376_20261110" \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/thermal/lora_r4_qv_full_mvr_train3000.pt" \
  --test-only --fixed-threshold 0.58 \
  --output-dir "$LOGXY_OUTPUT_ROOT/eval/ir_lora_test1376" \
  --device auto --wandb-mode online
```

### D. POP High-Altitude Thermal (`evaluate_phase15_pop.py`)
```bash
python scripts/evaluate_phase15_pop.py \
  --detector dinov3_mvr \
  --dataset-root "$LOGXY_DATA_ROOT/pop_song_2024/extracted/POP" \
  --dataset-audit "$LOGXY_DATA_ROOT/pop_song_2024/audit.json" \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/domain_adaptation/thermal_mixed_replay_1to1.pt" \
  --source-threshold 0.61 \
  --model-label "thermal_mixed_replay_1to1" \
  --calibration-manifest "$LOGXY_DATA_ROOT/pop_song_2024/phase16a5_adaptation_20261126_v2/manifests/calibration200.json" \
  --development-manifest "$LOGXY_DATA_ROOT/pop_song_2024/phase16a5_adaptation_20261126_v2/manifests/development200.json" \
  --output-dir "$LOGXY_OUTPUT_ROOT/eval/pop_mixed_replay" \
  --device auto --wandb-mode online
```
*(For high-altitude 2×2 SAHI localization coverage and size-stratified tiny/medium/large analysis, use `scripts/run_phase16c5_thermal_sahi.py`.)*

### E. Independent AIResQ Thermal Benchmark (`Phase 16C.2`)
Run sequentially per system with locked source thresholds (`0.61` frozen,
`0.58` lora, `0.02` yolo) and hash-bound SQLite resumable journaling:
```bash
export LOGXY_DATA_ROOT="/path/to/data"
export LOGXY_ARTIFACT_ROOT="/path/to/artifacts"
python scripts/run_phase16c2_model.py frozen --device cuda
python scripts/run_phase16c2_model.py lora --device cuda
python scripts/run_phase16c2_model.py yolo --device cuda
python scripts/report_phase16c2.py
```

### F. ForestBelongings Conservative False-Positive Attribution
Never label an overlap a confirmed FP without conservative person/ignore
exclusion:
```bash
python scripts/evaluate_forestbelongings_confusion.py \
  --annotations "$LOGXY_DATA_ROOT/forestbelongings/annotations/instances.json" \
  --manifest "$LOGXY_DATA_ROOT/forestbelongings/manifests/review_subset.jsonl" \
  --predictions "$LOGXY_OUTPUT_ROOT/inference/forestbelongings_preds.json" \
  --output-dir "$LOGXY_OUTPUT_ROOT/eval/forestbelongings_confusion" \
  --model-name "rgb_frozen_full_mvr" \
  --checkpoint-sha256 "6843d1d519adb2fc26fd13827774c3b8c5c06a3ac6516ac4b394e1edc3f46796" \
  --confidence-threshold 0.59 \
  --wandb-mode online
```

### G. Paired Bootstrap Statistical Validation (`Phase 16C.1`) & Unsupervised Calibration (`Phase 16C.4`)
- Paired sequence-clustered bootstrap (10,000 resamples over 50 sequence folders):
  `scripts/run_phase16c1_statistical_validation.py` + `scripts/finalize_phase16c1_results.py`.
- Unsupervised per-sequence/batch calibration audit on saved predictions:
  `scripts/run_phase16c4_unsupervised_calibration.py --data-root "$LOGXY_DATA_ROOT" --outputs-root "$LOGXY_OUTPUT_ROOT" --output-dir "$LOGXY_OUTPUT_ROOT/eval/phase16c4_repro" --wandb-mode online`.

### H. DinoUNetInspired Evaluation
`scripts/train_dino_unet.py` automatically runs calibration-locked evaluation on
`val` (and optional `--test-annotations` / `--test-manifest`) reporting COCO
`AP`, `AP50`, `AP75`, `AR100`, `recall`, `precision`, `F1`, `R20/R40/R70/R100`,
`fp_per_image`, `eval_ms_per_image`, and `peak_eval_memory_bytes`.
