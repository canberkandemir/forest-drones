# Evaluation

Canonical bounding-box evaluation uses COCO AP/AP50/AP75 and AR@100 plus
one-to-one IoU=0.50 operating-point precision/recall, visibility recall and
FP/image. Starting with MR-18C (2026-12-11) and applying to `MR-23` and future
search-and-rescue experiments, `src/forestpersons/evaluation.py` also provides
`evaluate_sar_detection_suite` and `evaluate_froc_at_iou`, reporting strictly
separate `AP25`, independent one-to-one `Recall/Precision/F1/FP@IoU25/50/75`,
`FROC@IoU25` and `FROC@IoU50` at `0.15, 0.25, 0.30, 0.35, 0.425` FP/image,
center localization error (`px` and GT-diagonal normalized), and predicted-to-GT
bounding-box area ratio without altering historical COCO AP definitions.
Confidence thresholds are selected only on the designated
calibration partition and then frozen. `holdout1200`, independent scene216 and
locked thermal test sequences must not be used for tuning.

RGB `val600`, RGB image-disjoint `holdout1200`, thermal `val600`, sequence-
folder-disjoint diagnostics and acquisition-disjoint cross-dataset tests are
different protocols. Never merge their metrics into a matched comparison.

Cached RGB evaluation example:

```bash
python scripts/evaluate_dinov3_mvr_fcos.py \
  --root "$LOGXY_DATA_ROOT/forestpersons" \
  --manifest "$LOGXY_DATA_ROOT/manifests/val600.json" \
  --final-cache-root "$LOGXY_FEATURE_CACHE_ROOT/final" \
  --mvr-cache-root "$LOGXY_FEATURE_CACHE_ROOT/mvr" \
  --baseline-checkpoint /path/to/final-layer.pt \
  --mvr-checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/frozen_full_mvr_fcos.pt" \
  --output-dir "$LOGXY_OUTPUT_ROOT/evaluation/rgb_val600" --device auto
```

Thermal evaluation uses `evaluate_forestpersons_ir_zero_shot.py`; its W&B and
protocol arguments are required by the selected experiment report. Predictions
and checkpoints are local-only artifacts.

Calibration-locked YOLO evaluation:

```bash
python scripts/evaluate_phase13_yolo11s.py \
  --root "$LOGXY_DATA_ROOT/forestpersons" \
  --calibration-manifest "$LOGXY_DATA_ROOT/manifests/calibration200.json" \
  --evaluation-manifest "$LOGXY_DATA_ROOT/manifests/val600.json" \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/yolo11s_train5000_best.pt" \
  --budget 5000 --output-dir "$LOGXY_OUTPUT_ROOT/evaluation/yolo_val600" \
  --device auto --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY"
```

## Historical SAR Saved-Prediction Re-evaluation (`MR-24`)

To audit historical saved predictions across `IoU 0.25 / 0.50 / 0.75` without retraining or rerunning inference — enforcing `assert_mr24_split_allowed` to block protected `TEST` partitions, verifying historical `AP50/AP75/Recall/FP` reproduction before accepting `AP25`, decomposing localization errors, and computing paired folder/image bootstrap confidence intervals — use:

```bash
python scripts/run_mr24_historical_sar_reevaluation.py \
  --artifact-root "$LOGXY_DATA_ROOT/.." \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr24_historical_sar_reevaluation" \
  --workbook-in "$LOGXY_OUTPUT_ROOT/mr23_joint_dino_unet_fcos/LogXY_Benchmark_20261211_mr23.xlsx" \
  --wandb-mode online --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY"
```

See [`docs/reports/mr24_historical_sar_reevaluation_2026-12-12.md`](reports/mr24_historical_sar_reevaluation_2026-12-12.md) for the verified 49-run non-TEST audit (`W&B qh93g40r`).
