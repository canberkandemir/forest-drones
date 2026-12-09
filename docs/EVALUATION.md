# Evaluation

Canonical bounding-box evaluation uses COCO AP/AP50/AP75 and AR@100 plus
one-to-one IoU=0.50 operating-point precision/recall, visibility recall and
FP/image. Confidence thresholds are selected only on the designated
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
