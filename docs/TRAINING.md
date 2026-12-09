# Training

Training is protocol-driven. Copy commands from the original report/config and
change only machine paths and explicit device unless a new experiment has been
approved. W&B initialization is mandatory and online by default.

Frozen cached-feature Full-MVR example:

```bash
python scripts/train_dinov3_mvr_fcos.py --arm mvr \
  --root "$LOGXY_DATA_ROOT/forestpersons" \
  --manifest "$LOGXY_DATA_ROOT/manifests/train5000.json" \
  --final-cache-root "$LOGXY_FEATURE_CACHE_ROOT/forestpersons/final" \
  --mvr-cache-root "$LOGXY_FEATURE_CACHE_ROOT/forestpersons/mvr" \
  --output-dir "$LOGXY_OUTPUT_ROOT/training/frozen_mvr" \
  --epochs 20 --lr 3e-4 --seed 20261012 --device auto \
  --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY" \
  --wandb-run-name frozen_mvr_train5000
```

Online LoRA example (requires images and a verified initial MVR head):

```bash
python scripts/train_dinov3_lora_mvr_fcos.py --arm lora \
  --root "$LOGXY_DATA_ROOT/forestpersons" \
  --manifest "$LOGXY_DATA_ROOT/manifests/train5000.json" \
  --init-mvr-checkpoint "$LOGXY_CHECKPOINT_ROOT/rgb/frozen_full_mvr_fcos.pt" \
  --output-dir "$LOGXY_OUTPUT_ROOT/training/lora_mvr" \
  --epochs 2 --gradient-accumulation 4 --lr-lora 1e-4 --lr-head 3e-4 \
  --seed 20261012 --device auto --wandb-project "$WANDB_PROJECT" \
  --wandb-entity "$WANDB_ENTITY" --wandb-run-name lora_mvr_train5000
```

These preserve historical defaults and FP32. CUDA reduced precision is not
enabled by these reproduction commands. YOLO commands are experiment-specific;
use the isolated YOLO environment. A prepared RGB YOLO dataset can be trained
with the fixed Phase 13 entry point:

```bash
python scripts/train_phase13_yolo11s.py \
  --data-yaml "$LOGXY_DATA_ROOT/yolo/forestpersons/data.yaml" \
  --model "$LOGXY_CHECKPOINT_ROOT/pretrained/yolo11s.pt" \
  --output-dir "$LOGXY_OUTPUT_ROOT/training/yolo11s_train5000" \
  --budget 5000 --epochs 20 --batch 8 --imgsz 640 --workers 4 \
  --device auto --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY"
```

The original main YOLO benchmark used a different 47-epoch completed schedule;
reproduce it only from its report, not by relabelling the command above.
