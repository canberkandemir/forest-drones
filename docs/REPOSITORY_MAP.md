# Repository Map

Stable paths are preserved because reports and external artifacts cite them.
No bulk relocation was performed.

- `src/forestpersons/`: canonical reusable code; `dinov3_detector.py`,
  `evaluation.py`, `experiment_tracking.py`, `runtime.py`, and `paths.py` are
  the primary portability surface.
- `scripts/train_dinov3_mvr_fcos.py`: cached-feature Frozen Full-MVR training.
- `scripts/train_dinov3_lora_mvr_fcos.py`: online Frozen/LoRA MVR training.
- `scripts/evaluate_dinov3_mvr_fcos.py`: cached RGB matched evaluation.
- `scripts/evaluate_forestpersons_ir_zero_shot.py`: online RGB/thermal MVR and
  YOLO evaluation.
- `scripts/infer_logxy.py`: single-image/folder RGB or thermal inference.
- `scripts/logxy_validate.py`: environment/config/dataset/checkpoint validation.
- `configs/`: immutable historical protocols plus portable examples.
- `docs/reports/` and `docs/benchmarks/`: preserved evidence.
- `experiments/`: third-party and hardware-specific adapters.

Root exploratory `test_dinov3.py` and `test_yolo.py` are historical smoke
scripts, not maintained pytest entry points.
