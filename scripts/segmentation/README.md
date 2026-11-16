# Segmentation entry points

- `train_original_unet.py`: trains the independent original U-Net against
  explicitly box-derived weak thermal targets with mandatory W&B tracking.
- `evaluate_original_unet.py`: selects proposal settings on calibration100 and
  evaluates derived boxes on val600. It never accesses the locked thermal test.

- `train_isic2016_original_unet.py` and
  `evaluate_isic2016_original_unet.py`: completed Phase 3B genuine-mask ISIC
  baseline.
- `train_isic2016_dino_unet.py` and
  `evaluate_isic2016_dino_unet.py`: Phase 3C MPS-safe Dino U-Net-inspired
  training, calibration and locked official-test evaluation. They require a
  locally cached DINOv3 ViT-S/16 and online W&B by default.

These entry points write separate outputs and never alter detection models.
