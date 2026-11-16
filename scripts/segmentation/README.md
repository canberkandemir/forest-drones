# Segmentation entry points

- `train_original_unet.py`: trains the independent original U-Net against
  explicitly box-derived weak thermal targets with mandatory W&B tracking.
- `evaluate_original_unet.py`: selects proposal settings on calibration100 and
  evaluates derived boxes on val600. It never accesses the locked thermal test.

Future Dino U-Net or nnU-Net work requires separate approval and must not
overwrite this baseline.
