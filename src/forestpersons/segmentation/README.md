# Segmentation research modules

This package is independent from the DINOv3 + Full-MVR + FCOS detector.
`OriginalUNet` implements the conventional encoder–decoder architecture.
ForestPersonsIR currently provides boxes but no verified masks, so the first
baseline uses explicitly weak rectangular targets and is evaluated primarily
through derived person detections. Weak-target agreement is not genuine
segmentation accuracy.

Phase 3A adds a separate, strict path for genuine pixel masks in `genuine.py`.
It is manifest-driven, rejects color masks without an explicit class mapping,
checks image/mask dimensions, exact duplicates and sequence leakage, and keeps
nearest-neighbor mask resizing paired with image augmentation. It must not be
used to relabel boxes as masks. `validate_genuine_dataset.py` performs the
read-only integrity gate; `evaluate_genuine_masks.py` evaluates saved class-ID
PNG predictions with Dice, IoU/mIoU, precision, recall and foreground HD95.

No genuine-mask dataset was local on 2026-11-16, so this path has not produced
research metrics or a checkpoint. Actual training/evaluation must initialize
online W&B under group `phase3_genuine_segmentation`; datasets, masks, images
and checkpoints are not uploaded.

Phase 3B adds `isic2016.py` for official image/mask pairing, exact-duplicate
handling and deterministic train/calibration partitioning. The completed
Original U-Net experiment uses genuine lesion masks and is scientifically
separate from the earlier weak rectangular ForestPersonsIR targets.

Phase 3C adds `dino_unet.py`, an explicitly named Dino U-Net-inspired MPS
adaptation. It keeps a frozen DINOv3 ViT-S/16, a four-scale image-space spatial
prior, the official FAPM modulation/refinement formulation and a U-Net decoder.
The official custom CUDA multi-scale deformable interaction is unavailable on
Apple MPS and is replaced by standard convolutional alignment fusion. This
difference prevents describing the model as a faithful reproduction.
