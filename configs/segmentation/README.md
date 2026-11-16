# Segmentation configurations

Configurations in this directory must state whether supervision is genuine
pixel-level ground truth, weak box-derived targets, or another explicitly
validated source. Never compare weak-target Dice/IoU with genuine segmentation
metrics.

`isic2016_dino_unet_inspired_20261116.json` records the completed Phase 3C
genuine-mask experiment. The name is intentionally qualified: the official
Dino U-Net deformable interaction is CUDA-only and was replaced by an
MPS-compatible convolutional alignment module.
