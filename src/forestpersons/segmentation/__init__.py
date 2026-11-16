"""Segmentation research components kept separate from the detection pipeline."""

from .data import BoxSupervisedThermalDataset, load_coco_split, verify_split_sequences
from .losses import BoxSupervisedSegmentationLoss
from .proposals import mask_probabilities_to_detections
from .unet import OriginalUNet

__all__ = [
    "BoxSupervisedSegmentationLoss",
    "BoxSupervisedThermalDataset",
    "OriginalUNet",
    "load_coco_split",
    "mask_probabilities_to_detections",
    "verify_split_sequences",
]
