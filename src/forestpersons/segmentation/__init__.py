"""Segmentation research components kept separate from the detection pipeline."""

from .data import BoxSupervisedThermalDataset, load_coco_split, verify_split_sequences
from .genuine import (
    GenuineMaskDataset,
    SegmentationMetricAccumulator,
    efficient_hd95,
    load_genuine_manifest,
    read_class_id_mask,
    records_for_split,
    validate_genuine_mask_dataset,
)
from .losses import BinarySegmentationLoss, BoxSupervisedSegmentationLoss
from .isic2016 import prepare_isic2016
from .proposals import mask_probabilities_to_detections
from .unet import OriginalUNet

__all__ = [
    "BoxSupervisedSegmentationLoss",
    "BinarySegmentationLoss",
    "BoxSupervisedThermalDataset",
    "GenuineMaskDataset",
    "OriginalUNet",
    "SegmentationMetricAccumulator",
    "efficient_hd95",
    "load_coco_split",
    "load_genuine_manifest",
    "read_class_id_mask",
    "records_for_split",
    "mask_probabilities_to_detections",
    "prepare_isic2016",
    "validate_genuine_mask_dataset",
    "verify_split_sequences",
]
