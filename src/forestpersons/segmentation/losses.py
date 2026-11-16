"""Losses for explicitly weak box-supervised segmentation targets."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    reduce_dims = tuple(range(1, probabilities.ndim))
    intersection = (probabilities * targets).sum(dim=reduce_dims)
    denominator = probabilities.sum(dim=reduce_dims) + targets.sum(dim=reduce_dims)
    return (1.0 - (2.0 * intersection + epsilon) / (denominator + epsilon)).mean()


class BoxSupervisedSegmentationLoss(nn.Module):
    """BCE plus Dice against rectangular weak targets, never true person masks."""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0) -> None:
        super().__init__()
        if bce_weight < 0 or dice_weight < 0 or bce_weight + dice_weight <= 0:
            raise ValueError("Loss weights must be non-negative with a positive sum")
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        if logits.shape != targets.shape:
            raise ValueError(f"Logit/target shape mismatch: {logits.shape} != {targets.shape}")
        targets = targets.to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        dice = soft_dice_loss(logits, targets)
        total = self.bce_weight * bce + self.dice_weight * dice
        return {"loss": total, "bce": bce, "dice": dice}


class BinarySegmentationLoss(nn.Module):
    """BCE plus soft Dice for genuine binary pixel masks."""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0) -> None:
        super().__init__()
        if bce_weight < 0 or dice_weight < 0 or bce_weight + dice_weight <= 0:
            raise ValueError("Loss weights must be non-negative with a positive sum")
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        if logits.shape != targets.shape:
            raise ValueError(f"Logit/target shape mismatch: {logits.shape} != {targets.shape}")
        targets = targets.to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        dice = soft_dice_loss(logits, targets)
        total = self.bce_weight * bce + self.dice_weight * dice
        return {"loss": total, "bce": bce, "dice": dice}
