"""Lightweight localization-quality ranking for fixed thermal FCOS boxes."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.ops import nms


class ThermalProposalQualityPredictor(nn.Module):
    """Predict a soft IoU target from frozen proposal features."""

    def __init__(self, input_dim: int = 167, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("quality features must be [N,D]")
        return self.network(features).squeeze(-1)


def quality_features(
    fused: torch.Tensor,
    raw: dict[str, np.ndarray],
    candidate_indices: np.ndarray,
    image_width: int,
    image_height: int,
) -> torch.Tensor:
    """Build [fused-cell, class, center, base, normalized box geometry]."""
    indices = np.asarray(candidate_indices, dtype=np.int64)
    channels = int(fused.shape[1])
    if fused.ndim != 4 or fused.shape[0] != 1:
        raise ValueError("fused features must be [1,C,H,W]")
    if indices.size == 0:
        return torch.empty((0, channels + 7), dtype=torch.float32, device=fused.device)
    flat = fused[0].permute(1, 2, 0).reshape(-1, channels)
    cell_indices = torch.as_tensor(raw["flat_indices"][indices], dtype=torch.long, device=fused.device)
    cell_features = flat[cell_indices].float()
    cls = torch.as_tensor(raw["class_scores"][indices], dtype=torch.float32, device=fused.device)
    center = torch.as_tensor(raw["centerness_scores"][indices], dtype=torch.float32, device=fused.device)
    base = torch.sqrt((cls * center).clamp(0.0, 1.0))
    boxes = torch.as_tensor(raw["boxes"][indices], dtype=torch.float32, device=fused.device)
    cx = (boxes[:, 0] + boxes[:, 2]) / (2.0 * image_width)
    cy = (boxes[:, 1] + boxes[:, 3]) / (2.0 * image_height)
    width = (boxes[:, 2] - boxes[:, 0]) / image_width
    height = (boxes[:, 3] - boxes[:, 1]) / image_height
    auxiliary = torch.stack((cls, center, base, cx, cy, width, height), dim=1)
    return torch.cat((cell_features, auxiliary), dim=1)


def combine_quality_score(base_score: torch.Tensor, predicted_quality: torch.Tensor) -> torch.Tensor:
    """Predeclared geometric-mean score; no box coordinate changes."""
    return torch.sqrt(base_score.clamp(0.0, 1.0) * predicted_quality.clamp(0.0, 1.0))


def quality_nms(
    boxes: torch.Tensor,
    quality_scores: torch.Tensor,
    *,
    nms_iou: float = 0.5,
    max_detections: int = 100,
) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    return nms(boxes, quality_scores, nms_iou)[:max_detections]
