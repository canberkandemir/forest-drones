"""Optional distributional L/T/R/B regression for the canonical MVR-FCOS head."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch import nn
from torchvision.ops import nms

from .dinov3_detector import (
    PATCH_SIZE,
    DINOv3MVRReadout,
    PreprocessInfo,
)


def reshape_dfl_logits(logits: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Return logits with explicit side/bin axes ``[..., 4, reg_max + 1]``."""

    if reg_max < 1:
        raise ValueError("reg_max must be positive")
    bins = reg_max + 1
    if logits.shape[-2:] == (4, bins):
        return logits
    if logits.shape[-1] != 4 * bins:
        raise ValueError(
            f"Expected final DFL dimension {4 * bins} or [...,4,{bins}], got {logits.shape}"
        )
    return logits.reshape(*logits.shape[:-1], 4, bins)


def dfl_expected_distances(logits: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Decode probability distributions to expected distances in stride units."""

    shaped = reshape_dfl_logits(logits, reg_max)
    support = torch.arange(reg_max + 1, dtype=shaped.dtype, device=shaped.device)
    return (shaped.softmax(dim=-1) * support).sum(dim=-1)


def distribution_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    reg_max: int,
) -> torch.Tensor:
    """Two-bin DFL with strict range validation and mean scalar reduction.

    Targets exactly equal to either endpoint are valid one-hot targets. Values
    outside ``[0, reg_max]`` raise instead of being silently clipped.
    """

    shaped = reshape_dfl_logits(logits, reg_max)
    if not mask.any():
        return shaped.sum() * 0.0
    selected_logits = shaped[mask]
    selected_targets = targets[mask]
    if not torch.isfinite(selected_targets).all():
        raise ValueError("DFL targets must be finite")
    minimum = float(selected_targets.min().detach().cpu())
    maximum = float(selected_targets.max().detach().cpu())
    if minimum < 0.0 or maximum > float(reg_max):
        raise ValueError(
            f"DFL target outside [0,{reg_max}]: min={minimum:.6f}, max={maximum:.6f}"
        )

    left = selected_targets.floor().long()
    right = selected_targets.ceil().long()
    right_weight = selected_targets - left.to(selected_targets.dtype)
    left_weight = 1.0 - right_weight
    flat = selected_logits.reshape(-1, reg_max + 1)
    left_loss = torch.nn.functional.cross_entropy(
        flat, left.reshape(-1), reduction="none"
    ).reshape_as(selected_targets)
    right_loss = torch.nn.functional.cross_entropy(
        flat, right.reshape(-1), reduction="none"
    ).reshape_as(selected_targets)
    return (left_weight * left_loss + right_weight * right_loss).mean()


class DINOv3DFLFCOSHead(nn.Module):
    """Historical shared FCOS tower with only the box predictor made distributional."""

    def __init__(self, input_dim: int = 384, hidden_dim: int = 160, reg_max: int = 32) -> None:
        super().__init__()
        if reg_max < 1:
            raise ValueError("reg_max must be positive")
        self.reg_max = int(reg_max)
        self.proj = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        self.shared = nn.Sequential(
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
        )
        self.regression = None
        self.classification = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.box = nn.Conv2d(hidden_dim, 4 * (self.reg_max + 1), kernel_size=1)
        self.centerness = nn.Conv2d(hidden_dim, 1, kernel_size=1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = features.permute(2, 0, 1).unsqueeze(0)
        hidden = self.shared(self.proj(x))
        class_logits = self.classification(hidden).squeeze(0).squeeze(0)
        height, width = class_logits.shape
        box_logits = self.box(hidden).squeeze(0).permute(1, 2, 0)
        box_logits = box_logits.reshape(height, width, 4, self.reg_max + 1)
        centerness_logits = self.centerness(hidden).squeeze(0).squeeze(0)
        return class_logits, box_logits, centerness_logits


class DINOv3MVRDFLFCOSHead(nn.Module):
    """Full-MVR readout with the optional pure-DFL FCOS regression predictor."""

    def __init__(
        self,
        input_dim: int = 384,
        layer_count: int = 4,
        branch_dim: int = 64,
        hidden_dim: int = 160,
        reg_max: int = 32,
    ) -> None:
        super().__init__()
        self.readout = DINOv3MVRReadout(input_dim, layer_count, branch_dim)
        self.fcos = DINOv3DFLFCOSHead(input_dim, hidden_dim, reg_max)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.fcos(self.readout(features))


def load_compatible_mvr_weights(
    model: DINOv3MVRDFLFCOSHead,
    source_state: dict[str, torch.Tensor],
) -> None:
    """Load every historical Full-MVR tensor except the incompatible box predictor."""

    compatible = {key: value for key, value in source_state.items() if not key.startswith("fcos.box.")}
    result = model.load_state_dict(compatible, strict=False)
    if set(result.missing_keys) != {"fcos.box.weight", "fcos.box.bias"} or result.unexpected_keys:
        raise ValueError(
            f"Unexpected DFL initialization mismatch: missing={result.missing_keys}, "
            f"unexpected={result.unexpected_keys}"
        )


def _decode_distances_to_boxes(
    distances: torch.Tensor,
    flat_indices: torch.Tensor,
    grid_width: int,
    info: PreprocessInfo,
    stride: int,
) -> torch.Tensor:
    grid_y = torch.div(flat_indices, grid_width, rounding_mode="floor").float()
    grid_x = (flat_indices % grid_width).float()
    centers_x = (grid_x + 0.5) * stride
    centers_y = (grid_y + 0.5) * stride
    pixel_distances = distances * float(stride)
    left, top, right, bottom = pixel_distances.unbind(dim=1)
    return torch.stack(
        (
            (centers_x - left).clamp(0, info.resized_width - 1),
            (centers_y - top).clamp(0, info.resized_height - 1),
            (centers_x + right).clamp(0, info.resized_width - 1),
            (centers_y + bottom).clamp(0, info.resized_height - 1),
        ),
        dim=1,
    )


def decode_dfl_fcos_predictions(
    class_logits: torch.Tensor,
    box_logits: torch.Tensor,
    centerness_logits: torch.Tensor,
    info: PreprocessInfo,
    *,
    reg_max: int,
    conf_threshold: float = 0.05,
    nms_threshold: float = 0.50,
    topk: int = 300,
    stride: int = PATCH_SIZE,
) -> list[dict[str, Any]]:
    """Canonical FCOS score/top-k/NMS with probability-decoded distances."""

    class_scores = class_logits.sigmoid().reshape(-1)
    center_scores = centerness_logits.sigmoid().reshape(-1)
    scores = torch.sqrt((class_scores * center_scores).clamp(0.0, 1.0))
    distances = dfl_expected_distances(box_logits, reg_max).reshape(-1, 4)
    keep = torch.nonzero(scores >= conf_threshold, as_tuple=False).flatten()
    if keep.numel() == 0:
        return []
    keep_scores = scores[keep]
    if keep.numel() > topk:
        keep_scores, order = torch.topk(keep_scores, k=topk)
        keep = keep[order]
    height, width = class_logits.shape
    if height * width != distances.shape[0]:
        raise ValueError("FCOS logits and DFL grid shapes do not match")
    boxes = _decode_distances_to_boxes(distances[keep], keep, width, info, stride)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, keep_scores = boxes[valid], keep_scores[valid]
    if boxes.numel() == 0:
        return []
    selected = nms(boxes, keep_scores, nms_threshold)
    scale = torch.tensor(
        [info.scale_x, info.scale_y, info.scale_x, info.scale_y],
        dtype=boxes.dtype,
        device=boxes.device,
    )
    boxes = boxes[selected] / scale
    keep_scores = keep_scores[selected]
    output = []
    for box, score in zip(boxes.detach().cpu(), keep_scores.detach().cpu()):
        x1, y1, x2, y2 = map(float, box.tolist())
        output.append(
            {
                "box": [
                    max(0.0, min(x1, info.original_width - 1.0)),
                    max(0.0, min(y1, info.original_height - 1.0)),
                    max(0.0, min(x2, info.original_width - 1.0)),
                    max(0.0, min(y2, info.original_height - 1.0)),
                ],
                "confidence": float(score),
            }
        )
    return output


def decode_dfl_raw_candidate_arrays(
    class_logits: torch.Tensor,
    box_logits: torch.Tensor,
    centerness_logits: torch.Tensor,
    info: PreprocessInfo,
    *,
    reg_max: int,
    stride: int = PATCH_SIZE,
) -> dict[str, np.ndarray]:
    """Decode every DFL grid cell for geometry/ranking diagnostics."""

    class_scores = class_logits.detach().float().sigmoid().reshape(-1).cpu()
    center_scores = centerness_logits.detach().float().sigmoid().reshape(-1).cpu()
    distances = dfl_expected_distances(box_logits.detach().float(), reg_max).reshape(-1, 4).cpu()
    height, width = class_logits.shape
    indices = torch.arange(height * width)
    boxes = _decode_distances_to_boxes(distances, indices, width, info, stride)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    scale = torch.tensor([info.scale_x, info.scale_y, info.scale_x, info.scale_y])
    boxes = boxes[valid] / scale
    boxes[:, 0::2].clamp_(0, info.original_width - 1.0)
    boxes[:, 1::2].clamp_(0, info.original_height - 1.0)
    probabilities = reshape_dfl_logits(box_logits.detach().float(), reg_max).softmax(-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1).mean(-1).reshape(-1)
    return {
        "boxes": boxes.numpy().astype(np.float32, copy=False),
        "class_scores": class_scores[valid].numpy().astype(np.float32, copy=False),
        "centerness_scores": center_scores[valid].numpy().astype(np.float32, copy=False),
        "flat_indices": indices[valid].numpy().astype(np.int32, copy=False),
        "distance_entropy": entropy[valid].cpu().numpy().astype(np.float32, copy=False),
    }
