"""Deterministic alignment-tolerant feature fusion for paired RGB/thermal grids."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def window_covers_offset(*, radius: int, stride: int, offset_pixels: float) -> bool:
    """Return whether a square feature window covers an image-space offset."""

    if radius < 0 or stride <= 0 or offset_pixels < 0:
        raise ValueError("radius/offset must be non-negative and stride must be positive")
    return radius * stride >= offset_pixels


def _align_one_layer(
    rgb: torch.Tensor,
    reference: torch.Tensor,
    *,
    radius: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if rgb.shape != reference.shape or rgb.ndim != 3:
        raise ValueError("RGB and reference features must share [H, W, C]")
    if radius < 0:
        raise ValueError("radius must be non-negative")

    height, width, channels = rgb.shape
    rgb_chw = F.normalize(rgb, dim=-1).permute(2, 0, 1).unsqueeze(0)
    reference_normalized = F.normalize(reference, dim=-1)
    kernel = 2 * radius + 1
    candidates = F.unfold(rgb_chw, kernel_size=kernel, padding=radius)
    candidates = candidates.reshape(1, channels, kernel * kernel, height, width)
    candidates = candidates.squeeze(0).permute(2, 3, 1, 0)  # H, W, K, C

    valid_source = torch.ones(
        (1, 1, height, width), dtype=rgb.dtype, device=rgb.device
    )
    valid = F.unfold(valid_source, kernel_size=kernel, padding=radius)
    valid = valid.reshape(kernel * kernel, height, width).permute(1, 2, 0).bool()
    similarity = (candidates * reference_normalized.unsqueeze(2)).sum(dim=-1)
    similarity = similarity.masked_fill(~valid, float("-inf"))
    best_similarity, best_index = similarity.max(dim=-1)
    aligned = candidates.gather(
        2,
        best_index[..., None, None].expand(height, width, 1, channels),
    ).squeeze(2)
    return aligned, best_similarity, best_index


def local_window_reference_fusion(
    rgb_features: torch.Tensor,
    thermal_features: torch.Tensor,
    *,
    radius: int = 2,
    max_rgb_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Align RGB locally to thermal, then preserve thermal as the reference.

    Inputs may be one grid ``[H,W,C]`` or stacked layers ``[L,H,W,C]``.  For
    each thermal query, the RGB feature with the greatest cosine similarity in
    the fixed local window is selected.  Its weight is bounded by
    ``max_rgb_weight`` and decreases continuously to zero for non-positive
    similarity, giving an exact thermal-only fallback without a learned gate.
    """

    if rgb_features.shape != thermal_features.shape:
        raise ValueError("RGB and thermal feature tensors must have identical shape")
    if rgb_features.ndim not in (3, 4):
        raise ValueError("features must have shape [H,W,C] or [L,H,W,C]")
    if not 0.0 <= max_rgb_weight <= 0.5:
        raise ValueError("max_rgb_weight must be in [0, 0.5]")

    squeeze = rgb_features.ndim == 3
    rgb_layers = rgb_features.unsqueeze(0) if squeeze else rgb_features
    thermal_layers = thermal_features.unsqueeze(0) if squeeze else thermal_features
    fused_layers = []
    similarities = []
    indices = []
    rgb_weights = []
    for rgb, thermal in zip(rgb_layers, thermal_layers):
        aligned, similarity, index = _align_one_layer(rgb, thermal, radius=radius)
        weight = max_rgb_weight * similarity.clamp(min=0.0, max=1.0)
        fused = F.normalize(
            (1.0 - weight[..., None]) * F.normalize(thermal, dim=-1)
            + weight[..., None] * aligned,
            dim=-1,
        )
        fused_layers.append(fused)
        similarities.append(similarity)
        indices.append(index)
        rgb_weights.append(weight)
    fused_tensor = torch.stack(fused_layers)
    diagnostics = {
        "best_similarity": torch.stack(similarities),
        "best_index": torch.stack(indices),
        "rgb_weight": torch.stack(rgb_weights),
    }
    if squeeze:
        fused_tensor = fused_tensor.squeeze(0)
        diagnostics = {key: value.squeeze(0) for key, value in diagnostics.items()}
    return fused_tensor, diagnostics
