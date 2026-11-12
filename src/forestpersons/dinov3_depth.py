"""Reduced-depth DINOv3 extraction and matched three-level MVR detectors."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from .dinov3_detector import (
    DINOv3MVRFCOSHead,
    DINOv3MVRReadout,
    image_to_tensor,
    load_dinov3,
    resize_to_patch_grid,
)
from .thermal_highres import ThermalHighResolutionFCOS


def relative_mvr_layers(depth: int) -> tuple[int, int, int]:
    """Return one-based layers at one-third, two-thirds, and full depth."""

    if depth < 3 or depth % 3:
        raise ValueError("depth must be a positive multiple of three and at least three")
    return depth // 3, 2 * depth // 3, depth


def truncate_dinov3(model: nn.Module, depth: int) -> nn.Module:
    layers = model.model.layer
    if depth < 1 or depth > len(layers):
        raise ValueError(f"depth must be in [1, {len(layers)}], got {depth}")
    model.model.layer = nn.ModuleList(list(layers[:depth]))
    model.config.num_hidden_layers = depth
    return model


def load_dinov3_depth(device: torch.device, depth: int) -> tuple[Any, nn.Module]:
    """Load locally cached ViT-S weights, truncate on CPU, then move to device."""

    processor, model = load_dinov3(torch.device("cpu"))
    truncate_dinov3(model, depth)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return processor, model


@torch.no_grad()
def extract_relative_mvr_features(
    image: Image.Image,
    processor: Any,
    model: nn.Module,
    device: torch.device,
    *,
    depth: int,
    short_side: int = 672,
) -> tuple[torch.Tensor, Any]:
    """Extract normalized relative-third grids and canonical final output."""

    expected = relative_mvr_layers(depth)
    if len(model.model.layer) != depth:
        raise ValueError(f"model has {len(model.model.layer)} blocks, expected {depth}")
    resized, info = resize_to_patch_grid(image, short_side)
    tensor = image_to_tensor(resized, processor, device)
    return extract_relative_mvr_features_from_tensor(
        tensor, info, model, depth=depth,
    )


@torch.no_grad()
def extract_relative_mvr_features_from_tensor(
    tensor: torch.Tensor,
    info: Any,
    model: nn.Module,
    *,
    depth: int,
) -> tuple[torch.Tensor, Any]:
    """Extract MVR-3 grids from an already normalized image tensor."""

    expected = relative_mvr_layers(depth)
    if len(model.model.layer) != depth:
        raise ValueError(f"model has {len(model.model.layer)} blocks, expected {depth}")
    outputs = model(pixel_values=tensor, output_hidden_states=True)
    hidden = outputs.hidden_states
    if hidden is None or len(hidden) != depth + 1:
        raise ValueError(f"expected {depth + 1} hidden states, got {len(hidden or ())}")
    count = info.grid_height * info.grid_width
    grids = []
    for layer in expected[:-1]:
        patches = hidden[layer][0, -count:].reshape(info.grid_height, info.grid_width, -1)
        grids.append(F.normalize(patches.float(), dim=-1))
    final = outputs.last_hidden_state[0, -count:].reshape(info.grid_height, info.grid_width, -1)
    grids.append(F.normalize(final.float(), dim=-1))
    return torch.stack(grids), info


class DepthMVR3FCOS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.detector = DINOv3MVRFCOSHead(layer_count=3)

    @property
    def readout(self) -> DINOv3MVRReadout:
        return self.detector.readout

    def forward(self, features: torch.Tensor):
        return self.detector(features)


class DepthMVR3ThermalFCOS(nn.Module):
    """Trainable MVR-3 context plus the established stride-8 thermal detector."""

    def __init__(self) -> None:
        super().__init__()
        self.readout = DINOv3MVRReadout(layer_count=3)
        self.detector = ThermalHighResolutionFCOS(use_mvr_context=True)

    def forward(self, image: torch.Tensor, features: torch.Tensor):
        return self.detector(image, self.readout(features))
