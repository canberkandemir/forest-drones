"""Genuine image-space stride-8 thermal detail branch for FCOS."""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F

from .dinov3_detector import DINOv3FCOSHead


class DepthwisePointwiseBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels, kernel_size=3, stride=stride,
                padding=1, groups=in_channels, bias=False,
            ),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class ThermalStride8DetailStem(nn.Module):
    """Small CNN whose stride-8 samples come directly from thermal pixels."""

    stride = 8

    def __init__(self, output_dim: int = 160) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            DepthwisePointwiseBlock(32, 64, stride=2),
            DepthwisePointwiseBlock(64, output_dim, stride=2),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("thermal image tensor must be [B,3,H,W]")
        return self.layers(image)


class ThermalHighResolutionFCOS(nn.Module):
    """Stride-8 thermal detail with an optional frozen Full-MVR context input.

    Full-MVR features are bilinearly aligned to the genuine image-derived
    stride-8 grid. Interpolation therefore supplies context only; it is not
    presented as new high-resolution detail.
    """

    stride = 8

    def __init__(self, *, use_mvr_context: bool, channels: int = 160) -> None:
        super().__init__()
        self.use_mvr_context = bool(use_mvr_context)
        self.detail = ThermalStride8DetailStem(channels)
        self.context_projection = nn.Sequential(
            nn.Conv2d(384, channels, kernel_size=1, bias=False),
            nn.GroupNorm(16, channels),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(16, channels),
            nn.GELU(),
        )
        self.fcos = DINOv3FCOSHead(input_dim=channels, hidden_dim=channels)

    def forward(
        self, thermal_image: torch.Tensor, mvr_features: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        detail = self.detail(thermal_image)
        if self.use_mvr_context:
            if mvr_features is None or mvr_features.ndim != 3 or mvr_features.shape[-1] != 384:
                raise ValueError("MVR context must be [H,W,384]")
            context = mvr_features.permute(2, 0, 1).unsqueeze(0)
            context = self.context_projection(context)
            context = F.interpolate(
                context, size=detail.shape[-2:], mode="bilinear", align_corners=False
            )
        else:
            context = torch.zeros_like(detail)
        fused = self.fusion(torch.cat((detail, context), dim=1))
        return self.fcos(fused.squeeze(0).permute(1, 2, 0))


def load_compatible_fcos_predictors(
    model: ThermalHighResolutionFCOS, source: DINOv3FCOSHead
) -> dict[str, list[str]]:
    """Reuse every shape-compatible FCOS tensor and report the new projection."""

    source_state = source.state_dict()
    target_state = model.fcos.state_dict()
    compatible = {
        name: value for name, value in source_state.items()
        if name in target_state and target_state[name].shape == value.shape
    }
    missing, unexpected = model.fcos.load_state_dict(compatible, strict=False)
    return {
        "loaded": sorted(compatible),
        "new": sorted(missing),
        "unexpected": sorted(unexpected),
    }


def clone_common_initialization(
    source: ThermalHighResolutionFCOS, *, use_mvr_context: bool
) -> ThermalHighResolutionFCOS:
    """Create another arm with byte-identical common initial parameters."""

    target = ThermalHighResolutionFCOS(use_mvr_context=use_mvr_context)
    target.load_state_dict(copy.deepcopy(source.state_dict()), strict=True)
    return target
