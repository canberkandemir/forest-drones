"""Conventional 2D U-Net for independent RGB or thermal segmentation research."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        inputs = self.up(inputs)
        if inputs.shape[-2:] != skip.shape[-2:]:
            inputs = F.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((skip, inputs), dim=1))


class OriginalUNet(nn.Module):
    """Original-style encoder/decoder U-Net with configurable channel widths."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        widths: Sequence[int] = (16, 32, 64, 128, 256),
    ) -> None:
        super().__init__()
        widths = tuple(int(width) for width in widths)
        if len(widths) < 2 or any(width <= 0 for width in widths):
            raise ValueError("U-Net widths must contain at least two positive values")
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("Input and output channels must be positive")

        encoder_channels = (in_channels, *widths[:-1])
        self.encoders = nn.ModuleList(
            DoubleConv(input_width, output_width)
            for input_width, output_width in zip(encoder_channels, widths)
        )
        self.pool = nn.MaxPool2d(2)
        self.decoders = nn.ModuleList(
            UpBlock(widths[index], widths[index - 1], widths[index - 1])
            for index in range(len(widths) - 1, 0, -1)
        )
        self.output_head = nn.Conv2d(widths[0], out_channels, 1)
        self.in_channels = in_channels
        self.widths = widths

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected NCHW input with {self.in_channels} channels, got {tuple(inputs.shape)}"
            )
        features: list[torch.Tensor] = []
        current = inputs
        for index, encoder in enumerate(self.encoders):
            current = encoder(current)
            features.append(current)
            if index < len(self.encoders) - 1:
                current = self.pool(current)
        for decoder, skip in zip(self.decoders, reversed(features[:-1])):
            current = decoder(current, skip)
        logits = self.output_head(current)
        if logits.shape[-2:] != inputs.shape[-2:]:
            logits = F.interpolate(logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        return logits
