"""MPS-safe Dino U-Net-inspired binary segmentation model.

The official Dino U-Net DINO Adapter uses a compiled multi-scale deformable
attention operation.  That operation is CUDA-only, so this module deliberately
uses ordinary convolutional alignment while retaining the frozen DINOv3
encoder, spatial-prior pyramid, FAPM projection, and U-Net decoder concepts.
It is therefore an adaptation, not a faithful reproduction of Dino U-Net.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


DINO_MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"


def _groups(channels: int) -> int:
    for candidate in (8, 4, 2):
        if channels % candidate == 0:
            return candidate
    return 1


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        *,
        groups: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=groups,
                bias=False,
            ),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.GELU(),
        )


class SpatialPriorPyramid(nn.Module):
    """Image-space features at strides 4, 8, 16, and 32."""

    def __init__(self, adapter_dim: int = 128, base_channels: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvNormAct(3, base_channels, stride=2),
            ConvNormAct(base_channels, base_channels, stride=2),
        )
        self.stage8 = ConvNormAct(base_channels, base_channels * 2, stride=2)
        self.stage16 = ConvNormAct(base_channels * 2, base_channels * 4, stride=2)
        self.stage32 = ConvNormAct(base_channels * 4, base_channels * 4, stride=2)
        self.projections = nn.ModuleList(
            nn.Conv2d(channels, adapter_dim, 1)
            for channels in (base_channels, base_channels * 2, base_channels * 4, base_channels * 4)
        )

    def forward(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        features4 = self.stem(inputs)
        features8 = self.stage8(features4)
        features16 = self.stage16(features8)
        features32 = self.stage32(features16)
        return [
            projection(features)
            for projection, features in zip(
                self.projections, (features4, features8, features16, features32)
            )
        ]


class ConvolutionalAlignmentFusion(nn.Module):
    """MPS-safe replacement for the official CUDA deformable interaction."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mix = nn.Sequential(
            ConvNormAct(channels * 2, channels),
            nn.Conv2d(channels, channels, 1),
        )
        self.gate = nn.Sequential(nn.Conv2d(channels * 2, channels, 1), nn.Sigmoid())

    def forward(self, spatial: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        semantic = F.interpolate(
            semantic, size=spatial.shape[-2:], mode="bilinear", align_corners=False
        )
        combined = torch.cat((spatial, semantic), dim=1)
        gate = self.gate(combined)
        return spatial + self.mix(combined) + gate * semantic


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs * self.layers(inputs)


class FAPM(nn.Module):
    """Feature Adaptive Projection Module following the official formulation."""

    def __init__(self, in_channels: int, rank: int, output_channels: Sequence[int]) -> None:
        super().__init__()
        self.shared_basis = nn.Conv2d(in_channels, rank, 1, bias=False)
        self.specific_bases = nn.ModuleList(
            nn.Conv2d(in_channels, rank, 1, bias=False) for _ in output_channels
        )
        self.film_generators = nn.ModuleList(
            nn.Conv2d(rank, rank * 2, 1, bias=False) for _ in output_channels
        )
        self.refinement_blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        for channels in output_channels:
            self.refinement_blocks.append(
                nn.Sequential(
                    ConvNormAct(rank, channels, kernel_size=1),
                    ConvNormAct(channels, channels, groups=channels),
                    nn.Conv2d(channels, channels, 1, bias=False),
                    SqueezeExcitation(channels),
                )
            )
            self.shortcuts.append(
                nn.Conv2d(rank, channels, 1, bias=False)
                if rank != channels
                else nn.Identity()
            )

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        if len(features) != len(self.specific_bases):
            raise ValueError("FAPM feature count does not match configured scales")
        outputs = []
        for index, feature in enumerate(features):
            shared = self.shared_basis(feature)
            specific = self.specific_bases[index](feature)
            gamma, beta = self.film_generators[index](shared).chunk(2, dim=1)
            modulated = gamma * specific + beta
            outputs.append(
                self.refinement_blocks[index](modulated) + self.shortcuts[index](modulated)
            )
        return outputs


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.project = ConvNormAct(in_channels + skip_channels, out_channels)
        self.refine = ConvNormAct(out_channels, out_channels)

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        inputs = F.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.project(torch.cat((inputs, skip), dim=1)))


class DinoUNetInspired(nn.Module):
    """Frozen DINOv3 + spatial prior + FAPM + U-Net segmentation adaptation."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        hidden_size: int = 384,
        layer_indices: Sequence[int] = (3, 6, 9, 12),
        adapter_dim: int = 128,
        fapm_rank: int = 64,
        decoder_channels: Sequence[int] = (32, 64, 128, 256),
        image_mean: Sequence[float] = (0.485, 0.456, 0.406),
        image_std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        layer_indices = tuple(int(index) for index in layer_indices)
        decoder_channels = tuple(int(value) for value in decoder_channels)
        if len(layer_indices) != 4 or len(decoder_channels) != 4:
            raise ValueError("Dino U-Net-inspired model requires exactly four feature scales")
        if any(index <= 0 for index in layer_indices):
            raise ValueError("DINOv3 layer indices must be positive and one-based")
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.layer_indices = layer_indices
        self.hidden_size = int(hidden_size)
        self.adapter_dim = int(adapter_dim)
        self.fapm_rank = int(fapm_rank)
        self.decoder_channels = decoder_channels
        self.spatial_prior = SpatialPriorPyramid(adapter_dim=adapter_dim)
        self.semantic_projections = nn.ModuleList(
            nn.Conv2d(hidden_size, adapter_dim, 1) for _ in layer_indices
        )
        self.fusions = nn.ModuleList(
            ConvolutionalAlignmentFusion(adapter_dim) for _ in layer_indices
        )
        self.fapm = FAPM(adapter_dim, fapm_rank, decoder_channels)
        self.decode16 = DecoderBlock(decoder_channels[3], decoder_channels[2], decoder_channels[2])
        self.decode8 = DecoderBlock(decoder_channels[2], decoder_channels[1], decoder_channels[1])
        self.decode4 = DecoderBlock(decoder_channels[1], decoder_channels[0], decoder_channels[0])
        self.full_resolution = nn.Sequential(
            ConvNormAct(decoder_channels[0], decoder_channels[0]),
            nn.Conv2d(decoder_channels[0], 1, 1),
        )
        self.register_buffer(
            "image_mean", torch.tensor(tuple(image_mean), dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "image_std", torch.tensor(tuple(image_std), dtype=torch.float32).view(1, 3, 1, 1)
        )

    def train(self, mode: bool = True) -> "DinoUNetInspired":
        super().train(mode)
        self.backbone.eval()
        return self

    def extract_semantic_grids(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        """Extract frozen DINOv3 intermediate spatial grids, skipping CLS + register tokens."""

        if inputs.ndim != 4 or inputs.shape[1] != 3:
            raise ValueError(f"Expected RGB NCHW input, got {tuple(inputs.shape)}")
        height, width = inputs.shape[-2:]
        if height % 16 or width % 16:
            raise ValueError("DINOv3 input height and width must be divisible by 16")
        normalized = (inputs - self.image_mean) / self.image_std
        with torch.no_grad():
            outputs = self.backbone(pixel_values=normalized, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None or max(self.layer_indices) >= len(hidden_states):
            raise ValueError("Backbone did not return the requested intermediate layers")
        grid_height, grid_width = height // 16, width // 16
        patch_count = grid_height * grid_width
        grids: list[torch.Tensor] = []
        for layer_index in self.layer_indices:
            seq = hidden_states[layer_index]
            if seq.shape[1] < patch_count:
                raise ValueError(
                    f"Layer {layer_index} returned {seq.shape[1]} tokens, fewer than "
                    f"required {patch_count} spatial patch tokens"
                )
            # DINOv3 prepends 1 CLS token + num_register_tokens before spatial patches.
            tokens = seq[:, -patch_count:, :]
            if tokens.shape[-1] != self.hidden_size:
                raise ValueError("DINOv3 hidden size differs from model configuration")
            grid = (
                tokens.transpose(1, 2)
                .reshape(inputs.shape[0], self.hidden_size, grid_height, grid_width)
                .contiguous()
            )
            grids.append(grid.float())
        return grids

    def _semantic_features(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        grids = self.extract_semantic_grids(inputs)
        return [
            projection(grid)
            for projection, grid in zip(self.semantic_projections, grids)
        ]

    def encode_from_semantic_grids(
        self,
        inputs: torch.Tensor,
        semantic_grids: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Encode inputs using pre-extracted frozen DINOv3 spatial grids."""

        if inputs.ndim != 4 or inputs.shape[1] != 3:
            raise ValueError(f"Expected RGB NCHW input, got {tuple(inputs.shape)}")
        if len(semantic_grids) != len(self.layer_indices):
            raise ValueError(
                f"Expected {len(self.layer_indices)} semantic grids, got {len(semantic_grids)}"
            )
        spatial = self.spatial_prior(inputs)
        semantic = [
            projection(grid.float())
            for projection, grid in zip(self.semantic_projections, semantic_grids)
        ]
        fused = [
            fusion(spatial_feature, semantic_feature)
            for fusion, spatial_feature, semantic_feature in zip(
                self.fusions, spatial, semantic
            )
        ]
        return self.fapm(fused)

    def encode(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        return self.encode_from_semantic_grids(inputs, self.extract_semantic_grids(inputs))

    def forward_from_semantic_grids(
        self,
        inputs: torch.Tensor,
        semantic_grids: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Forward pass using pre-extracted frozen DINOv3 grids (bit-equivalent to forward)."""

        features4, features8, features16, features32 = self.encode_from_semantic_grids(
            inputs, semantic_grids
        )
        decoded = self.decode16(features32, features16)
        decoded = self.decode8(decoded, features8)
        decoded = self.decode4(decoded, features4)
        decoded = F.interpolate(decoded, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        return self.full_resolution(decoded)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_from_semantic_grids(inputs, self.extract_semantic_grids(inputs))

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only adaptation/decoder weights, excluding the immutable backbone."""

        return {
            key: value
            for key, value in self.state_dict().items()
            if not key.startswith("backbone.")
        }

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        backbone_missing = [key for key in missing if key.startswith("backbone.")]
        other_missing = [key for key in missing if not key.startswith("backbone.")]
        if other_missing or unexpected:
            raise RuntimeError(
                f"Adaptation checkpoint mismatch: missing={other_missing}, unexpected={unexpected}"
            )
        if not backbone_missing:
            raise RuntimeError("Expected frozen backbone weights to be absent from adaptation checkpoint")


def load_dino_unet_inspired(
    *,
    model_id: str = DINO_MODEL_ID,
    local_files_only: bool = True,
    **model_kwargs: Any,
) -> DinoUNetInspired:
    """Load the preserved DINOv3 ViT-S/16 weights and construct the adaptation."""

    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    backbone = AutoModel.from_pretrained(model_id, local_files_only=local_files_only)
    hidden_size = int(backbone.config.hidden_size)
    return DinoUNetInspired(
        backbone,
        hidden_size=hidden_size,
        image_mean=getattr(processor, "image_mean", (0.485, 0.456, 0.406)),
        image_std=getattr(processor, "image_std", (0.229, 0.224, 0.225)),
        **model_kwargs,
    )
