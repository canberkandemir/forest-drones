"""Hierarchical DINOv3 ConvNeXt-Tiny + Dino U-Net-inspired segmentation adapter.

Extends the MPS-safe Dino U-Net adaptation concepts from ``dino_unet.py`` to hierarchical
multi-scale convolutional backbones (Stage 11.5: ViT-S/16 Web vs. ConvNeXt-Tiny Web) without
modifying historical ViT-S/16 / ViT-L/16 / ViT-B/16 defaults or checkpoints.

Official ``facebook/dinov3-convnext-tiny-pretrain-lvd1689m`` returns five ``hidden_states``:
  - ``[0]``: raw normalized input ``(B, 3, H, W)``
  - ``[1]``: stage 1 ``(B, 96, H/4, W/4)``
  - ``[2]``: stage 2 ``(B, 192, H/8, W/8)``
  - ``[3]``: stage 3 ``(B, 384, H/16, W/16)``
  - ``[4]``: stage 4 ``(B, 768, H/32, W/32)``
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from forestpersons.segmentation.dino_unet import (
    ConvNormAct,
    ConvolutionalAlignmentFusion,
    DecoderBlock,
    FAPM,
    SpatialPriorPyramid,
)
from forestpersons.segmentation.vitl_dino_unet import (
    VITS_REFERENCE_TRAINABLE_PARAMS,
    compute_file_sha256,
    locate_cached_safetensors,
)


CONVNEXT_TINY_EXPECTED_SHA256 = (
    "bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2"
)
CONVNEXT_TINY_REFERENCE_TRAINABLE_PARAMS = 2_911_993


@dataclass(frozen=True)
class ConvNeXtBackboneSpec:
    """Immutable verified specification for a frozen DINOv3 ConvNeXt backbone variant."""

    key: str
    model_id: str
    pretraining_corpus: str
    stage_channels: tuple[int, int, int, int]
    depths: tuple[int, int, int, int]
    stage_indices: tuple[int, int, int, int]
    stage_strides: tuple[int, int, int, int]
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    expected_safetensors_sha256: str | None = None
    notes: str = ""


CONVNEXT_BACKBONE_SPECS: dict[str, ConvNeXtBackboneSpec] = {
    "convnext_tiny_lvd1689m": ConvNeXtBackboneSpec(
        key="convnext_tiny_lvd1689m",
        model_id="facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
        pretraining_corpus="LVD-1689M (Web, distilled from DINOv3 7B)",
        stage_channels=(96, 192, 384, 768),
        depths=(3, 3, 9, 3),
        stage_indices=(1, 2, 3, 4),
        stage_strides=(4, 8, 16, 32),
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        expected_safetensors_sha256=CONVNEXT_TINY_EXPECTED_SHA256,
        notes="Stage 11.5 matched LVD-1689M hierarchical ConvNeXt-Tiny backbone.",
    ),
}


def get_convnext_backbone_spec(spec_key: str) -> ConvNeXtBackboneSpec:
    if spec_key not in CONVNEXT_BACKBONE_SPECS:
        valid = ", ".join(sorted(CONVNEXT_BACKBONE_SPECS))
        raise KeyError(
            f"Unknown ConvNeXt backbone spec {spec_key!r}; expected one of: {valid}"
        )
    return CONVNEXT_BACKBONE_SPECS[spec_key]


def verify_convnext_backbone_cache(
    spec: ConvNeXtBackboneSpec,
    *,
    cache_dir: Path | None = None,
    verify_processor: bool = True,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Verify local safetensors SHA-256, ConvNeXt stage metadata, and official normalization."""

    safetensors_path = locate_cached_safetensors(spec.model_id, cache_dir=cache_dir)
    actual_sha256 = compute_file_sha256(safetensors_path)
    if (
        spec.expected_safetensors_sha256 is not None
        and actual_sha256.lower() != spec.expected_safetensors_sha256.lower()
    ):
        raise ValueError(
            f"SHA-256 mismatch for {spec.model_id}: "
            f"expected {spec.expected_safetensors_sha256}, got {actual_sha256}"
        )

    info: dict[str, Any] = {
        "spec_key": spec.key,
        "model_id": spec.model_id,
        "pretraining_corpus": spec.pretraining_corpus,
        "safetensors_file_name": safetensors_path.name,
        "safetensors_size_bytes": int(safetensors_path.stat().st_size),
        "safetensors_sha256": actual_sha256,
        "expected_safetensors_sha256": spec.expected_safetensors_sha256,
        "snapshot_revision": safetensors_path.parent.name,
        "stage_channels": list(spec.stage_channels),
        "depths": list(spec.depths),
        "stage_indices": list(spec.stage_indices),
        "stage_strides": list(spec.stage_strides),
        "image_mean": list(spec.image_mean),
        "image_std": list(spec.image_std),
    }

    if verify_processor:
        from transformers import AutoConfig, AutoImageProcessor

        cfg = AutoConfig.from_pretrained(spec.model_id, local_files_only=local_files_only)
        proc = AutoImageProcessor.from_pretrained(
            spec.model_id, local_files_only=local_files_only
        )
        proc_mean = tuple(float(v) for v in proc.image_mean)
        proc_std = tuple(float(v) for v in proc.image_std)
        for name, got, want in (
            ("mean", proc_mean, spec.image_mean),
            ("std", proc_std, spec.image_std),
        ):
            if any(abs(a - b) > 1e-5 for a, b in zip(got, want)):
                raise ValueError(
                    f"Processor image_{name} mismatch for {spec.model_id}: got {got}, expected {want}"
                )
        got_channels = tuple(int(v) for v in getattr(cfg, "hidden_sizes", ()))
        if got_channels != spec.stage_channels:
            raise ValueError(
                f"hidden_sizes mismatch for {spec.model_id}: got {got_channels}, expected {spec.stage_channels}"
            )
        got_depths = tuple(int(v) for v in getattr(cfg, "depths", ()))
        if got_depths != spec.depths:
            raise ValueError(
                f"depths mismatch for {spec.model_id}: got {got_depths}, expected {spec.depths}"
            )
        info.update(
            {
                "config_hidden_sizes": list(got_channels),
                "config_depths": list(got_depths),
                "processor_image_mean": list(proc_mean),
                "processor_image_std": list(proc_std),
            }
        )

    return info


class DinoUNetConvNeXtInspired(nn.Module):
    """Frozen hierarchical DINOv3 ConvNeXt + spatial prior + FAPM + U-Net decoder.

    Reuses the exact ``SpatialPriorPyramid``, ``ConvolutionalAlignmentFusion``, ``FAPM``,
    ``DecoderBlock``, and ``full_resolution`` head from ``dino_unet.py`` while replacing the
    four uniform-width ViT ``1×1`` semantic projections with per-stage ``1×1`` projections
    matched to ConvNeXt's hierarchical feature pyramid ``(96, 192, 384, 768)``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        stage_channels: Sequence[int] = (96, 192, 384, 768),
        stage_indices: Sequence[int] = (1, 2, 3, 4),
        stage_strides: Sequence[int] = (4, 8, 16, 32),
        adapter_dim: int = 128,
        fapm_rank: int = 64,
        decoder_channels: Sequence[int] = (32, 64, 128, 256),
        image_mean: Sequence[float] = (0.485, 0.456, 0.406),
        image_std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        stage_channels = tuple(int(c) for c in stage_channels)
        stage_indices = tuple(int(i) for i in stage_indices)
        stage_strides = tuple(int(s) for s in stage_strides)
        decoder_channels = tuple(int(c) for c in decoder_channels)
        if not (len(stage_channels) == len(stage_indices) == len(stage_strides) == len(decoder_channels) == 4):
            raise ValueError("DinoUNetConvNeXtInspired requires exactly four hierarchical stages")
        if any(i <= 0 for i in stage_indices):
            raise ValueError("ConvNeXt stage indices must be positive (skip raw input at index 0)")

        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.stage_channels = stage_channels
        self.stage_indices = stage_indices
        self.stage_strides = stage_strides
        self.adapter_dim = int(adapter_dim)
        self.fapm_rank = int(fapm_rank)
        self.decoder_channels = decoder_channels

        self.spatial_prior = SpatialPriorPyramid(adapter_dim=adapter_dim)
        self.semantic_projections = nn.ModuleList(
            nn.Conv2d(channels, adapter_dim, 1) for channels in stage_channels
        )
        self.fusions = nn.ModuleList(
            ConvolutionalAlignmentFusion(adapter_dim) for _ in stage_channels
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

    def train(self, mode: bool = True) -> "DinoUNetConvNeXtInspired":
        super().train(mode)
        self.backbone.eval()
        return self

    def extract_semantic_grids(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        """Extract frozen hierarchical ConvNeXt feature maps ``[S1, S2, S3, S4]`` in FP32."""

        if inputs.ndim != 4 or inputs.shape[1] != 3:
            raise ValueError(f"Expected RGB NCHW input, got {tuple(inputs.shape)}")
        height, width = inputs.shape[-2:]
        max_stride = max(self.stage_strides)
        if height % max_stride or width % max_stride:
            raise ValueError(
                f"ConvNeXt input height and width must be divisible by {max_stride}; got {(height, width)}"
            )
        normalized = (inputs - self.image_mean) / self.image_std
        with torch.no_grad():
            outputs = self.backbone(pixel_values=normalized, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None or max(self.stage_indices) >= len(hidden_states):
            raise ValueError("ConvNeXt backbone did not return the requested hierarchical stages")

        grids: list[torch.Tensor] = []
        for idx, want_c, stride in zip(self.stage_indices, self.stage_channels, self.stage_strides):
            feat = hidden_states[idx]
            if feat.ndim != 4:
                raise ValueError(f"Expected 4D NCHW tensor at stage index {idx}, got {tuple(feat.shape)}")
            want_hw = (height // stride, width // stride)
            if int(feat.shape[1]) != want_c:
                raise ValueError(
                    f"Stage index {idx} channels mismatch: got {feat.shape[1]}, expected {want_c}"
                )
            if tuple(feat.shape[-2:]) != want_hw:
                raise ValueError(
                    f"Stage index {idx} spatial shape mismatch: got {tuple(feat.shape[-2:])}, expected {want_hw}"
                )
            grids.append(feat.contiguous().float())
        return grids

    def encode_from_semantic_grids(
        self,
        inputs: torch.Tensor,
        semantic_grids: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        if inputs.ndim != 4 or inputs.shape[1] != 3:
            raise ValueError(f"Expected RGB NCHW input, got {tuple(inputs.shape)}")
        if len(semantic_grids) != 4:
            raise ValueError(f"Expected 4 hierarchical semantic grids, got {len(semantic_grids)}")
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
        features4, features8, features16, features32 = self.encode_from_semantic_grids(
            inputs, semantic_grids
        )
        decoded = self.decode16(features32, features16)
        decoded = self.decode8(decoded, features8)
        decoded = self.decode4(decoded, features4)
        decoded = F.interpolate(
            decoded, size=inputs.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.full_resolution(decoded)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_from_semantic_grids(inputs, self.extract_semantic_grids(inputs))

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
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
                f"ConvNeXt adaptation checkpoint mismatch: missing={other_missing}, unexpected={unexpected}"
            )
        if not backbone_missing:
            raise RuntimeError(
                "Expected frozen backbone weights to be absent from ConvNeXt adaptation checkpoint"
            )


def count_convnext_parameters(model: DinoUNetConvNeXtInspired) -> dict[str, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    semantic_proj_params = sum(p.numel() for p in model.semantic_projections.parameters())
    return {
        "total_params": int(total_params),
        "frozen_backbone_params": int(frozen_params),
        "trainable_params": int(trainable_params),
        "semantic_projection_params": int(semantic_proj_params),
        "trainable_delta_vs_vits": int(trainable_params - VITS_REFERENCE_TRAINABLE_PARAMS),
    }


def build_convnext_dino_unet_from_spec(
    spec_key: str = "convnext_tiny_lvd1689m",
    *,
    adapter_dim: int = 128,
    fapm_rank: int = 64,
    decoder_channels: tuple[int, int, int, int] = (32, 64, 128, 256),
    local_files_only: bool = True,
    verify_cache: bool = True,
) -> tuple[DinoUNetConvNeXtInspired, dict[str, Any]]:
    from transformers import AutoModel

    spec = get_convnext_backbone_spec(spec_key)
    cache_info: dict[str, Any] = {}
    if verify_cache:
        cache_info = verify_convnext_backbone_cache(spec, local_files_only=local_files_only)

    backbone = AutoModel.from_pretrained(spec.model_id, local_files_only=local_files_only)
    model = DinoUNetConvNeXtInspired(
        backbone,
        stage_channels=spec.stage_channels,
        stage_indices=spec.stage_indices,
        stage_strides=spec.stage_strides,
        adapter_dim=adapter_dim,
        fapm_rank=fapm_rank,
        decoder_channels=decoder_channels,
        image_mean=spec.image_mean,
        image_std=spec.image_std,
    )
    meta = {
        **cache_info,
        "spec_key": spec.key,
        "model_id": spec.model_id,
        "stage_channels": list(spec.stage_channels),
        "stage_strides": list(spec.stage_strides),
        "adapter_dim": int(adapter_dim),
        "fapm_rank": int(fapm_rank),
        "decoder_channels": list(decoder_channels),
        "parameter_counts": count_convnext_parameters(model),
    }
    return model, meta


def save_convnext_dino_unet_checkpoint(
    path: Path,
    model: DinoUNetConvNeXtInspired,
    *,
    spec: ConvNeXtBackboneSpec,
    backbone_safetensors_sha256: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "logxy_publication_convnext_dino_unet_v1",
        "backbone_spec_key": spec.key,
        "model_id": spec.model_id,
        "pretraining_corpus": spec.pretraining_corpus,
        "backbone_safetensors_sha256": backbone_safetensors_sha256 or spec.expected_safetensors_sha256,
        "stage_channels": list(model.stage_channels),
        "stage_indices": list(model.stage_indices),
        "stage_strides": list(model.stage_strides),
        "adapter_dim": int(model.adapter_dim),
        "fapm_rank": int(model.fapm_rank),
        "decoder_channels": list(model.decoder_channels),
        "image_mean": [float(v) for v in model.image_mean.view(-1).tolist()],
        "image_std": [float(v) for v in model.image_std.view(-1).tolist()],
        "parameter_counts": count_convnext_parameters(model),
        "trainable_state": {
            key: value.detach().cpu().clone()
            for key, value in model.trainable_state_dict().items()
        },
        "extra_meta": dict(extra_meta or {}),
    }
    torch.save(payload, path)
    return compute_file_sha256(path)


def validate_convnext_checkpoint_compatibility(
    payload: dict[str, Any],
    model: DinoUNetConvNeXtInspired,
) -> None:
    fmt = payload.get("format")
    if fmt != "logxy_publication_convnext_dino_unet_v1":
        raise ValueError(
            f"Incompatible checkpoint format={fmt!r}; refusing to load non-ConvNeXt weights"
        )
    ckpt_channels = tuple(int(v) for v in payload.get("stage_channels", ()))
    if ckpt_channels != tuple(model.stage_channels):
        raise ValueError(
            f"Incompatible checkpoint stage_channels={ckpt_channels} for model {model.stage_channels}"
        )
    ckpt_indices = tuple(int(v) for v in payload.get("stage_indices", ()))
    if ckpt_indices != tuple(model.stage_indices):
        raise ValueError(
            f"Incompatible checkpoint stage_indices={ckpt_indices} for model {model.stage_indices}"
        )
    ckpt_adapter = int(payload.get("adapter_dim", -1))
    if ckpt_adapter != int(model.adapter_dim):
        raise ValueError(
            f"Incompatible checkpoint adapter_dim={ckpt_adapter} for model {model.adapter_dim}"
        )
    ckpt_dec = tuple(int(v) for v in payload.get("decoder_channels", ()))
    if ckpt_dec != tuple(model.decoder_channels):
        raise ValueError(
            f"Incompatible checkpoint decoder_channels={ckpt_dec} for model {model.decoder_channels}"
        )
    state = payload.get("trainable_state", {})
    for idx, want_c in enumerate(model.stage_channels):
        key = f"semantic_projections.{idx}.weight"
        if key in state and int(state[key].shape[1]) != want_c:
            raise ValueError(
                f"Incompatible {key} input dim {state[key].shape[1]} for expected {want_c}"
            )


def load_convnext_dino_unet_checkpoint(
    path: Path,
    *,
    device: str | torch.device = "cpu",
    backbone: nn.Module | None = None,
    local_files_only: bool = True,
    verify_cache: bool = True,
) -> tuple[DinoUNetConvNeXtInspired, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != "logxy_publication_convnext_dino_unet_v1":
        raise ValueError(
            f"Incompatible checkpoint format={payload.get('format')!r}; expected ConvNeXt checkpoint"
        )
    spec_key = str(payload["backbone_spec_key"])
    spec = get_convnext_backbone_spec(spec_key)
    decoder_channels = tuple(int(v) for v in payload["decoder_channels"])
    if backbone is None:
        model, meta = build_convnext_dino_unet_from_spec(
            spec_key,
            adapter_dim=int(payload["adapter_dim"]),
            fapm_rank=int(payload["fapm_rank"]),
            decoder_channels=decoder_channels,
            local_files_only=local_files_only,
            verify_cache=verify_cache,
        )
    else:
        model = DinoUNetConvNeXtInspired(
            backbone,
            stage_channels=tuple(int(v) for v in payload["stage_channels"]),
            stage_indices=tuple(int(v) for v in payload["stage_indices"]),
            stage_strides=tuple(int(v) for v in payload["stage_strides"]),
            adapter_dim=int(payload["adapter_dim"]),
            fapm_rank=int(payload["fapm_rank"]),
            decoder_channels=decoder_channels,
            image_mean=tuple(float(v) for v in payload["image_mean"]),
            image_std=tuple(float(v) for v in payload["image_std"]),
        )
        meta = {
            "spec_key": spec.key,
            "model_id": spec.model_id,
            "stage_channels": list(model.stage_channels),
            "parameter_counts": count_convnext_parameters(model),
        }
    validate_convnext_checkpoint_compatibility(payload, model)
    model.load_trainable_state_dict(payload["trainable_state"])
    model.to(device)
    model.eval()
    return model, {
        **meta,
        "checkpoint_payload_meta": {k: v for k, v in payload.items() if k != "trainable_state"},
    }
