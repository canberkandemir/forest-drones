"""Frozen-DINOv3 feature extraction and lightweight detection head."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.ops import nms
from torchvision.transforms import functional as TF
from transformers import AutoImageProcessor, AutoModel


MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"
PATCH_SIZE = 16


@dataclass(frozen=True)
class PreprocessInfo:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    scale: float
    grid_width: int
    grid_height: int

    @property
    def scale_x(self) -> float:
        return self.resized_width / self.original_width

    @property
    def scale_y(self) -> float:
        return self.resized_height / self.original_height


def choose_device(preferred: str = "auto") -> torch.device:
    if preferred == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if preferred == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    if preferred == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(preferred)


def resize_to_patch_grid(image: Image.Image, short_side: int = 672) -> tuple[Image.Image, PreprocessInfo]:
    width, height = image.size
    scale = short_side / min(width, height)
    resized_width = max(PATCH_SIZE, int(round(width * scale / PATCH_SIZE)) * PATCH_SIZE)
    resized_height = max(PATCH_SIZE, int(round(height * scale / PATCH_SIZE)) * PATCH_SIZE)
    resized = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    return resized, PreprocessInfo(
        original_width=width,
        original_height=height,
        resized_width=resized_width,
        resized_height=resized_height,
        scale=resized_width / width,
        grid_width=resized_width // PATCH_SIZE,
        grid_height=resized_height // PATCH_SIZE,
    )


def image_to_tensor(image: Image.Image, processor: Any, device: torch.device) -> torch.Tensor:
    tensor = TF.to_tensor(image)
    mean = torch.tensor(getattr(processor, "image_mean", [0.485, 0.456, 0.406])).view(3, 1, 1)
    std = torch.tensor(getattr(processor, "image_std", [0.229, 0.224, 0.225])).view(3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.unsqueeze(0).to(device)


def load_dinov3(device: torch.device) -> tuple[Any, nn.Module]:
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return processor, model


@torch.inference_mode()
def extract_patch_features(
    image: Image.Image,
    processor: Any,
    model: nn.Module,
    device: torch.device,
    short_side: int = 672,
) -> tuple[torch.Tensor, PreprocessInfo]:
    resized, info = resize_to_patch_grid(image, short_side=short_side)
    pixel_values = image_to_tensor(resized, processor, device)
    outputs = model(pixel_values=pixel_values)
    tokens = outputs.last_hidden_state[0]
    num_patches = info.grid_height * info.grid_width
    patch_tokens = tokens[-num_patches:].reshape(info.grid_height, info.grid_width, -1)
    return torch.nn.functional.normalize(patch_tokens.float(), dim=-1), info


@torch.inference_mode()
def extract_intermediate_patch_features(
    image: Image.Image,
    processor: Any,
    model: nn.Module,
    device: torch.device,
    short_side: int = 672,
    layer_indices: tuple[int, ...] = (3, 6, 9),
) -> tuple[torch.Tensor, PreprocessInfo]:
    """Extract normalized patch grids after selected one-based transformer blocks."""

    if not layer_indices or any(index <= 0 for index in layer_indices):
        raise ValueError("layer_indices must contain positive one-based block indices")
    resized, info = resize_to_patch_grid(image, short_side=short_side)
    pixel_values = image_to_tensor(resized, processor, device)
    outputs = model(pixel_values=pixel_values, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    if hidden_states is None or max(layer_indices) >= len(hidden_states):
        raise ValueError(
            f"Requested layers {layer_indices}, but model returned {len(hidden_states or ())} hidden states"
        )
    num_patches = info.grid_height * info.grid_width
    grids = []
    for index in layer_indices:
        tokens = hidden_states[index][0]
        patches = tokens[-num_patches:].reshape(info.grid_height, info.grid_width, -1)
        grids.append(F.normalize(patches.float(), dim=-1))
    return torch.stack(grids), info


@torch.inference_mode()
def extract_mvr_and_final_patch_features(
    image: Image.Image,
    processor: Any,
    model: nn.Module,
    device: torch.device,
    short_side: int = 672,
    layer_indices: tuple[int, ...] = (3, 6, 9),
) -> tuple[torch.Tensor, torch.Tensor, PreprocessInfo]:
    """Extract intermediate MVR grids and the canonical normalized final grid.

    This uses one backbone forward while deliberately taking the final tokens
    from ``last_hidden_state``. Some transformer implementations apply a final
    normalization after the last encoder hidden state, so hidden_states[-1]
    must not silently replace the canonical final-layer cache representation.
    """

    if not layer_indices or any(index <= 0 for index in layer_indices):
        raise ValueError("layer_indices must contain positive one-based block indices")
    resized, info = resize_to_patch_grid(image, short_side=short_side)
    pixel_values = image_to_tensor(resized, processor, device)
    outputs = model(pixel_values=pixel_values, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    if hidden_states is None or max(layer_indices) >= len(hidden_states):
        raise ValueError(
            f"Requested layers {layer_indices}, but model returned {len(hidden_states or ())} hidden states"
        )
    num_patches = info.grid_height * info.grid_width
    intermediate = []
    for index in layer_indices:
        patches = hidden_states[index][0, -num_patches:].reshape(
            info.grid_height, info.grid_width, -1
        )
        intermediate.append(F.normalize(patches.float(), dim=-1))
    final = outputs.last_hidden_state[0, -num_patches:].reshape(
        info.grid_height, info.grid_width, -1
    )
    return torch.stack(intermediate), F.normalize(final.float(), dim=-1), info


def cache_path_for_file(cache_root: Path, file_name: str) -> Path:
    return cache_root / Path(file_name).with_suffix(".npz")


def save_feature_cache(path: Path, features: torch.Tensor, info: PreprocessInfo) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=features.detach().cpu().numpy().astype(np.float16),
        original_width=info.original_width,
        original_height=info.original_height,
        resized_width=info.resized_width,
        resized_height=info.resized_height,
        scale=info.scale,
        grid_width=info.grid_width,
        grid_height=info.grid_height,
        patch_size=PATCH_SIZE,
    )


def load_feature_cache(path: Path) -> tuple[torch.Tensor, PreprocessInfo]:
    data = np.load(path)
    features = torch.from_numpy(data["features"].astype(np.float32))
    info = PreprocessInfo(
        original_width=int(data["original_width"]),
        original_height=int(data["original_height"]),
        resized_width=int(data["resized_width"]),
        resized_height=int(data["resized_height"]),
        scale=float(data["scale"]),
        grid_width=int(data["grid_width"]),
        grid_height=int(data["grid_height"]),
    )
    return features, info


def save_mvr_feature_cache(
    path: Path,
    features: torch.Tensor,
    info: PreprocessInfo,
    layer_indices: tuple[int, ...],
) -> None:
    """Save intermediate layers only; the canonical final-layer cache is reused."""

    if features.ndim != 4 or features.shape[0] != len(layer_indices):
        raise ValueError("MVR features must have shape [layers, height, width, channels]")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=features.detach().cpu().numpy().astype(np.float16),
        layer_indices=np.asarray(layer_indices, dtype=np.int16),
        original_width=info.original_width,
        original_height=info.original_height,
        resized_width=info.resized_width,
        resized_height=info.resized_height,
        scale=info.scale,
        grid_width=info.grid_width,
        grid_height=info.grid_height,
        patch_size=PATCH_SIZE,
    )


def load_mvr_feature_cache(path: Path) -> tuple[torch.Tensor, PreprocessInfo, tuple[int, ...]]:
    data = np.load(path)
    features = torch.from_numpy(data["features"].astype(np.float32))
    layer_indices = tuple(int(value) for value in data["layer_indices"].tolist())
    info = PreprocessInfo(
        original_width=int(data["original_width"]),
        original_height=int(data["original_height"]),
        resized_width=int(data["resized_width"]),
        resized_height=int(data["resized_height"]),
        scale=float(data["scale"]),
        grid_width=int(data["grid_width"]),
        grid_height=int(data["grid_height"]),
    )
    if features.shape[:3] != (len(layer_indices), info.grid_height, info.grid_width):
        raise ValueError(f"Corrupt MVR cache shape in {path}: {tuple(features.shape)}")
    return features, info, layer_indices


def select_cached_mvr_layers(
    intermediate: torch.Tensor,
    final: torch.Tensor,
    cached_layers: tuple[int, ...],
    selected_layers: tuple[int, ...],
) -> torch.Tensor:
    """Select an ordered layer subset from canonical intermediate/final caches.

    ``cached_layers`` names only the intermediate tensor planes.  Block 12 is
    represented by the separately cached, post-final-norm feature grid so that
    historical Full-MVR semantics remain unchanged.
    """

    if intermediate.ndim != 4 or final.ndim != 3:
        raise ValueError("Expected intermediate [L,H,W,C] and final [H,W,C] features")
    if intermediate.shape[0] != len(cached_layers):
        raise ValueError("Cached layer metadata does not match the intermediate tensor")
    if tuple(intermediate.shape[1:]) != tuple(final.shape):
        raise ValueError("Intermediate and final feature grids do not align")
    if not selected_layers or len(set(selected_layers)) != len(selected_layers):
        raise ValueError("Selected layers must be non-empty and unique")
    bank = {layer: intermediate[index] for index, layer in enumerate(cached_layers)}
    bank[12] = final
    missing = [layer for layer in selected_layers if layer not in bank]
    if missing:
        raise ValueError(f"Selected layers are unavailable in the cache: {missing}")
    return torch.stack([bank[layer] for layer in selected_layers], dim=0)


def balanced_mvr_branch_dim(layer_count: int, aggregate_channels: int = 256) -> int:
    """Keep the pre-readout aggregate width fixed across layer subsets."""

    if layer_count <= 0 or aggregate_channels <= 0:
        raise ValueError("Layer count and aggregate channels must be positive")
    if aggregate_channels % layer_count:
        raise ValueError("Aggregate channels must be divisible by the layer count")
    return aggregate_channels // layer_count


class DINOv3MVRReadout(nn.Module):
    """Residual multi-layer/multi-resolution readout over frozen patch grids.

    The trainable residual starts at zero, making the initial output exactly the
    normalized final-layer feature. Its Conv/ReLU/pooling/nearest-resize graph is
    intentionally simple so an ANN2SNN conversion can target the readout next.
    """

    def __init__(
        self,
        input_dim: int = 384,
        layer_count: int = 4,
        branch_dim: int = 64,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.layer_count = layer_count
        self.branch_dim = branch_dim
        self.layer_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(input_dim, branch_dim, kernel_size=1),
                    nn.ReLU(inplace=False),
                )
                for _ in range(layer_count)
            ]
        )
        channels = layer_count * branch_dim
        self.fine_context = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.ReLU(inplace=False),
        )
        self.coarse_context = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.ReLU(inplace=False),
        )
        self.residual = nn.Conv2d(channels * 3, input_dim, kernel_size=1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, layer_features: torch.Tensor) -> torch.Tensor:
        if layer_features.ndim != 4:
            raise ValueError("layer_features must have shape [layers, height, width, channels]")
        layers, height, width, channels = layer_features.shape
        if layers != self.layer_count or channels != self.input_dim:
            raise ValueError(
                f"Expected [{self.layer_count}, H, W, {self.input_dim}], got {tuple(layer_features.shape)}"
            )
        projected = []
        for projection, features in zip(self.layer_projections, layer_features):
            projected.append(projection(features.permute(2, 0, 1).unsqueeze(0)))
        native = torch.cat(projected, dim=1)
        fine = F.interpolate(native, scale_factor=2.0, mode="nearest")
        fine = self.fine_context(fine)
        fine = F.avg_pool2d(fine, kernel_size=2, stride=2)
        coarse = F.avg_pool2d(native, kernel_size=2, stride=2, ceil_mode=True)
        coarse = self.coarse_context(coarse)
        coarse = F.interpolate(coarse, size=(height, width), mode="nearest")
        delta = self.residual(torch.cat((native, fine, coarse), dim=1)).squeeze(0)
        reference = layer_features[-1].permute(2, 0, 1)
        fused = F.normalize(reference + delta, dim=0)
        return fused.permute(1, 2, 0)


class DINOv3MVRNativeReadout(nn.Module):
    """Residual multi-layer readout without fine/coarse context branches.

    This ablation preserves the final-layer feature as an exact initialization
    fallback while isolating the contribution of blocks 3/6/9/12 at their
    native patch-grid resolution. The existing full MVR module is intentionally
    left unchanged for checkpoint compatibility.
    """

    def __init__(
        self,
        input_dim: int = 384,
        layer_count: int = 4,
        branch_dim: int = 64,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.layer_count = layer_count
        self.branch_dim = branch_dim
        self.layer_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(input_dim, branch_dim, kernel_size=1),
                    nn.ReLU(inplace=False),
                )
                for _ in range(layer_count)
            ]
        )
        channels = layer_count * branch_dim
        self.residual = nn.Conv2d(channels, input_dim, kernel_size=1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, layer_features: torch.Tensor) -> torch.Tensor:
        if layer_features.ndim != 4:
            raise ValueError("layer_features must have shape [layers, height, width, channels]")
        layers, _height, _width, channels = layer_features.shape
        if layers != self.layer_count or channels != self.input_dim:
            raise ValueError(
                f"Expected [{self.layer_count}, H, W, {self.input_dim}], got {tuple(layer_features.shape)}"
            )
        projected = [
            projection(features.permute(2, 0, 1).unsqueeze(0))
            for projection, features in zip(self.layer_projections, layer_features)
        ]
        native = torch.cat(projected, dim=1)
        delta = self.residual(native).squeeze(0)
        reference = layer_features[-1].permute(2, 0, 1)
        fused = F.normalize(reference + delta, dim=0)
        return fused.permute(1, 2, 0)


class DINOv3DetectionHead(nn.Module):
    """Small dense head over frozen DINO patch tokens."""

    def __init__(self, input_dim: int = 384, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.objectness = nn.Linear(hidden_dim, 1)
        self.box = nn.Linear(hidden_dim, 4)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.net(features)
        objectness_logits = self.objectness(hidden).squeeze(-1)
        raw_box = self.box(hidden)
        return objectness_logits, raw_box


class DINOv3LinearPatchHead(nn.Module):
    """Single linear patch decoder for frozen DINOv3 tokens.

    Each patch independently predicts one objectness logit and one box encoded
    as center offset plus log width/height relative to the patch center.
    """

    def __init__(self, input_dim: int = 384) -> None:
        super().__init__()
        self.prediction = nn.Linear(input_dim, 5)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.prediction(features)
        return raw[..., 0], raw[..., 1:5]


class DINOv3GridDetectionHead(nn.Module):
    """Convolutional grid head that uses neighboring DINO patch tokens."""

    def __init__(self, input_dim: int = 384, hidden_dim: int = 160) -> None:
        super().__init__()
        self.proj = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        self.context = nn.Sequential(
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
        )
        self.objectness = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.box = nn.Conv2d(hidden_dim, 4, kernel_size=1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = features.permute(2, 0, 1).unsqueeze(0)
        hidden = self.context(self.proj(x))
        objectness_logits = self.objectness(hidden).squeeze(0).squeeze(0)
        raw_box = self.box(hidden).squeeze(0).permute(1, 2, 0)
        return objectness_logits, raw_box


class DINOv3FCOSHead(nn.Module):
    """Anchor-free FCOS-style grid head over DINO patch tokens.

    ``tower_mode="shared"`` is the historical implementation and retains the
    exact module names and state dict.  ``tower_mode="decoupled"`` adds an
    independent regression tower; classification uses ``shared`` while box and
    centerness use ``regression``.  The latter can therefore be initialized by
    cloning the trained ``shared`` tower without changing predictor weights.
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 160,
        tower_mode: str = "shared",
    ) -> None:
        super().__init__()
        if tower_mode not in {"shared", "decoupled"}:
            raise ValueError(f"Unsupported FCOS tower mode: {tower_mode}")
        self.tower_mode = tower_mode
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
        self.regression = copy.deepcopy(self.shared) if tower_mode == "decoupled" else None
        self.classification = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.box = nn.Conv2d(hidden_dim, 4, kernel_size=1)
        self.centerness = nn.Conv2d(hidden_dim, 1, kernel_size=1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = features.permute(2, 0, 1).unsqueeze(0)
        projected = self.proj(x)
        classification_hidden = self.shared(projected)
        regression_hidden = (
            self.regression(projected) if self.regression is not None else classification_hidden
        )
        class_logits = self.classification(classification_hidden).squeeze(0).squeeze(0)
        box_raw = self.box(regression_hidden).squeeze(0).permute(1, 2, 0)
        centerness_logits = self.centerness(regression_hidden).squeeze(0).squeeze(0)
        return class_logits, box_raw, centerness_logits


class DINOv3MVRFCOSHead(nn.Module):
    """Multi-layer/multi-resolution readout followed by canonical FCOS."""

    def __init__(
        self,
        input_dim: int = 384,
        layer_count: int = 4,
        branch_dim: int = 64,
        hidden_dim: int = 160,
        tower_mode: str = "shared",
    ) -> None:
        super().__init__()
        self.readout = DINOv3MVRReadout(input_dim, layer_count, branch_dim)
        self.fcos = DINOv3FCOSHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            tower_mode=tower_mode,
        )

    def forward(self, layer_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.fcos(self.readout(layer_features))


class DINOv3UNetFeatureDecoder(nn.Module):
    """Lightweight learned stride-8 decoder over frozen DINOv3 feature grids.

    The trained Full-MVR output is the semantic bottleneck. Blocks 3/6/9 are
    independent skip inputs, each with its own learned projection and 2x
    transposed-convolution upsampling. This is intentionally a small detection
    adaptation, not the segmentation decoder or CUDA-only adapter from Dino
    U-Net.
    """

    def __init__(
        self,
        input_dim: int = 384,
        bottleneck_dim: int = 128,
        skip_dim: int = 32,
        skip_count: int = 3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.skip_count = skip_count
        self.bottleneck = nn.Sequential(
            nn.Conv2d(input_dim, bottleneck_dim, kernel_size=1),
            nn.GroupNorm(16, bottleneck_dim),
            nn.GELU(),
        )
        self.bottleneck_up = nn.ConvTranspose2d(
            bottleneck_dim, bottleneck_dim, kernel_size=2, stride=2
        )
        self.skip_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(input_dim, skip_dim, kernel_size=1),
                    nn.GroupNorm(8, skip_dim),
                    nn.GELU(),
                    nn.ConvTranspose2d(skip_dim, skip_dim, kernel_size=2, stride=2),
                )
                for _ in range(skip_count)
            ]
        )
        fused_dim = bottleneck_dim + skip_count * skip_dim
        self.fusion = nn.Sequential(
            nn.Conv2d(fused_dim, input_dim, kernel_size=3, padding=1),
            nn.GroupNorm(32, input_dim),
            nn.GELU(),
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1, groups=input_dim),
            nn.GELU(),
        )

    def forward(
        self, layer_features: torch.Tensor, bottleneck_features: torch.Tensor
    ) -> torch.Tensor:
        if layer_features.ndim != 4:
            raise ValueError("layer_features must have shape [layers, height, width, channels]")
        layers, height, width, channels = layer_features.shape
        if layers < self.skip_count + 1 or channels != self.input_dim:
            raise ValueError(
                f"Expected at least {self.skip_count + 1} layers with {self.input_dim} channels, "
                f"got {tuple(layer_features.shape)}"
            )
        if bottleneck_features.shape != (height, width, channels):
            raise ValueError("Full-MVR bottleneck and skip-grid shapes do not match")
        bottleneck = bottleneck_features.permute(2, 0, 1).unsqueeze(0)
        decoded = [self.bottleneck_up(self.bottleneck(bottleneck))]
        for projection, features in zip(self.skip_projections, layer_features[: self.skip_count]):
            decoded.append(projection(features.permute(2, 0, 1).unsqueeze(0)))
        spatial_shapes = {tuple(item.shape[-2:]) for item in decoded}
        if len(spatial_shapes) != 1:
            raise RuntimeError(f"Decoder skip shapes do not align: {sorted(spatial_shapes)}")
        output = self.fusion(torch.cat(decoded, dim=1)).squeeze(0)
        return F.normalize(output, dim=0).permute(1, 2, 0)


class DINOv3UNetMVRFCOSHead(nn.Module):
    """Frozen-feature Full-MVR + learned skip decoder + canonical FCOS."""

    feature_stride = 8

    def __init__(
        self,
        input_dim: int = 384,
        layer_count: int = 4,
        branch_dim: int = 64,
        hidden_dim: int = 160,
    ) -> None:
        super().__init__()
        self.readout = DINOv3MVRReadout(input_dim, layer_count, branch_dim)
        self.decoder = DINOv3UNetFeatureDecoder(input_dim=input_dim)
        self.fcos = DINOv3FCOSHead(input_dim=input_dim, hidden_dim=hidden_dim)

    def forward(self, layer_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        context = self.readout(layer_features)
        return self.fcos(self.decoder(layer_features, context))


class NNUNetConvBlock(nn.Module):
    """Two-convolution nnU-Net-style refinement block for 2D feature grids."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(output_dim, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=False),
            nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(output_dim, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=False),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.block(features)


class DINOv3NNUNetFeatureDecoder(nn.Module):
    """Bounded nnU-Net-inspired decoder over Full-MVR and DINOv3 grids.

    This is not the self-configuring nnU-Net framework. It transfers only the
    relevant 2D architectural principles: a progressive contracting/expanding
    path, two-convolution InstanceNorm/LeakyReLU blocks, concatenative skips,
    and configurable channel widths. Box supervision replaces segmentation
    deep supervision. All DINOv3 inputs still originate on the stride-16 patch
    lattice; the stride-8 output is learned refinement, not new image detail.
    """

    def __init__(
        self,
        input_dim: int = 384,
        widths: tuple[int, int, int] = (96, 160, 256),
        semantic_skip_dim: int = 32,
    ) -> None:
        super().__init__()
        width16, width32, width64 = widths
        self.input_dim = input_dim
        self.widths = widths
        self.encoder16 = NNUNetConvBlock(input_dim, width16)
        self.down32 = nn.Conv2d(width16, width32, kernel_size=2, stride=2, bias=False)
        self.encoder32 = NNUNetConvBlock(width32, width32)
        self.down64 = nn.Conv2d(width32, width64, kernel_size=2, stride=2, bias=False)
        self.bottleneck = NNUNetConvBlock(width64, width64)
        self.up32 = nn.ConvTranspose2d(width64, width32, kernel_size=2, stride=2)
        self.decoder32 = NNUNetConvBlock(width32 * 2, width32)
        self.up16 = nn.ConvTranspose2d(width32, width16, kernel_size=2, stride=2)
        self.layer9_skip = nn.Conv2d(input_dim, semantic_skip_dim, kernel_size=1)
        self.decoder16 = NNUNetConvBlock(width16 * 2 + semantic_skip_dim, width16)
        self.up8 = nn.ConvTranspose2d(width16, width16, kernel_size=2, stride=2)
        self.shallow_skips = nn.ModuleList(
            [nn.Conv2d(input_dim, semantic_skip_dim, kernel_size=1) for _ in range(2)]
        )
        self.decoder8 = NNUNetConvBlock(width16 + semantic_skip_dim * 2, width16)
        self.output = nn.Conv2d(width16, input_dim, kernel_size=1)

    @staticmethod
    def _resize_like(features: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if features.shape[-2:] == reference.shape[-2:]:
            return features
        return F.interpolate(
            features, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )

    def forward(
        self, layer_features: torch.Tensor, bottleneck_features: torch.Tensor
    ) -> torch.Tensor:
        if layer_features.ndim != 4:
            raise ValueError("layer_features must have shape [layers, height, width, channels]")
        layers, height, width, channels = layer_features.shape
        if layers != 4 or channels != self.input_dim:
            raise ValueError(
                f"Expected [4, H, W, {self.input_dim}], got {tuple(layer_features.shape)}"
            )
        if bottleneck_features.shape != (height, width, channels):
            raise ValueError("Full-MVR bottleneck and DINOv3 grids do not match")
        if height < 4 or width < 4:
            raise ValueError("nnU-Net-inspired decoder requires a patch grid of at least 4x4")

        context = bottleneck_features.permute(2, 0, 1).unsqueeze(0)
        encoder16 = self.encoder16(context)
        encoder32 = self.encoder32(self.down32(encoder16))
        encoded64 = self.bottleneck(self.down64(encoder32))
        decoded32 = self._resize_like(self.up32(encoded64), encoder32)
        decoded32 = self.decoder32(torch.cat((decoded32, encoder32), dim=1))
        decoded16 = self._resize_like(self.up16(decoded32), encoder16)
        layer9 = self.layer9_skip(layer_features[2].permute(2, 0, 1).unsqueeze(0))
        decoded16 = self.decoder16(torch.cat((decoded16, encoder16, layer9), dim=1))
        decoded8 = self.up8(decoded16)
        shallow = []
        for projection, features in zip(self.shallow_skips, layer_features[:2]):
            projected = projection(features.permute(2, 0, 1).unsqueeze(0))
            shallow.append(self._resize_like(projected, decoded8))
        decoded8 = self.decoder8(torch.cat((decoded8, *shallow), dim=1))
        output = self.output(decoded8).squeeze(0)
        return F.normalize(output, dim=0).permute(1, 2, 0)


class DINOv3NNUNetMVRFCOSHead(nn.Module):
    """Full-MVR + bounded nnU-Net-inspired feature decoder + canonical FCOS."""

    feature_stride = 8

    def __init__(
        self,
        input_dim: int = 384,
        layer_count: int = 4,
        branch_dim: int = 64,
        hidden_dim: int = 160,
        decoder_widths: tuple[int, int, int] = (96, 160, 256),
    ) -> None:
        super().__init__()
        self.readout = DINOv3MVRReadout(input_dim, layer_count, branch_dim)
        self.decoder = DINOv3NNUNetFeatureDecoder(
            input_dim=input_dim, widths=decoder_widths
        )
        self.fcos = DINOv3FCOSHead(input_dim=input_dim, hidden_dim=hidden_dim)

    def forward(self, layer_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        context = self.readout(layer_features)
        return self.fcos(self.decoder(layer_features, context))


class DINOv3MVRNativeFCOSHead(nn.Module):
    """Native-grid multi-layer MVR ablation followed by canonical FCOS."""

    def __init__(
        self,
        input_dim: int = 384,
        layer_count: int = 4,
        branch_dim: int = 64,
        hidden_dim: int = 160,
    ) -> None:
        super().__init__()
        self.readout = DINOv3MVRNativeReadout(input_dim, layer_count, branch_dim)
        self.fcos = DINOv3FCOSHead(input_dim=input_dim, hidden_dim=hidden_dim)

    def forward(self, layer_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.fcos(self.readout(layer_features))


class DINOv3FCOSQualityHead(DINOv3FCOSHead):
    """FCOS head with a learned localization-IoU prediction branch.

    All inherited module names match the canonical stride-16 head, so its
    trained tensors load unchanged while only the 1x1 quality predictor is new.
    """

    def __init__(self, input_dim: int = 384, hidden_dim: int = 160) -> None:
        super().__init__(input_dim=input_dim, hidden_dim=hidden_dim)
        self.quality = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        nn.init.zeros_(self.quality.weight)
        nn.init.zeros_(self.quality.bias)

    def forward(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = features.permute(2, 0, 1).unsqueeze(0)
        hidden = self.shared(self.proj(x))
        class_logits = self.classification(hidden).squeeze(0).squeeze(0)
        box_raw = self.box(hidden).squeeze(0).permute(1, 2, 0)
        centerness_logits = self.centerness(hidden).squeeze(0).squeeze(0)
        quality_logits = self.quality(hidden).squeeze(0).squeeze(0)
        return class_logits, box_raw, centerness_logits, quality_logits


class Stride8FeatureAdapter(nn.Module):
    """Learned 2x upsampling initialized as channel-preserving replication."""

    def __init__(self, channels: int = 160) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            channels,
            channels,
            kernel_size=2,
            stride=2,
            groups=channels,
            bias=False,
        )
        self.mix = nn.Conv2d(channels, channels, kernel_size=1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.upsample.weight.fill_(1.0)
            self.mix.weight.zero_()
            diagonal = torch.arange(self.mix.in_channels)
            self.mix.weight[diagonal, diagonal, 0, 0] = 1.0
            self.mix.bias.zero_()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.mix(self.upsample(features))


class DINOv3Stride8FCOSHead(nn.Module):
    """Single-level FCOS head on a learned stride-8 DINOv3 feature grid.

    Module names for the projection, shared tower, and predictors match
    :class:`DINOv3FCOSHead`, allowing their trained weights to be reused. Only
    ``stride8_adapter`` is new.
    """

    stride = 8

    def __init__(self, input_dim: int = 384, hidden_dim: int = 160) -> None:
        super().__init__()
        self.proj = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        self.stride8_adapter = Stride8FeatureAdapter(hidden_dim)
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
        self.classification = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.box = nn.Conv2d(hidden_dim, 4, kernel_size=1)
        self.centerness = nn.Conv2d(hidden_dim, 1, kernel_size=1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = features.permute(2, 0, 1).unsqueeze(0)
        hidden = self.shared(self.stride8_adapter(self.proj(x)))
        class_logits = self.classification(hidden).squeeze(0).squeeze(0)
        box_raw = self.box(hidden).squeeze(0).permute(1, 2, 0)
        centerness_logits = self.centerness(hidden).squeeze(0).squeeze(0)
        return class_logits, box_raw, centerness_logits


class DINOv3FPNFCOSHead(nn.Module):
    """Lightweight multi-scale FCOS head over DINO patch tokens.

    The fine level keeps the original DINO patch grid at stride 16. Medium and
    coarse levels are pooled from the projected patch grid at strides 32 and 64.
    The original single-scale FCOS `proj`, `shared`, and prediction heads keep
    their module names so compatible weights can be copied from existing FCOS
    checkpoints. Only the medium/coarse pyramid adapters are newly initialized.
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 160,
        levels: tuple[tuple[str, int], ...] = (("fine", 16), ("medium", 32), ("coarse", 64)),
    ) -> None:
        super().__init__()
        self.levels = levels
        self.proj = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        self.pyramid_adapters = nn.ModuleDict(
            {
                "fine": nn.Identity(),
                "medium": nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    nn.GroupNorm(16, hidden_dim),
                    nn.GELU(),
                ),
                "coarse": nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    nn.GroupNorm(16, hidden_dim),
                    nn.GELU(),
                ),
            }
        )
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
        self.classification = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.box = nn.Conv2d(hidden_dim, 4, kernel_size=1)
        self.centerness = nn.Conv2d(hidden_dim, 1, kernel_size=1)

    def forward(self, features: torch.Tensor) -> list[dict[str, Any]]:
        x = features.permute(2, 0, 1).unsqueeze(0)
        fine = self.proj(x)
        level_features: dict[str, torch.Tensor] = {"fine": fine}
        if any(name == "medium" for name, _stride in self.levels):
            level_features["medium"] = torch.nn.functional.avg_pool2d(
                fine,
                kernel_size=2,
                stride=2,
                ceil_mode=True,
            )
        if any(name == "coarse" for name, _stride in self.levels):
            medium_source = level_features.get("medium")
            if medium_source is None:
                medium_source = torch.nn.functional.avg_pool2d(fine, kernel_size=2, stride=2, ceil_mode=True)
            level_features["coarse"] = torch.nn.functional.avg_pool2d(
                medium_source,
                kernel_size=2,
                stride=2,
                ceil_mode=True,
            )

        outputs: list[dict[str, Any]] = []
        for name, stride in self.levels:
            adapted = self.pyramid_adapters[name](level_features[name])
            hidden = self.shared(adapted)
            outputs.append(
                {
                    "level": name,
                    "stride": stride,
                    "class_logits": self.classification(hidden).squeeze(0).squeeze(0),
                    "box_raw": self.box(hidden).squeeze(0).permute(1, 2, 0),
                    "centerness_logits": self.centerness(hidden).squeeze(0).squeeze(0),
                }
            )
        return outputs


def load_compatible_fcos_weights_into_fpn(
    fpn_head: DINOv3FPNFCOSHead,
    fcos_state: dict[str, torch.Tensor],
) -> dict[str, list[str]]:
    """Copy compatible single-scale FCOS weights into the FPN FCOS head."""

    fpn_state = fpn_head.state_dict()
    compatible = {
        name: tensor
        for name, tensor in fcos_state.items()
        if name in fpn_state and fpn_state[name].shape == tensor.shape
    }
    missing, unexpected = fpn_head.load_state_dict(compatible, strict=False)
    return {
        "loaded": sorted(compatible),
        "new_or_unloaded": sorted(missing),
        "unexpected": sorted(unexpected),
    }


def load_compatible_fcos_weights_into_stride8(
    stride8_head: DINOv3Stride8FCOSHead,
    fcos_state: dict[str, torch.Tensor],
) -> dict[str, list[str]]:
    """Load every shape-compatible stride-16 FCOS tensor into a stride-8 head."""

    target_state = stride8_head.state_dict()
    compatible = {
        name: tensor
        for name, tensor in fcos_state.items()
        if name in target_state and target_state[name].shape == tensor.shape
    }
    missing, unexpected = stride8_head.load_state_dict(compatible, strict=False)
    return {
        "loaded": sorted(compatible),
        "new_or_unloaded": sorted(missing),
        "unexpected": sorted(unexpected),
    }


def annotations_to_ground_truth(
    annotations: list[dict[str, Any]], *, require_visibility: bool = True,
) -> list[dict[str, Any]]:
    ground_truth: list[dict[str, Any]] = []
    for annotation in annotations:
        metadata = annotation.get("metadata", {})
        visibility = metadata.get("visibility_level")
        if visibility is None and require_visibility:
            continue
        x, y, width, height = [float(value) for value in annotation["bbox"]]
        ground_truth.append(
            {
                "annotation_id": annotation.get("id"),
                "box": [x, y, x + width, y + height],
                "visibility_level": int(visibility) if visibility is not None else None,
                "pose": metadata.get("pose", "unknown"),
            }
        )
    return ground_truth


def build_dense_targets(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    objectness = torch.zeros((info.grid_height, info.grid_width), dtype=torch.float32)
    box_targets = torch.zeros((info.grid_height, info.grid_width, 4), dtype=torch.float32)
    box_mask = torch.zeros((info.grid_height, info.grid_width), dtype=torch.bool)
    area_by_cell: dict[tuple[int, int], float] = {}
    collisions = 0

    for gt in ground_truth:
        x1 = gt["box"][0] * info.scale_x
        y1 = gt["box"][1] * info.scale_y
        x2 = gt["box"][2] * info.scale_x
        y2 = gt["box"][3] * info.scale_y
        x1 = min(max(x1, 0.0), info.resized_width - 1.0)
        x2 = min(max(x2, 0.0), info.resized_width - 1.0)
        y1 = min(max(y1, 0.0), info.resized_height - 1.0)
        y2 = min(max(y2, 0.0), info.resized_height - 1.0)
        if x2 <= x1 or y2 <= y1:
            continue
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        gx = min(info.grid_width - 1, max(0, int(cx // PATCH_SIZE)))
        gy = min(info.grid_height - 1, max(0, int(cy // PATCH_SIZE)))
        key = (gy, gx)
        area = (x2 - x1) * (y2 - y1)
        if key in area_by_cell:
            collisions += 1
            if area >= area_by_cell[key]:
                continue
        area_by_cell[key] = area
        cell_x = (gx + 0.5) * PATCH_SIZE
        cell_y = (gy + 0.5) * PATCH_SIZE
        objectness[gy, gx] = 1.0
        box_mask[gy, gx] = True
        box_targets[gy, gx] = torch.tensor(
            [
                (cx - cell_x) / PATCH_SIZE,
                (cy - cell_y) / PATCH_SIZE,
                math.log(max((x2 - x1) / PATCH_SIZE, 1e-6)),
                math.log(max((y2 - y1) / PATCH_SIZE, 1e-6)),
            ],
            dtype=torch.float32,
        )
    return objectness, box_targets, box_mask, collisions


def _build_fcos_targets_with_visibility(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    center_sampling_radius: float = 1.5,
    stride: int = PATCH_SIZE,
    grid_height: int | None = None,
    grid_width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    if stride <= 0:
        raise ValueError("stride must be positive")
    grid_height = grid_height if grid_height is not None else info.resized_height // stride
    grid_width = grid_width if grid_width is not None else info.resized_width // stride
    classification = torch.zeros((grid_height, grid_width), dtype=torch.float32)
    box_targets = torch.zeros((grid_height, grid_width, 4), dtype=torch.float32)
    centerness = torch.zeros((grid_height, grid_width), dtype=torch.float32)
    positive_mask = torch.zeros((grid_height, grid_width), dtype=torch.bool)
    assigned_area = torch.full((grid_height, grid_width), float("inf"), dtype=torch.float32)
    owner_visibility = torch.full((grid_height, grid_width), -1, dtype=torch.int16)
    stats = {
        "positive_cells": 0,
        "center_fallbacks": 0,
        "multi_gt_overwrites": 0,
        "annotations_with_positive": 0,
    }

    grid_x = (torch.arange(grid_width, dtype=torch.float32) + 0.5) * stride
    grid_y = (torch.arange(grid_height, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    for gt in ground_truth:
        x1 = max(0.0, min(gt["box"][0] * info.scale_x, info.resized_width - 1.0))
        y1 = max(0.0, min(gt["box"][1] * info.scale_y, info.resized_height - 1.0))
        x2 = max(0.0, min(gt["box"][2] * info.scale_x, info.resized_width - 1.0))
        y2 = max(0.0, min(gt["box"][3] * info.scale_y, info.resized_height - 1.0))
        if x2 <= x1 or y2 <= y1:
            continue
        width = x2 - x1
        height = y2 - y1
        area = width * height
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        left = xx - x1
        top = yy - y1
        right = x2 - xx
        bottom = y2 - yy
        inside_box = (left > 0) & (top > 0) & (right > 0) & (bottom > 0)

        radius = center_sampling_radius * stride
        center_x1 = max(x1, cx - radius)
        center_y1 = max(y1, cy - radius)
        center_x2 = min(x2, cx + radius)
        center_y2 = min(y2, cy + radius)
        inside_center = (xx >= center_x1) & (xx <= center_x2) & (yy >= center_y1) & (yy <= center_y2)
        candidates = inside_box & inside_center

        if not candidates.any():
            gx = min(grid_width - 1, max(0, int(cx // stride)))
            gy = min(grid_height - 1, max(0, int(cy // stride)))
            candidates[gy, gx] = True
            stats["center_fallbacks"] += 1

        assign = candidates & (area < assigned_area)
        overwritten = int((assign & positive_mask).sum().item())
        stats["multi_gt_overwrites"] += overwritten
        if not assign.any():
            continue

        l = (xx[assign] - x1).clamp(min=1e-3)
        t = (yy[assign] - y1).clamp(min=1e-3)
        r = (x2 - xx[assign]).clamp(min=1e-3)
        b = (y2 - yy[assign]).clamp(min=1e-3)
        lr = torch.minimum(l, r) / torch.maximum(l, r)
        tb = torch.minimum(t, b) / torch.maximum(t, b)
        center_targets = torch.sqrt((lr * tb).clamp(min=0.0, max=1.0))

        classification[assign] = 1.0
        positive_mask[assign] = True
        assigned_area[assign] = area
        box_targets[assign] = torch.stack([l, t, r, b], dim=1) / stride
        centerness[assign] = center_targets
        visibility = gt.get("visibility_level")
        owner_visibility[assign] = int(visibility) if visibility is not None else -1
        stats["annotations_with_positive"] += 1

    stats["positive_cells"] = int(positive_mask.sum().item())
    return classification, box_targets, centerness, positive_mask, owner_visibility, stats


def build_fcos_targets(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    center_sampling_radius: float = 1.5,
    stride: int = PATCH_SIZE,
    grid_height: int | None = None,
    grid_width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    classification, boxes, centerness, positive, _visibility, stats = (
        _build_fcos_targets_with_visibility(
            ground_truth,
            info,
            center_sampling_radius=center_sampling_radius,
            stride=stride,
            grid_height=grid_height,
            grid_width=grid_width,
        )
    )
    return classification, boxes, centerness, positive, stats


def build_fcos_targets_with_visibility(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    center_sampling_radius: float = 1.5,
    stride: int = PATCH_SIZE,
    grid_height: int | None = None,
    grid_width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """Build canonical FCOS targets plus the final owning GT visibility per cell."""

    return _build_fcos_targets_with_visibility(
        ground_truth,
        info,
        center_sampling_radius=center_sampling_radius,
        stride=stride,
        grid_height=grid_height,
        grid_width=grid_width,
    )


def build_fcos_targets_with_regression_mask(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    *,
    regression_topk_per_gt: int,
    center_sampling_radius: float = 1.5,
    stride: int = PATCH_SIZE,
    grid_height: int | None = None,
    grid_width: int | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, int],
]:
    """Build standard FCOS targets plus a central regression-only mask.

    Classification keeps the production positive mask. Box and centerness
    supervision retain at most ``regression_topk_per_gt`` final-owned cells
    nearest each GT center. Ownership exactly follows production's
    smallest-area rule, so contested cells cannot supervise two GTs.
    """

    if regression_topk_per_gt <= 0:
        raise ValueError("regression_topk_per_gt must be positive")
    classification, boxes, centerness, positive, stats = build_fcos_targets(
        ground_truth,
        info,
        center_sampling_radius=center_sampling_radius,
        stride=stride,
        grid_height=grid_height,
        grid_width=grid_width,
    )
    height, width = positive.shape
    grid_x = (torch.arange(width, dtype=torch.float32) + 0.5) * stride
    grid_y = (torch.arange(height, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    assigned_area = torch.full((height, width), float("inf"), dtype=torch.float32)
    owner = torch.full((height, width), -1, dtype=torch.long)
    centers: dict[int, tuple[float, float]] = {}

    for gt_index, gt in enumerate(ground_truth):
        x1 = max(0.0, min(gt["box"][0] * info.scale_x, info.resized_width - 1.0))
        y1 = max(0.0, min(gt["box"][1] * info.scale_y, info.resized_height - 1.0))
        x2 = max(0.0, min(gt["box"][2] * info.scale_x, info.resized_width - 1.0))
        y2 = max(0.0, min(gt["box"][3] * info.scale_y, info.resized_height - 1.0))
        if x2 <= x1 or y2 <= y1:
            continue
        area = (x2 - x1) * (y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        centers[gt_index] = (cx, cy)
        inside_box = (xx > x1) & (yy > y1) & (xx < x2) & (yy < y2)
        radius = center_sampling_radius * stride
        inside_center = (
            (xx >= max(x1, cx - radius))
            & (xx <= min(x2, cx + radius))
            & (yy >= max(y1, cy - radius))
            & (yy <= min(y2, cy + radius))
        )
        candidates = inside_box & inside_center
        if not candidates.any():
            gx = min(width - 1, max(0, int(cx // stride)))
            gy = min(height - 1, max(0, int(cy // stride)))
            candidates[gy, gx] = True
        assign = candidates & (area < assigned_area)
        assigned_area[assign] = area
        owner[assign] = gt_index

    regression = torch.zeros_like(positive)
    for gt_index, (cx, cy) in centers.items():
        locations = torch.nonzero((owner == gt_index) & positive, as_tuple=False)
        if locations.numel() == 0:
            continue
        distances = (
            (xx[locations[:, 0], locations[:, 1]] - cx).square()
            + (yy[locations[:, 0], locations[:, 1]] - cy).square()
        )
        order = torch.argsort(distances, stable=True)[:regression_topk_per_gt]
        selected = locations[order]
        regression[selected[:, 0], selected[:, 1]] = True

    result_stats = dict(stats)
    result_stats["regression_positive_cells"] = int(regression.sum().item())
    return classification, boxes, centerness, positive, regression, result_stats


def analyze_fcos_positive_locations(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    *,
    stride: int,
    center_sampling_radius: float = 1.5,
) -> list[dict[str, Any]]:
    """Report final assigned locations per GT using the production FCOS rules."""

    grid_height = info.resized_height // stride
    grid_width = info.resized_width // stride
    grid_x = (torch.arange(grid_width, dtype=torch.float32) + 0.5) * stride
    grid_y = (torch.arange(grid_height, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    assigned_area = torch.full((grid_height, grid_width), float("inf"), dtype=torch.float32)
    owner = torch.full((grid_height, grid_width), -1, dtype=torch.long)
    records: list[dict[str, Any]] = []

    for gt_index, gt in enumerate(ground_truth):
        x1 = max(0.0, min(gt["box"][0] * info.scale_x, info.resized_width - 1.0))
        y1 = max(0.0, min(gt["box"][1] * info.scale_y, info.resized_height - 1.0))
        x2 = max(0.0, min(gt["box"][2] * info.scale_x, info.resized_width - 1.0))
        y2 = max(0.0, min(gt["box"][3] * info.scale_y, info.resized_height - 1.0))
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        record = {
            "gt_index": gt_index,
            "annotation_id": gt.get("annotation_id"),
            "visibility_level": gt.get("visibility_level"),
            "resized_width": width,
            "resized_height": height,
            "resized_area": width * height,
            "positive_locations": 0,
            "used_center_fallback": False,
        }
        records.append(record)
        if width <= 0 or height <= 0:
            continue
        area = width * height
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        left = xx - x1
        top = yy - y1
        right = x2 - xx
        bottom = y2 - yy
        inside_box = (left > 0) & (top > 0) & (right > 0) & (bottom > 0)
        radius = center_sampling_radius * stride
        inside_center = (
            (xx >= max(x1, cx - radius))
            & (xx <= min(x2, cx + radius))
            & (yy >= max(y1, cy - radius))
            & (yy <= min(y2, cy + radius))
        )
        candidates = inside_box & inside_center
        if not candidates.any():
            gx = min(grid_width - 1, max(0, int(cx // stride)))
            gy = min(grid_height - 1, max(0, int(cy // stride)))
            candidates[gy, gx] = True
            record["used_center_fallback"] = True
        assign = candidates & (area < assigned_area)
        assigned_area[assign] = area
        owner[assign] = gt_index

    for gt_index, record in enumerate(records):
        record["positive_locations"] = int((owner == gt_index).sum().item())
    return records


def _make_level_grid(height: int, width: int, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    grid_x = (torch.arange(width, dtype=torch.float32) + 0.5) * float(stride)
    grid_y = (torch.arange(height, dtype=torch.float32) + 0.5) * float(stride)
    return torch.meshgrid(grid_y, grid_x, indexing="ij")


def build_fpn_fcos_targets(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    level_shapes: list[tuple[str, int, int, int]],
    center_sampling_radius: float = 1.5,
    size_ranges: dict[str, tuple[float, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build scale-aware FCOS targets for a lightweight feature pyramid.

    `level_shapes` entries are `(level_name, stride, height, width)`. Distances
    are encoded in units of the level stride, mirroring the single-scale FCOS
    target format where stride is the DINO patch size.
    """

    if size_ranges is None:
        size_ranges = {
            "fine": (0.0, 80.0),
            "medium": (48.0, 192.0),
            "coarse": (128.0, float("inf")),
        }
    targets: list[dict[str, Any]] = []
    assigned_area: dict[str, torch.Tensor] = {}
    stats = {
        "positive_cells": 0,
        "center_fallbacks": 0,
        "multi_gt_overwrites": 0,
        "annotations_with_positive": 0,
    }

    for level_name, stride, height, width in level_shapes:
        targets.append(
            {
                "level": level_name,
                "stride": stride,
                "classification": torch.zeros((height, width), dtype=torch.float32),
                "box_targets": torch.zeros((height, width, 4), dtype=torch.float32),
                "centerness": torch.zeros((height, width), dtype=torch.float32),
                "positive_mask": torch.zeros((height, width), dtype=torch.bool),
            }
        )
        assigned_area[level_name] = torch.full((height, width), float("inf"), dtype=torch.float32)

    for gt in ground_truth:
        x1 = max(0.0, min(gt["box"][0] * info.scale_x, info.resized_width - 1.0))
        y1 = max(0.0, min(gt["box"][1] * info.scale_y, info.resized_height - 1.0))
        x2 = max(0.0, min(gt["box"][2] * info.scale_x, info.resized_width - 1.0))
        y2 = max(0.0, min(gt["box"][3] * info.scale_y, info.resized_height - 1.0))
        if x2 <= x1 or y2 <= y1:
            continue
        width = x2 - x1
        height = y2 - y1
        max_side = max(width, height)
        area = width * height
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        annotation_has_positive = False

        for target in targets:
            level_name = str(target["level"])
            stride = int(target["stride"])
            min_size, max_size = size_ranges.get(level_name, (0.0, float("inf")))
            if not (min_size <= max_side <= max_size):
                continue
            yy, xx = _make_level_grid(
                int(target["classification"].shape[0]),
                int(target["classification"].shape[1]),
                stride,
            )
            left = xx - x1
            top = yy - y1
            right = x2 - xx
            bottom = y2 - yy
            inside_box = (left > 0) & (top > 0) & (right > 0) & (bottom > 0)
            radius = center_sampling_radius * float(stride)
            center_x1 = max(x1, cx - radius)
            center_y1 = max(y1, cy - radius)
            center_x2 = min(x2, cx + radius)
            center_y2 = min(y2, cy + radius)
            inside_center = (xx >= center_x1) & (xx <= center_x2) & (yy >= center_y1) & (yy <= center_y2)
            candidates = inside_box & inside_center

            assign = candidates & (area < assigned_area[level_name])
            overwritten = int((assign & target["positive_mask"]).sum().item())
            stats["multi_gt_overwrites"] += overwritten
            if not assign.any():
                continue

            l = (xx[assign] - x1).clamp(min=1e-3)
            t = (yy[assign] - y1).clamp(min=1e-3)
            r = (x2 - xx[assign]).clamp(min=1e-3)
            b = (y2 - yy[assign]).clamp(min=1e-3)
            lr = torch.minimum(l, r) / torch.maximum(l, r)
            tb = torch.minimum(t, b) / torch.maximum(t, b)
            center_targets = torch.sqrt((lr * tb).clamp(min=0.0, max=1.0))

            target["classification"][assign] = 1.0
            target["positive_mask"][assign] = True
            assigned_area[level_name][assign] = area
            target["box_targets"][assign] = torch.stack([l, t, r, b], dim=1) / float(stride)
            target["centerness"][assign] = center_targets
            annotation_has_positive = True

        if not annotation_has_positive:
            finest = min(targets, key=lambda item: int(item["stride"]))
            stride = int(finest["stride"])
            gx = min(int(finest["classification"].shape[1]) - 1, max(0, int(cx // stride)))
            gy = min(int(finest["classification"].shape[0]) - 1, max(0, int(cy // stride)))
            key_area = assigned_area[str(finest["level"])][gy, gx]
            if area < float(key_area):
                center_x = (gx + 0.5) * stride
                center_y = (gy + 0.5) * stride
                l = max(center_x - x1, 1e-3)
                t = max(center_y - y1, 1e-3)
                r = max(x2 - center_x, 1e-3)
                b = max(y2 - center_y, 1e-3)
                lr = min(l, r) / max(l, r)
                tb = min(t, b) / max(t, b)
                finest["classification"][gy, gx] = 1.0
                finest["positive_mask"][gy, gx] = True
                assigned_area[str(finest["level"])][gy, gx] = area
                finest["box_targets"][gy, gx] = torch.tensor([l, t, r, b], dtype=torch.float32) / float(stride)
                finest["centerness"][gy, gx] = math.sqrt(max(0.0, min(1.0, lr * tb)))
                annotation_has_positive = True
                stats["center_fallbacks"] += 1

        if annotation_has_positive:
            stats["annotations_with_positive"] += 1

    stats["positive_cells"] = sum(int(target["positive_mask"].sum().item()) for target in targets)
    return targets, stats


def decode_predictions(
    objectness_logits: torch.Tensor,
    box_raw: torch.Tensor,
    info: PreprocessInfo,
    conf_threshold: float = 0.05,
    nms_threshold: float = 0.50,
    topk: int = 300,
) -> list[dict[str, Any]]:
    scores = objectness_logits.sigmoid().reshape(-1)
    boxes_raw = box_raw.reshape(-1, 4)
    keep = torch.nonzero(scores >= conf_threshold, as_tuple=False).flatten()
    if keep.numel() == 0:
        return []
    keep_scores = scores[keep]
    if keep.numel() > topk:
        top_scores, top_indices = torch.topk(keep_scores, k=topk)
        keep = keep[top_indices]
        keep_scores = top_scores

    grid_y = torch.div(keep, info.grid_width, rounding_mode="floor").float()
    grid_x = (keep % info.grid_width).float()
    raw = boxes_raw[keep]
    cx = (grid_x + 0.5 + raw[:, 0].clamp(-2.0, 2.0)) * PATCH_SIZE
    cy = (grid_y + 0.5 + raw[:, 1].clamp(-2.0, 2.0)) * PATCH_SIZE
    width = torch.exp(raw[:, 2].clamp(-4.0, 6.0)) * PATCH_SIZE
    height = torch.exp(raw[:, 3].clamp(-4.0, 6.0)) * PATCH_SIZE
    x1 = (cx - 0.5 * width).clamp(0, info.resized_width - 1)
    y1 = (cy - 0.5 * height).clamp(0, info.resized_height - 1)
    x2 = (cx + 0.5 * width).clamp(0, info.resized_width - 1)
    y2 = (cy + 0.5 * height).clamp(0, info.resized_height - 1)
    boxes = torch.stack([x1, y1, x2, y2], dim=1)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[valid]
    keep_scores = keep_scores[valid]
    if boxes.numel() == 0:
        return []
    selected = nms(boxes, keep_scores, nms_threshold)
    boxes = boxes[selected]
    scale = torch.tensor(
        [info.scale_x, info.scale_y, info.scale_x, info.scale_y],
        dtype=boxes.dtype,
        device=boxes.device,
    )
    boxes = boxes / scale
    keep_scores = keep_scores[selected]
    predictions = []
    for box, score in zip(boxes.detach().cpu(), keep_scores.detach().cpu()):
        x1, y1, x2, y2 = [float(value) for value in box.tolist()]
        predictions.append(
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
    return predictions


def decode_fcos_predictions(
    class_logits: torch.Tensor,
    box_raw: torch.Tensor,
    centerness_logits: torch.Tensor,
    info: PreprocessInfo,
    conf_threshold: float = 0.05,
    nms_threshold: float = 0.50,
    topk: int = 300,
    stride: int = PATCH_SIZE,
    quality_logits: torch.Tensor | None = None,
    class_score_power: float = 0.5,
    centerness_score_power: float = 0.5,
    quality_score_power: float = 0.0,
) -> list[dict[str, Any]]:
    class_scores = class_logits.sigmoid().reshape(-1)
    center_scores = centerness_logits.sigmoid().reshape(-1)
    if quality_score_power != 0.0 and quality_logits is None:
        raise ValueError("quality_logits are required when quality_score_power is nonzero")
    if (
        class_score_power == 0.5
        and centerness_score_power == 0.5
        and quality_score_power == 0.0
    ):
        scores = torch.sqrt((class_scores * center_scores).clamp(min=0.0, max=1.0))
    else:
        scores = class_scores.clamp(min=1e-12).pow(class_score_power)
        scores = scores * center_scores.clamp(min=1e-12).pow(centerness_score_power)
        if quality_score_power != 0.0:
            quality_scores = quality_logits.sigmoid().reshape(-1)
            scores = scores * quality_scores.clamp(min=1e-12).pow(quality_score_power)
    boxes_raw = box_raw.reshape(-1, 4)
    keep = torch.nonzero(scores >= conf_threshold, as_tuple=False).flatten()
    if keep.numel() == 0:
        return []
    keep_scores = scores[keep]
    if keep.numel() > topk:
        top_scores, top_indices = torch.topk(keep_scores, k=topk)
        keep = keep[top_indices]
        keep_scores = top_scores

    grid_height, grid_width = class_logits.shape
    if grid_height * grid_width != boxes_raw.shape[0]:
        raise ValueError("FCOS logits and box grid shapes do not match")
    grid_y = torch.div(keep, grid_width, rounding_mode="floor").float()
    grid_x = (keep % grid_width).float()
    centers_x = (grid_x + 0.5) * stride
    centers_y = (grid_y + 0.5) * stride
    distances = torch.nn.functional.softplus(boxes_raw[keep]).clamp(max=128.0) * stride
    left, top, right, bottom = distances.unbind(dim=1)
    boxes = torch.stack(
        [
            (centers_x - left).clamp(0, info.resized_width - 1),
            (centers_y - top).clamp(0, info.resized_height - 1),
            (centers_x + right).clamp(0, info.resized_width - 1),
            (centers_y + bottom).clamp(0, info.resized_height - 1),
        ],
        dim=1,
    )
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[valid]
    keep_scores = keep_scores[valid]
    if boxes.numel() == 0:
        return []
    selected = nms(boxes, keep_scores, nms_threshold)
    boxes = boxes[selected]
    scale = torch.tensor(
        [info.scale_x, info.scale_y, info.scale_x, info.scale_y],
        dtype=boxes.dtype,
        device=boxes.device,
    )
    boxes = boxes / scale
    keep_scores = keep_scores[selected]
    predictions = []
    for box, score in zip(boxes.detach().cpu(), keep_scores.detach().cpu()):
        x1, y1, x2, y2 = [float(value) for value in box.tolist()]
        predictions.append(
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
    return predictions


def decode_fpn_fcos_predictions(
    level_outputs: list[dict[str, Any]],
    info: PreprocessInfo,
    conf_threshold: float = 0.05,
    nms_threshold: float = 0.50,
    topk: int = 300,
) -> list[dict[str, Any]]:
    """Decode and NMS predictions from all FPN FCOS levels together."""

    all_boxes: list[torch.Tensor] = []
    all_scores: list[torch.Tensor] = []
    for output in level_outputs:
        class_logits = output["class_logits"]
        box_raw = output["box_raw"]
        centerness_logits = output["centerness_logits"]
        stride = float(output["stride"])
        height, width = class_logits.shape

        class_scores = class_logits.sigmoid().reshape(-1)
        center_scores = centerness_logits.sigmoid().reshape(-1)
        scores = torch.sqrt((class_scores * center_scores).clamp(min=0.0, max=1.0))
        boxes_raw = box_raw.reshape(-1, 4)
        keep = torch.nonzero(scores >= conf_threshold, as_tuple=False).flatten()
        if keep.numel() == 0:
            continue
        keep_scores = scores[keep]
        grid_y = torch.div(keep, width, rounding_mode="floor").float()
        grid_x = (keep % width).float()
        centers_x = (grid_x + 0.5) * stride
        centers_y = (grid_y + 0.5) * stride
        distances = torch.nn.functional.softplus(boxes_raw[keep]).clamp(max=128.0) * stride
        left, top, right, bottom = distances.unbind(dim=1)
        boxes = torch.stack(
            [
                (centers_x - left).clamp(0, info.resized_width - 1),
                (centers_y - top).clamp(0, info.resized_height - 1),
                (centers_x + right).clamp(0, info.resized_width - 1),
                (centers_y + bottom).clamp(0, info.resized_height - 1),
            ],
            dim=1,
        )
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if valid.any():
            all_boxes.append(boxes[valid])
            all_scores.append(keep_scores[valid])

    if not all_boxes:
        return []
    boxes = torch.cat(all_boxes, dim=0)
    scores = torch.cat(all_scores, dim=0)
    if scores.numel() > topk:
        scores, indices = torch.topk(scores, k=topk)
        boxes = boxes[indices]
    selected = nms(boxes, scores, nms_threshold)
    boxes = boxes[selected]
    scores = scores[selected]
    scale = torch.tensor(
        [info.scale_x, info.scale_y, info.scale_x, info.scale_y],
        dtype=boxes.dtype,
        device=boxes.device,
    )
    boxes = boxes / scale

    predictions = []
    for box, score in zip(boxes.detach().cpu(), scores.detach().cpu()):
        x1, y1, x2, y2 = [float(value) for value in box.tolist()]
        predictions.append(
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
    return predictions
