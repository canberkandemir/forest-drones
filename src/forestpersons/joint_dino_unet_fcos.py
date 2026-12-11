"""MR-23: Controlled four-arm Joint FCOS Detection and Dino U-Net Segmentation models.

Preserves all canonical reference architectures untouched (`DINOv3MVRFCOSHead` and
`DinoUNetInspired` remain unchanged) while providing clean, matched experimental wrappers
for the four MR-23 arms on frozen DINOv3 ViT-S/16 (`blocks 3, 6, 9, 12`):

- Arm A (`FullMVRFCOSEndToEnd`): Frozen DINOv3 -> Full-MVR (`stride=16`) -> FCOS head.
- Arm B (`DinoUNetJointFCOS` with `enable_seg_head=False`): Frozen DINOv3 -> SpatialPrior +
  FAPM + Dino U-Net decoder (`d8` + pooled `d4`, `96 ch`, `stride=8`) -> FCOS head.
- Arm C (`DinoUNetJointFCOS` with `enable_fcos_head=False`): Frozen DINOv3 -> SpatialPrior +
  FAPM + Dino U-Net decoder -> full-resolution segmentation head (`stride=1`, exact parity
  with `DinoUNetInspired`).
- Arm D (`DinoUNetJointFCOS` with both heads enabled): Frozen DINOv3 -> shared Dino U-Net
  decoder -> joint FCOS detection head (`stride=8`) + full-resolution segmentation head
  (`stride=1`), optimizing `L_total = L_FCOS + lambda_seg * L_segmentation`.

Supports both live end-to-end DINOv3 execution AND mathematically identical pre-extracted
frozen DINOv3 intermediate feature tensors (`semantic_grids`) for fast sequential training
on Apple MPS / CUDA / CPU without modifying backbone behavior.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import nms

from .detection import box_iou
from .dinov3_detector import (
    DINOv3FCOSHead,
    DINOv3MVRReadout,
    PATCH_SIZE,
    PreprocessInfo,
    build_fcos_targets,
    decode_fcos_predictions,
)
from .segmentation.dino_unet import (
    ConvNormAct,
    ConvolutionalAlignmentFusion,
    DINO_MODEL_ID,
    DecoderBlock,
    FAPM,
    SpatialPriorPyramid,
)
from .segmentation.losses import BinarySegmentationLoss
from .segmentation.proposals import aggregate_component_confidence, mask_probabilities_to_detections

ALLOWED_MR23_SPLITS = frozenset({"train", "calibration", "val"})


def assert_mr23_split_allowed(split: str) -> None:
    """Hard split-isolation guard keeping protected test1376 strictly locked."""

    s = split.strip().lower()
    if s not in ALLOWED_MR23_SPLITS or "test" in s:
        raise ValueError(f"Protected split refused in MR-23 thermal pilot: split={split!r}")


def preprocess_info_for_size(
    source_width: int,
    source_height: int,
    resized_height: int,
    resized_width: int,
) -> PreprocessInfo:
    """Build exact PreprocessInfo mapping between source image and (H, W) resized tensor."""

    return PreprocessInfo(
        original_width=int(source_width),
        original_height=int(source_height),
        resized_width=int(resized_width),
        resized_height=int(resized_height),
        scale=float(resized_width) / float(source_width),
        grid_width=int(resized_width) // PATCH_SIZE,
        grid_height=int(resized_height) // PATCH_SIZE,
    )


def extract_frozen_dinov3_grids(
    backbone: nn.Module,
    inputs: torch.Tensor,
    *,
    image_mean: torch.Tensor,
    image_std: torch.Tensor,
    layer_indices: Sequence[int] = (3, 6, 9, 12),
    hidden_size: int = 384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract raw intermediate hidden-state grids ``[B, 4, C, Gh, Gw]`` and canonical L2-norm MVR grids.

    - ``raw_grids`` (`[B, 4, C, Gh, Gw]`): exact hidden states at `layer_indices` matching
      `DinoUNetInspired._semantic_features`.
    - ``mvr_norm_grids`` (`[B, 4, Gh, Gw, C]`): L2-normalized intermediate blocks `(3, 6, 9)`
      plus canonical L2-normalized `last_hidden_state` for block 12, matching
      `extract_mvr_and_final_patch_features`.
    """

    height, width = inputs.shape[-2:]
    if height % PATCH_SIZE or width % PATCH_SIZE:
        raise ValueError(f"Input spatial dims must be divisible by {PATCH_SIZE}, got {(height, width)}")
    grid_h, grid_w = height // PATCH_SIZE, width // PATCH_SIZE
    patch_count = grid_h * grid_w
    normalized = (inputs - image_mean.to(inputs.device)) / image_std.to(inputs.device)

    with torch.no_grad():
        outputs = backbone(pixel_values=normalized, output_hidden_states=True)
    hidden_states = outputs.hidden_states
    if hidden_states is None or max(layer_indices) >= len(hidden_states):
        raise ValueError("Backbone did not return requested intermediate hidden states")

    raw_list: list[torch.Tensor] = []
    mvr_list: list[torch.Tensor] = []
    bsz = inputs.shape[0]
    for idx_pos, layer_idx in enumerate(layer_indices):
        toks = hidden_states[layer_idx][:, -patch_count:, :].float()
        grid_chw = toks.transpose(1, 2).reshape(bsz, hidden_size, grid_h, grid_w).contiguous()
        raw_list.append(grid_chw)
        if idx_pos == len(layer_indices) - 1 and getattr(outputs, "last_hidden_state", None) is not None:
            final_toks = outputs.last_hidden_state[:, -patch_count:, :].float()
            grid_hwc = final_toks.reshape(bsz, grid_h, grid_w, hidden_size)
        else:
            grid_hwc = toks.reshape(bsz, grid_h, grid_w, hidden_size)
        mvr_list.append(F.normalize(grid_hwc, dim=-1))

    return torch.stack(raw_list, dim=1), torch.stack(mvr_list, dim=1)


def compute_fcos_detection_loss(
    class_logits: torch.Tensor,
    box_raw: torch.Tensor,
    center_logits: torch.Tensor,
    *,
    cls_targets: torch.Tensor,
    box_targets: torch.Tensor,
    center_targets: torch.Tensor,
    pos_mask: torch.Tensor,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
    box_loss_weight: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Established canonical FCOS loss (sigmoid focal + IoU box + centerness BCE).

    Accepts single-image `[H, W]` or batched `[B, H, W]` tensors.
    """

    bce = F.binary_cross_entropy_with_logits(class_logits, cls_targets, reduction="none")
    probs = torch.sigmoid(class_logits)
    p_t = probs * cls_targets + (1.0 - probs) * (1.0 - cls_targets)
    alpha_t = focal_alpha * cls_targets + (1.0 - focal_alpha) * (1.0 - cls_targets)
    cls_loss = (alpha_t * (1.0 - p_t).pow(focal_gamma) * bce).mean()

    if pos_mask.any():
        pred_dist = F.softplus(box_raw[pos_mask]).clamp(min=1e-4, max=128.0)
        tgt_dist = box_targets[pos_mask].clamp(min=1e-4)
        # Aligned IoU around shared cell center
        inter_w = torch.minimum(pred_dist[:, 0], tgt_dist[:, 0]) + torch.minimum(pred_dist[:, 2], tgt_dist[:, 2])
        inter_h = torch.minimum(pred_dist[:, 1], tgt_dist[:, 1]) + torch.minimum(pred_dist[:, 3], tgt_dist[:, 3])
        inter = inter_w.clamp(min=0.0) * inter_h.clamp(min=0.0)
        pred_area = (pred_dist[:, 0] + pred_dist[:, 2]) * (pred_dist[:, 1] + pred_dist[:, 3])
        tgt_area = (tgt_dist[:, 0] + tgt_dist[:, 2]) * (tgt_dist[:, 1] + tgt_dist[:, 3])
        union = (pred_area + tgt_area - inter).clamp(min=1e-7)
        iou = (inter / union).clamp(min=1e-6, max=1.0)
        box_loss = (-torch.log(iou)).mean()
        center_loss = F.binary_cross_entropy_with_logits(center_logits[pos_mask], center_targets[pos_mask])
    else:
        box_loss = box_raw.sum() * 0.0
        center_loss = center_logits.sum() * 0.0

    total = cls_loss + float(box_loss_weight) * box_loss + center_loss
    return {
        "loss": total,
        "cls_loss": cls_loss,
        "box_loss": box_loss,
        "center_loss": center_loss,
    }


class ArmAFullMVRFCOS(nn.Module):
    """Arm A: Frozen DINOv3 ViT-S/16 + canonical Full-MVR readout + canonical FCOS head (stride 16)."""

    fcos_stride: int = PATCH_SIZE

    def __init__(
        self,
        backbone: nn.Module | None,
        *,
        hidden_size: int = 384,
        layer_indices: Sequence[int] = (3, 6, 9, 12),
        branch_dim: int = 64,
        fcos_hidden_dim: int = 160,
        image_mean: Sequence[float] = (0.485, 0.456, 0.406),
        image_std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        self.backbone = backbone
        if self.backbone is not None:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        self.hidden_size = int(hidden_size)
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.readout = DINOv3MVRReadout(
            input_dim=self.hidden_size,
            layer_count=len(self.layer_indices),
            branch_dim=int(branch_dim),
        )
        self.fcos = DINOv3FCOSHead(
            input_dim=self.hidden_size,
            hidden_dim=int(fcos_hidden_dim),
            tower_mode="shared",
        )
        self.register_buffer("image_mean", torch.tensor(tuple(image_mean), dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(tuple(image_std), dtype=torch.float32).view(1, 3, 1, 1))

    def train(self, mode: bool = True) -> "ArmAFullMVRFCOS":
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        mvr_norm_grids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if mvr_norm_grids is None:
            if self.backbone is None:
                raise RuntimeError("Backbone is None and mvr_norm_grids was not provided")
            _, mvr_norm_grids = extract_frozen_dinov3_grids(
                self.backbone,
                inputs,
                image_mean=self.image_mean,
                image_std=self.image_std,
                layer_indices=self.layer_indices,
                hidden_size=self.hidden_size,
            )
        cls_list, box_list, ctr_list = [], [], []
        for b in range(mvr_norm_grids.shape[0]):
            fused = self.readout(mvr_norm_grids[b])
            c_l, b_r, ct_l = self.fcos(fused)
            cls_list.append(c_l)
            box_list.append(b_r)
            ctr_list.append(ct_l)
        return {
            "class_logits": torch.stack(cls_list, dim=0),
            "box_raw": torch.stack(box_list, dim=0),
            "centerness_logits": torch.stack(ctr_list, dim=0),
        }

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")}


class DinoUNetJointFCOS(nn.Module):
    """Shared Dino U-Net decoder supporting Arms B (FCOS-only), C (Seg-only), and D (Joint).

    Shared decoder architecture matches `DinoUNetInspired` verbatim:
    - `SpatialPriorPyramid` (strides 4, 8, 16, 32 -> 128 ch)
    - `semantic_projections` + `ConvolutionalAlignmentFusion` + `FAPM` -> `(32, 64, 128, 256)`
    - `decode16` (128 ch, stride 16) -> `decode8` (64 ch, stride 8) -> `decode4` (32 ch, stride 4)
    - **FCOS head tap (Arms B & D):** `concat(d8, avg_pool2d(d4, 2))` -> `96 ch` at `stride = 8`
      (`32x40` for `256x320` input), guaranteeing gradient flow from the FCOS head into ALL
      shared U-Net decoder blocks (`decode16`, `decode8`, and `decode4`)!
    - **Segmentation head tap (Arms C & D):** `F.interpolate(d4, size=(H, W))` ->
      `full_resolution` (`ConvNormAct(32, 32) + Conv2d(32, 1, 1)`) at `stride = 1`.
    """

    fcos_stride: int = 8

    def __init__(
        self,
        backbone: nn.Module | None,
        *,
        enable_fcos_head: bool = True,
        enable_seg_head: bool = True,
        hidden_size: int = 384,
        layer_indices: Sequence[int] = (3, 6, 9, 12),
        adapter_dim: int = 128,
        fapm_rank: int = 64,
        decoder_channels: Sequence[int] = (32, 64, 128, 256),
        fcos_hidden_dim: int = 160,
        image_mean: Sequence[float] = (0.485, 0.456, 0.406),
        image_std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        if not enable_fcos_head and not enable_seg_head:
            raise ValueError("At least one of enable_fcos_head or enable_seg_head must be True")
        self.backbone = backbone
        if self.backbone is not None:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

        self.enable_fcos_head = bool(enable_fcos_head)
        self.enable_seg_head = bool(enable_seg_head)
        self.hidden_size = int(hidden_size)
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.decoder_channels = tuple(int(c) for c in decoder_channels)

        # Shared encoder adapter & U-Net decoder (identical to DinoUNetInspired)
        self.spatial_prior = SpatialPriorPyramid(adapter_dim=adapter_dim)
        self.semantic_projections = nn.ModuleList(
            nn.Conv2d(self.hidden_size, adapter_dim, 1) for _ in self.layer_indices
        )
        self.fusions = nn.ModuleList(
            ConvolutionalAlignmentFusion(adapter_dim) for _ in self.layer_indices
        )
        self.fapm = FAPM(adapter_dim, fapm_rank, self.decoder_channels)
        self.decode16 = DecoderBlock(self.decoder_channels[3], self.decoder_channels[2], self.decoder_channels[2])
        self.decode8 = DecoderBlock(self.decoder_channels[2], self.decoder_channels[1], self.decoder_channels[1])
        self.decode4 = DecoderBlock(self.decoder_channels[1], self.decoder_channels[0], self.decoder_channels[0])

        # FCOS detection head on stride-8 fused decoder representation (d8 + pooled d4)
        self.fcos_in_channels = self.decoder_channels[1] + self.decoder_channels[0]  # 64 + 32 = 96
        if self.enable_fcos_head:
            self.fcos_head = DINOv3FCOSHead(
                input_dim=self.fcos_in_channels,
                hidden_dim=int(fcos_hidden_dim),
                tower_mode="shared",
            )
        else:
            self.fcos_head = None

        # Full-resolution segmentation head (identical to DinoUNetInspired.full_resolution)
        if self.enable_seg_head:
            self.full_resolution = nn.Sequential(
                ConvNormAct(self.decoder_channels[0], self.decoder_channels[0]),
                nn.Conv2d(self.decoder_channels[0], 1, 1),
            )
        else:
            self.full_resolution = None

        self.register_buffer("image_mean", torch.tensor(tuple(image_mean), dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(tuple(image_std), dtype=torch.float32).view(1, 3, 1, 1))

    def train(self, mode: bool = True) -> "DinoUNetJointFCOS":
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def decode_shared(
        self,
        inputs: torch.Tensor,
        *,
        raw_semantic_grids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run shared SpatialPrior + DINOv3 semantic alignment + FAPM + U-Net decoder.

        Returns ``(d8 [B, 64, H/8, W/8], d4 [B, 32, H/4, W/4])``.
        """

        if raw_semantic_grids is None:
            if self.backbone is None:
                raise RuntimeError("Backbone is None and raw_semantic_grids was not provided")
            raw_semantic_grids, _ = extract_frozen_dinov3_grids(
                self.backbone,
                inputs,
                image_mean=self.image_mean,
                image_std=self.image_std,
                layer_indices=self.layer_indices,
                hidden_size=self.hidden_size,
            )
        spatial = self.spatial_prior(inputs)
        semantic = [
            proj(raw_semantic_grids[:, idx])
            for idx, proj in enumerate(self.semantic_projections)
        ]
        fused = [
            fusion(sp, sem)
            for fusion, sp, sem in zip(self.fusions, spatial, semantic)
        ]
        f4, f8, f16, f32 = self.fapm(fused)
        d16 = self.decode16(f32, f16)
        d8 = self.decode8(d16, f8)
        d4 = self.decode4(d8, f4)
        return d8, d4

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        raw_semantic_grids: torch.Tensor | None = None,
        run_fcos: bool = True,
        run_seg: bool = True,
    ) -> dict[str, torch.Tensor]:
        d8, d4 = self.decode_shared(inputs, raw_semantic_grids=raw_semantic_grids)
        out: dict[str, torch.Tensor] = {}

        if self.fcos_head is not None and run_fcos:
            d4_s8 = F.avg_pool2d(d4, kernel_size=2, stride=2)
            if d4_s8.shape[-2:] != d8.shape[-2:]:
                d4_s8 = F.interpolate(d4_s8, size=d8.shape[-2:], mode="bilinear", align_corners=False)
            shared_s8 = torch.cat((d8, d4_s8), dim=1)  # [B, 96, H/8, W/8]
            cls_list, box_list, ctr_list = [], [], []
            for b in range(shared_s8.shape[0]):
                feat_hwc = shared_s8[b].permute(1, 2, 0).contiguous()
                c_l, b_r, ct_l = self.fcos_head(feat_hwc)
                cls_list.append(c_l)
                box_list.append(b_r)
                ctr_list.append(ct_l)
            out["class_logits"] = torch.stack(cls_list, dim=0)
            out["box_raw"] = torch.stack(box_list, dim=0)
            out["centerness_logits"] = torch.stack(ctr_list, dim=0)

        if self.full_resolution is not None and run_seg:
            up = F.interpolate(d4, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
            out["seg_logits"] = self.full_resolution(up)

        return out

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")}

    def load_shared_init_from(self, joint_state: dict[str, torch.Tensor]) -> None:
        """Load matching shared-decoder & active-head weights from a canonical Arm D init state."""

        own = self.state_dict()
        filtered = {k: v for k, v in joint_state.items() if k in own and not k.startswith("backbone.")}
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        bad_missing = [k for k in missing if not k.startswith("backbone.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Init mismatch: missing={bad_missing}, unexpected={unexpected}")


class JointDetectionSegmentationLoss(nn.Module):
    """Exact MR-23 joint loss: ``L_total = L_FCOS + lambda_seg * L_segmentation``."""

    def __init__(
        self,
        *,
        lambda_seg: float = 0.5,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        box_loss_weight: float = 2.0,
    ) -> None:
        super().__init__()
        if lambda_seg < 0.0:
            raise ValueError(f"lambda_seg must be >= 0, got {lambda_seg}")
        self.lambda_seg = float(lambda_seg)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.box_loss_weight = float(box_loss_weight)
        self.seg_criterion = BinarySegmentationLoss()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        *,
        cls_targets: torch.Tensor | None = None,
        box_targets: torch.Tensor | None = None,
        center_targets: torch.Tensor | None = None,
        pos_mask: torch.Tensor | None = None,
        seg_targets: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        has_fcos = "class_logits" in outputs and cls_targets is not None
        has_seg = "seg_logits" in outputs and seg_targets is not None
        if not has_fcos and not has_seg:
            raise ValueError("JointDetectionSegmentationLoss requires FCOS and/or segmentation outputs+targets")

        result: dict[str, torch.Tensor] = {}
        total: torch.Tensor | None = None

        if has_fcos:
            assert box_targets is not None and center_targets is not None and pos_mask is not None
            fcos_d = compute_fcos_detection_loss(
                outputs["class_logits"],
                outputs["box_raw"],
                outputs["centerness_logits"],
                cls_targets=cls_targets,
                box_targets=box_targets,
                center_targets=center_targets,
                pos_mask=pos_mask,
                focal_alpha=self.focal_alpha,
                focal_gamma=self.focal_gamma,
                box_loss_weight=self.box_loss_weight,
            )
            result["fcos_loss"] = fcos_d["loss"]
            result["fcos_cls_loss"] = fcos_d["cls_loss"]
            result["fcos_box_loss"] = fcos_d["box_loss"]
            result["fcos_center_loss"] = fcos_d["center_loss"]
            total = fcos_d["loss"]

        if has_seg:
            seg_d = self.seg_criterion(outputs["seg_logits"], seg_targets)
            result["seg_loss"] = seg_d["loss"]
            result["seg_bce_loss"] = seg_d["bce"]
            result["seg_dice_loss"] = seg_d["dice"]
            weighted_seg = self.lambda_seg * seg_d["loss"] if has_fcos else seg_d["loss"]
            result["weighted_seg_loss"] = weighted_seg
            total = weighted_seg if total is None else (total + weighted_seg)

        assert total is not None
        result["loss"] = total
        return result


# ---------------------------------------------------------------------------
# Joint Inference & Post-Processing Modes (Section 6)
# ---------------------------------------------------------------------------
def _seg_roi_score(
    prob_map: np.ndarray,
    box_src: list[float],
    source_size: tuple[int, int],
    *,
    agg: str = "p90",
) -> float:
    """Compute aggregated segmentation foreground probability inside a source-space box."""

    h, w = prob_map.shape
    sw, sh = source_size
    x1 = max(0, min(w - 1, int(np.floor(box_src[0] * w / sw))))
    y1 = max(0, min(h - 1, int(np.floor(box_src[1] * h / sh))))
    x2 = max(x1 + 1, min(w, int(np.ceil(box_src[2] * w / sw))))
    y2 = max(y1 + 1, min(h, int(np.ceil(box_src[3] * h / sh))))
    patch = prob_map[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0
    return aggregate_component_confidence(patch.reshape(-1), score_aggregation=agg)


def apply_seg_assisted_fcos_confidence(
    fcos_dets: list[dict[str, Any]],
    prob_map: np.ndarray,
    *,
    source_size: tuple[int, int],
    beta: float = 0.35,
    seg_agg: str = "p90",
) -> list[dict[str, Any]]:
    """Mode 3: Modulate FCOS detection confidence using segmentation probability inside each box."""

    out: list[dict[str, Any]] = []
    for d in fcos_dets:
        s_f = max(1e-6, min(1.0, float(d["confidence"])))
        s_m = max(1e-6, min(1.0, _seg_roi_score(prob_map, d["box"], source_size, agg=seg_agg)))
        fused_s = float((s_f ** (1.0 - beta)) * (s_m ** beta))
        out.append({"box": list(d["box"]), "confidence": fused_s, "seg_roi_score": s_m, "fcos_score": s_f})
    return sorted(out, key=lambda x: x["confidence"], reverse=True)


def apply_seg_assisted_box_refinement(
    fcos_dets: list[dict[str, Any]],
    prob_map: np.ndarray,
    *,
    source_size: tuple[int, int],
    mask_threshold: float = 0.35,
    blend_alpha: float = 0.50,
    min_fg_pixels: int = 8,
) -> list[dict[str, Any]]:
    """Mode 4: Refine FCOS box coordinates toward foreground segmentation mask extent inside/near box."""

    h, w = prob_map.shape
    sw, sh = source_size
    sx, sy = sw / float(w), sh / float(h)
    out: list[dict[str, Any]] = []
    for d in fcos_dets:
        bx1, by1, bx2, by2 = [float(v) for v in d["box"]]
        # Expand search ROI slightly (+15%) so slightly under-sized FCOS boxes can snap to full silhouette
        pad_x = 0.15 * (bx2 - bx1)
        pad_y = 0.15 * (by2 - by1)
        ix1 = max(0, min(w - 1, int(np.floor((bx1 - pad_x) / sx))))
        iy1 = max(0, min(h - 1, int(np.floor((by1 - pad_y) / sy))))
        ix2 = max(ix1 + 1, min(w, int(np.ceil((bx2 + pad_x) / sx))))
        iy2 = max(iy1 + 1, min(h, int(np.ceil((by2 + pad_y) / sy))))
        sub = prob_map[iy1:iy2, ix1:ix2] >= mask_threshold
        if int(sub.sum()) >= min_fg_pixels:
            ys, xs = np.where(sub)
            mx1 = max(0.0, (ix1 + int(xs.min())) * sx)
            my1 = max(0.0, (iy1 + int(ys.min())) * sy)
            mx2 = min(float(sw), (ix1 + int(xs.max()) + 1) * sx)
            my2 = min(float(sh), (iy1 + int(ys.max()) + 1) * sy)
            a = float(blend_alpha)
            new_box = [
                (1.0 - a) * bx1 + a * mx1,
                (1.0 - a) * by1 + a * my1,
                (1.0 - a) * bx2 + a * mx2,
                (1.0 - a) * by2 + a * my2,
            ]
        else:
            new_box = [bx1, by1, bx2, by2]
        out.append({"box": new_box, "confidence": float(d["confidence"])})
    return sorted(out, key=lambda x: x["confidence"], reverse=True)


def fuse_fcos_and_seg_detections(
    fcos_dets: list[dict[str, Any]],
    seg_dets: list[dict[str, Any]],
    *,
    fcos_weight: float = 0.50,
    seg_weight: float = 0.50,
    iou_match: float = 0.40,
    nms_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Mode 5: Detection-level WBF-style fusion of FCOS and segmentation-derived boxes.

    Matched FCOS+segmentation pairs combine confidence and weighted box coordinates;
    unmatched detections are scaled by their modality weight so single-head detections
    can still pass calibration-selected thresholds without inflating false positives.
    """

    w_sum = max(float(fcos_weight) + float(seg_weight), 1e-6)
    wf = float(fcos_weight) / w_sum
    ws = float(seg_weight) / w_sum
    used_seg: set[int] = set()
    fused: list[dict[str, Any]] = []

    for fd in sorted(fcos_dets, key=lambda x: float(x["confidence"]), reverse=True):
        best_iou, best_j = 0.0, -1
        for j, sd in enumerate(seg_dets):
            if j in used_seg:
                continue
            ov = box_iou(fd["box"], sd["box"])
            if ov > best_iou:
                best_iou, best_j = ov, j
        if best_j >= 0 and best_iou >= iou_match:
            used_seg.add(best_j)
            sd = seg_dets[best_j]
            sf = float(fd["confidence"])
            ss = float(sd["confidence"])
            wt_f = wf * sf
            wt_s = ws * ss
            wt_tot = max(wt_f + wt_s, 1e-6)
            box = [
                (wt_f * float(fd["box"][k]) + wt_s * float(sd["box"][k])) / wt_tot
                for k in range(4)
            ]
            fused.append({"box": box, "confidence": float(wf * sf + ws * ss), "source": "fused"})
        else:
            fused.append({"box": list(fd["box"]), "confidence": float(wf * float(fd["confidence"])), "source": "fcos_only"})

    for j, sd in enumerate(seg_dets):
        if j not in used_seg:
            fused.append({"box": list(sd["box"]), "confidence": float(ws * float(sd["confidence"])), "source": "seg_only"})

    if not fused:
        return []
    boxes_t = torch.tensor([d["box"] for d in fused], dtype=torch.float32)
    scores_t = torch.tensor([d["confidence"] for d in fused], dtype=torch.float32)
    keep = nms(boxes_t, scores_t, nms_threshold).tolist()
    return sorted([fused[i] for i in keep], key=lambda x: x["confidence"], reverse=True)
