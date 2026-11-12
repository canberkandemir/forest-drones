"""Visibility-conditioned patch-contrastive supervision for ForestPersons.

This module is training-only.  It does not alter DINOv3, MVR, FCOS, decoding,
or inference.  Patch membership is defined by token-centre geometry in the
resized image coordinate frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from forestpersons.dinov3_detector import PATCH_SIZE, PreprocessInfo


VALID_POSES = ("lying", "sitting", "standing")
LOW_VISIBILITIES = (20, 40)


def normalize_pose(value: Any) -> str | None:
    pose = str(value).strip().lower()
    return pose if pose in VALID_POSES else None


def patch_centres(info: PreprocessInfo, *, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    xs = (torch.arange(info.grid_width, device=device, dtype=torch.float32) + 0.5) * PATCH_SIZE
    ys = (torch.arange(info.grid_height, device=device, dtype=torch.float32) + 0.5) * PATCH_SIZE
    return torch.meshgrid(ys, xs, indexing="ij")


def scaled_box(box: list[float] | tuple[float, ...], info: PreprocessInfo) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(value) for value in box]
    return (
        max(0.0, min(x1 * info.scale_x, float(info.resized_width))),
        max(0.0, min(y1 * info.scale_y, float(info.resized_height))),
        max(0.0, min(x2 * info.scale_x, float(info.resized_width))),
        max(0.0, min(y2 * info.scale_y, float(info.resized_height))),
    )


def box_patch_mask(
    box: list[float] | tuple[float, ...],
    info: PreprocessInfo,
    *,
    device: torch.device | None = None,
    fallback_to_nearest: bool = True,
) -> torch.Tensor:
    """Select tokens whose centres lie inside a box, with a tiny-box fallback."""

    yy, xx = patch_centres(info, device=device)
    x1, y1, x2, y2 = scaled_box(box, info)
    mask = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
    if fallback_to_nearest and x2 > x1 and y2 > y1 and not bool(mask.any()):
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        gy = min(info.grid_height - 1, max(0, int(cy // PATCH_SIZE)))
        gx = min(info.grid_width - 1, max(0, int(cx // PATCH_SIZE)))
        mask[gy, gx] = True
    return mask


def safe_background_mask(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    *,
    safety_margin_resized_px: float = 32.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return patch centres outside every conservatively expanded person box."""

    yy, xx = patch_centres(info, device=device)
    safe = torch.ones((info.grid_height, info.grid_width), dtype=torch.bool, device=device)
    for gt in ground_truth:
        x1, y1, x2, y2 = scaled_box(gt["box"], info)
        x1 -= safety_margin_resized_px
        y1 -= safety_margin_resized_px
        x2 += safety_margin_resized_px
        y2 += safety_margin_resized_px
        safe &= ~((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2))
    return safe


def low_visibility_bags(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    *,
    device: torch.device | None = None,
) -> list[tuple[str, torch.Tensor, int | str | None]]:
    bags: list[tuple[str, torch.Tensor, int | str | None]] = []
    for gt in ground_truth:
        pose = normalize_pose(gt.get("pose"))
        if pose is None or int(gt.get("visibility_level", -1)) not in LOW_VISIBILITIES:
            continue
        mask = box_patch_mask(gt["box"], info, device=device)
        if bool(mask.any()):
            bags.append((pose, mask, gt.get("annotation_id")))
    return bags


@dataclass(frozen=True)
class VCPCLossConfig:
    temperature: float = 0.10
    margin: float = 0.10
    max_background_patches: int = 64
    safety_margin_resized_px: float = 32.0


def vcpc_loss(
    final_patch_features: torch.Tensor,
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    prototypes: dict[str, torch.Tensor],
    config: VCPCLossConfig = VCPCLossConfig(),
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """MIL ranking loss between low-visibility bags and same-pose prototypes.

    The smooth bag score does not assert that every token inside a person box is
    foreground.  Conservative outside-box tokens are used as negatives.  The
    hardest available negatives are selected deterministically by similarity.
    """

    if final_patch_features.ndim != 3:
        raise ValueError("Expected final patch features with shape [H,W,D]")
    if tuple(final_patch_features.shape[:2]) != (info.grid_height, info.grid_width):
        raise ValueError("Patch feature grid and preprocessing geometry differ")
    if config.temperature <= 0 or config.max_background_patches <= 0:
        raise ValueError("temperature and max_background_patches must be positive")

    features = F.normalize(final_patch_features.float(), dim=-1)
    bags = low_visibility_bags(ground_truth, info, device=features.device)
    background = safe_background_mask(
        ground_truth,
        info,
        safety_margin_resized_px=config.safety_margin_resized_px,
        device=features.device,
    )
    losses: list[torch.Tensor] = []
    positive_patches = 0
    negative_patches = 0
    positive_scores: list[torch.Tensor] = []
    negative_scores: list[torch.Tensor] = []
    for pose, mask, _ in bags:
        if pose not in prototypes:
            continue
        prototype = F.normalize(prototypes[pose].detach().to(features), dim=0)
        positive_similarity = features[mask] @ prototype
        negative_similarity = features[background] @ prototype
        if positive_similarity.numel() == 0 or negative_similarity.numel() == 0:
            continue
        count = min(config.max_background_patches, int(negative_similarity.numel()))
        hard_negative = torch.topk(negative_similarity, k=count, sorted=False).values
        temperature = config.temperature
        positive_bag_score = temperature * (
            torch.logsumexp(positive_similarity / temperature, dim=0)
            - torch.log(torch.tensor(float(positive_similarity.numel()), device=features.device))
        )
        negative_bag_score = temperature * (
            torch.logsumexp(hard_negative / temperature, dim=0)
            - torch.log(torch.tensor(float(count), device=features.device))
        )
        losses.append(F.softplus((config.margin + negative_bag_score - positive_bag_score) / temperature) * temperature)
        positive_scores.append(positive_bag_score.detach())
        negative_scores.append(negative_bag_score.detach())
        positive_patches += int(positive_similarity.numel())
        negative_patches += count

    loss = torch.stack(losses).mean() if losses else features.sum() * 0.0
    diagnostics: dict[str, float | int] = {
        "eligible_bags": len(bags),
        "usable_bags": len(losses),
        "positive_patches": positive_patches,
        "negative_patches": negative_patches,
        "safe_background_patches": int(background.sum().item()),
        "mean_positive_bag_similarity": float(torch.stack(positive_scores).mean().cpu()) if positive_scores else 0.0,
        "mean_hard_negative_similarity": float(torch.stack(negative_scores).mean().cpu()) if negative_scores else 0.0,
    }
    return loss, diagnostics


def prototype_embedding(
    final_patch_features: torch.Tensor,
    box: list[float] | tuple[float, ...],
    info: PreprocessInfo,
) -> torch.Tensor | None:
    """Create a fixed reference embedding from a full-visibility person box.

    Central Gaussian weighting reduces, but cannot eliminate, background inside
    rectangular boxes.  This limitation is recorded in experiment metadata.
    """

    mask = box_patch_mask(box, info, device=final_patch_features.device)
    if not bool(mask.any()):
        return None
    yy, xx = patch_centres(info, device=final_patch_features.device)
    x1, y1, x2, y2 = scaled_box(box, info)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    sx, sy = max((x2 - x1) * 0.35, 8.0), max((y2 - y1) * 0.35, 8.0)
    weights = torch.exp(-0.5 * (((xx - cx) / sx).square() + ((yy - cy) / sy).square()))[mask]
    tokens = F.normalize(final_patch_features.float(), dim=-1)[mask]
    embedding = (tokens * weights[:, None]).sum(dim=0) / weights.sum().clamp(min=1e-8)
    return F.normalize(embedding, dim=0)
