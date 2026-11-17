"""Raw FCOS candidate decoding and lightweight post-processing experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms

from .dinov3_detector import PATCH_SIZE, PreprocessInfo


@dataclass(frozen=True)
class PostprocessConfig:
    name: str
    score_formula: str = "sqrt_cls_center"
    topk: int = 300
    nms_kind: str = "hard"
    nms_iou: float = 0.50
    max_detections: int = 300
    candidate_floor: float = 0.001
    soft_sigma: float = 0.50


PREDECLARED_CONFIGS = (
    PostprocessConfig("baseline"),
    PostprocessConfig("class_only", score_formula="class_only"),
    PostprocessConfig("weak_centerness", score_formula="weak_centerness"),
    PostprocessConfig("topk600", topk=600),
    PostprocessConfig("post_nms100", max_detections=100),
    PostprocessConfig("nms060", nms_iou=0.60),
    PostprocessConfig("linear_soft_nms", nms_kind="linear_soft"),
    PostprocessConfig("local_consensus", score_formula="local_consensus"),
)


def decode_raw_candidate_arrays(
    class_logits: torch.Tensor,
    box_raw: torch.Tensor,
    centerness_logits: torch.Tensor,
    info: PreprocessInfo,
    stride: int = PATCH_SIZE,
    include_invalid: bool = False,
) -> dict[str, np.ndarray]:
    """Decode grid cells; optionally preserve invalid boxes for exact top-k replay."""

    class_scores = class_logits.detach().float().sigmoid().reshape(-1).cpu()
    center_scores = centerness_logits.detach().float().sigmoid().reshape(-1).cpu()
    boxes_raw = box_raw.detach().float().reshape(-1, 4).cpu()
    grid_height, grid_width = class_logits.shape
    if grid_height * grid_width != boxes_raw.shape[0]:
        raise ValueError("FCOS logits and box grid shapes do not match")
    indices = torch.arange(class_scores.numel())
    grid_y = torch.div(indices, grid_width, rounding_mode="floor").float()
    grid_x = (indices % grid_width).float()
    centers_x = (grid_x + 0.5) * stride
    centers_y = (grid_y + 0.5) * stride
    distances = F.softplus(boxes_raw).clamp(max=128.0) * stride
    left, top, right, bottom = distances.unbind(dim=1)
    nms_boxes = torch.stack(
        (
            (centers_x - left).clamp(0, info.resized_width - 1),
            (centers_y - top).clamp(0, info.resized_height - 1),
            (centers_x + right).clamp(0, info.resized_width - 1),
            (centers_y + bottom).clamp(0, info.resized_height - 1),
        ),
        dim=1,
    )
    valid = (nms_boxes[:, 2] > nms_boxes[:, 0]) & (nms_boxes[:, 3] > nms_boxes[:, 1])
    scale = torch.tensor([info.scale_x, info.scale_y, info.scale_x, info.scale_y])
    boxes = nms_boxes / scale
    boxes[:, 0::2].clamp_(0, info.original_width - 1.0)
    boxes[:, 1::2].clamp_(0, info.original_height - 1.0)
    if include_invalid:
        return {
            "boxes": boxes.numpy().astype(np.float32, copy=False),
            "nms_boxes": nms_boxes.numpy().astype(np.float32, copy=False),
            "class_scores": class_scores.numpy().astype(np.float32, copy=False),
            "centerness_scores": center_scores.numpy().astype(np.float32, copy=False),
            "flat_indices": indices.numpy().astype(np.int32, copy=False),
            "valid_mask": valid.numpy().astype(np.bool_, copy=False),
        }
    return {
        "boxes": boxes[valid].numpy().astype(np.float32, copy=False),
        "class_scores": class_scores[valid].numpy().astype(np.float32, copy=False),
        "centerness_scores": center_scores[valid].numpy().astype(np.float32, copy=False),
        "flat_indices": indices[valid].numpy().astype(np.int32, copy=False),
    }


def pairwise_iou(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    inter_x1 = torch.maximum(box[0], boxes[:, 0])
    inter_y1 = torch.maximum(box[1], boxes[:, 1])
    inter_x2 = torch.minimum(box[2], boxes[:, 2])
    inter_y2 = torch.minimum(box[3], boxes[:, 3])
    intersection = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    area_box = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    area_boxes = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    return intersection / (area_box + area_boxes - intersection).clamp(min=1e-12)


def candidate_scores(
    boxes: torch.Tensor,
    class_scores: torch.Tensor,
    centerness_scores: torch.Tensor,
    formula: str,
) -> torch.Tensor:
    cls = class_scores.clamp(min=1e-12, max=1.0)
    center = centerness_scores.clamp(min=1e-12, max=1.0)
    if formula == "sqrt_cls_center":
        return torch.sqrt((cls * center).clamp(max=1.0))
    if formula == "class_only":
        return cls
    if formula == "weak_centerness":
        return cls.sqrt() * center.pow(0.25)
    if formula == "local_consensus":
        base = torch.sqrt((cls * center).clamp(max=1.0))
        preliminary_count = min(600, base.numel())
        preliminary = torch.topk(base, k=preliminary_count).indices
        support = torch.zeros_like(base)
        candidate_boxes = boxes[preliminary]
        if preliminary_count > 1:
            left_top = torch.maximum(candidate_boxes[:, None, :2], candidate_boxes[None, :, :2])
            right_bottom = torch.minimum(candidate_boxes[:, None, 2:], candidate_boxes[None, :, 2:])
            intersection_wh = (right_bottom - left_top).clamp(min=0)
            intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
            area = (
                (candidate_boxes[:, 2] - candidate_boxes[:, 0]).clamp(min=0)
                * (candidate_boxes[:, 3] - candidate_boxes[:, 1]).clamp(min=0)
            )
            overlaps = intersection / (area[:, None] + area[None, :] - intersection).clamp(min=1e-12)
            overlaps.fill_diagonal_(0.0)
            support[preliminary] = overlaps.max(dim=1).values
        return base * (0.75 + 0.25 * support)
    raise ValueError(f"Unknown score formula: {formula}")


def linear_soft_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float,
    minimum_score: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic class-agnostic linear Soft-NMS on an already bounded pool."""

    remaining = torch.arange(scores.numel())
    working_scores = scores.clone()
    selected: list[int] = []
    selected_scores: list[float] = []
    while remaining.numel() > 0:
        local = int(torch.argmax(working_scores[remaining]).item())
        index = int(remaining[local].item())
        score = float(working_scores[index].item())
        if score < minimum_score:
            break
        selected.append(index)
        selected_scores.append(score)
        remaining = torch.cat((remaining[:local], remaining[local + 1 :]))
        if remaining.numel() == 0:
            break
        overlaps = pairwise_iou(boxes[index], boxes[remaining])
        decay = torch.where(overlaps > iou_threshold, 1.0 - overlaps, torch.ones_like(overlaps))
        working_scores[remaining] *= decay
    return torch.tensor(selected, dtype=torch.long), torch.tensor(selected_scores, dtype=torch.float32)


def gaussian_soft_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    sigma: float,
    minimum_score: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Gaussian Soft-NMS on an already bounded candidate pool."""

    if sigma <= 0.0:
        raise ValueError("Gaussian Soft-NMS sigma must be positive")
    remaining = torch.arange(scores.numel())
    working_scores = scores.clone()
    selected: list[int] = []
    selected_scores: list[float] = []
    while remaining.numel() > 0:
        local = int(torch.argmax(working_scores[remaining]).item())
        index = int(remaining[local].item())
        score = float(working_scores[index].item())
        if score < minimum_score:
            break
        selected.append(index)
        selected_scores.append(score)
        remaining = torch.cat((remaining[:local], remaining[local + 1 :]))
        if remaining.numel() == 0:
            break
        overlaps = pairwise_iou(boxes[index], boxes[remaining])
        working_scores[remaining] *= torch.exp(-(overlaps * overlaps) / sigma)
    return torch.tensor(selected, dtype=torch.long), torch.tensor(selected_scores, dtype=torch.float32)


def postprocess_candidates(
    boxes_array: np.ndarray,
    class_array: np.ndarray,
    centerness_array: np.ndarray,
    config: PostprocessConfig,
) -> dict[str, np.ndarray | float | int]:
    boxes = torch.from_numpy(np.asarray(boxes_array, dtype=np.float32))
    cls = torch.from_numpy(np.asarray(class_array, dtype=np.float32))
    center = torch.from_numpy(np.asarray(centerness_array, dtype=np.float32))
    scores = candidate_scores(boxes, cls, center, config.score_formula)
    return postprocess_candidate_scores(boxes_array, scores.numpy(), config)


def postprocess_candidate_scores(
    boxes_array: np.ndarray,
    scores_array: np.ndarray,
    config: PostprocessConfig,
) -> dict[str, np.ndarray | float | int]:
    """Apply the canonical floor/top-k/NMS path to externally computed scores."""

    boxes = torch.from_numpy(np.asarray(boxes_array, dtype=np.float32))
    scores = torch.from_numpy(np.asarray(scores_array, dtype=np.float32))
    if boxes.ndim != 2 or boxes.shape[1:] != (4,):
        raise ValueError("boxes_array must have shape [N, 4]")
    if scores.ndim != 1 or scores.shape[0] != boxes.shape[0]:
        raise ValueError("scores_array must have shape [N]")
    if not torch.isfinite(scores).all():
        raise ValueError("scores_array contains non-finite values")
    floor_indices = torch.nonzero(scores >= config.candidate_floor, as_tuple=False).flatten()
    floor_count = int(floor_indices.numel())
    if floor_count == 0:
        empty = np.empty((0,), dtype=np.float32)
        return {
            "boxes": np.empty((0, 4), dtype=np.float32), "scores": empty,
            "indices": np.empty((0,), dtype=np.int64), "floor_count": 0,
            "topk_indices": np.empty((0,), dtype=np.int64),
            "topk_count": 0, "nms_count": 0,
        }
    floor_scores = scores[floor_indices]
    if floor_count > config.topk:
        top_scores, order = torch.topk(floor_scores, k=config.topk)
        top_indices = floor_indices[order]
    else:
        top_scores, order = torch.sort(floor_scores, descending=True)
        top_indices = floor_indices[order]
    top_boxes = boxes[top_indices]
    if config.nms_kind == "hard":
        retained_local = nms(top_boxes, top_scores, config.nms_iou)
        retained_scores = top_scores[retained_local]
    elif config.nms_kind == "linear_soft":
        retained_local, retained_scores = linear_soft_nms(
            top_boxes, top_scores, config.nms_iou, config.candidate_floor
        )
    elif config.nms_kind == "gaussian_soft":
        retained_local, retained_scores = gaussian_soft_nms(
            top_boxes, top_scores, config.soft_sigma, config.candidate_floor
        )
    else:
        raise ValueError(f"Unsupported NMS kind: {config.nms_kind}")
    retained_local = retained_local[: config.max_detections]
    retained_scores = retained_scores[: config.max_detections]
    retained_indices = top_indices[retained_local]
    return {
        "boxes": boxes[retained_indices].numpy(),
        "scores": retained_scores.numpy(),
        "indices": retained_indices.numpy().astype(np.int64, copy=False),
        "topk_indices": top_indices.numpy().astype(np.int64, copy=False),
        "floor_count": floor_count,
        "topk_count": int(top_indices.numel()),
        "nms_count": int(retained_indices.numel()),
    }


def postprocess_all_grid_candidate_scores(
    boxes_array: np.ndarray,
    scores_array: np.ndarray,
    valid_mask_array: np.ndarray,
    config: PostprocessConfig,
    selection_boxes_array: np.ndarray | None = None,
) -> dict[str, np.ndarray | float | int]:
    """Replay canonical floor/top-k-before-validity behavior from an all-grid dump."""

    boxes = torch.from_numpy(np.asarray(boxes_array, dtype=np.float32))
    selection_boxes = torch.from_numpy(np.asarray(
        boxes_array if selection_boxes_array is None else selection_boxes_array,
        dtype=np.float32,
    ))
    scores = torch.from_numpy(np.asarray(scores_array, dtype=np.float32))
    valid = torch.from_numpy(np.asarray(valid_mask_array, dtype=np.bool_))
    if boxes.ndim != 2 or boxes.shape[1:] != (4,):
        raise ValueError("boxes_array must have shape [N, 4]")
    if selection_boxes.shape != boxes.shape:
        raise ValueError("selection_boxes_array must match boxes_array")
    if scores.ndim != 1 or scores.shape[0] != boxes.shape[0]:
        raise ValueError("scores_array must have shape [N]")
    if valid.ndim != 1 or valid.shape[0] != boxes.shape[0]:
        raise ValueError("valid_mask_array must have shape [N]")
    if not torch.isfinite(scores).all():
        raise ValueError("scores_array contains non-finite values")
    floor_indices = torch.nonzero(scores >= config.candidate_floor, as_tuple=False).flatten()
    floor_count = int(floor_indices.numel())
    if floor_count == 0:
        empty = np.empty((0,), dtype=np.float32)
        return {
            "boxes": np.empty((0, 4), dtype=np.float32), "scores": empty,
            "indices": np.empty((0,), dtype=np.int64), "floor_count": 0,
            "topk_pre_valid_count": 0, "topk_indices": np.empty((0,), dtype=np.int64),
            "topk_count": 0, "nms_count": 0,
        }
    floor_scores = scores[floor_indices]
    if floor_count > config.topk:
        top_scores, order = torch.topk(floor_scores, k=config.topk)
        top_indices = floor_indices[order]
    else:
        top_scores, order = torch.sort(floor_scores, descending=True)
        top_indices = floor_indices[order]
    topk_pre_valid_count = int(top_indices.numel())
    top_valid = valid[top_indices]
    top_indices = top_indices[top_valid]
    top_scores = top_scores[top_valid]
    if top_indices.numel() == 0:
        empty = np.empty((0,), dtype=np.float32)
        return {
            "boxes": np.empty((0, 4), dtype=np.float32), "scores": empty,
            "indices": np.empty((0,), dtype=np.int64), "floor_count": floor_count,
            "topk_pre_valid_count": topk_pre_valid_count,
            "topk_indices": np.empty((0,), dtype=np.int64), "topk_count": 0,
            "nms_count": 0,
        }
    top_boxes = selection_boxes[top_indices]
    if config.nms_kind == "hard":
        retained_local = nms(top_boxes, top_scores, config.nms_iou)
        retained_scores = top_scores[retained_local]
    elif config.nms_kind == "linear_soft":
        retained_local, retained_scores = linear_soft_nms(
            top_boxes, top_scores, config.nms_iou, config.candidate_floor
        )
    elif config.nms_kind == "gaussian_soft":
        retained_local, retained_scores = gaussian_soft_nms(
            top_boxes, top_scores, config.soft_sigma, config.candidate_floor
        )
    else:
        raise ValueError(f"Unsupported NMS kind: {config.nms_kind}")
    retained_local = retained_local[: config.max_detections]
    retained_scores = retained_scores[: config.max_detections]
    retained_indices = top_indices[retained_local]
    return {
        "boxes": boxes[retained_indices].numpy(),
        "scores": retained_scores.numpy(),
        "indices": retained_indices.numpy().astype(np.int64, copy=False),
        "topk_indices": top_indices.numpy().astype(np.int64, copy=False),
        "floor_count": floor_count,
        "topk_pre_valid_count": topk_pre_valid_count,
        "topk_count": int(top_indices.numel()),
        "nms_count": int(retained_indices.numel()),
    }


def candidate_stage(
    candidate_index: int,
    candidate_iou: float,
    postprocessed: dict[str, np.ndarray | float | int],
    score: float,
    operating_threshold: float,
) -> str:
    if candidate_iou < 0.10:
        return "no_meaningful_raw_overlap"
    if candidate_iou < 0.50:
        return "localization_below_iou50"
    retained = set(np.asarray(postprocessed["indices"], dtype=np.int64).tolist())
    if candidate_index not in retained:
        return "removed_by_topk_or_nms"
    if score < operating_threshold:
        return "retained_below_final_threshold"
    return "retained_above_threshold_or_matching_competition"
