"""Deterministic prediction-space utilities for single-image TTA experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from torchvision.ops import nms


@dataclass(frozen=True)
class TTAPrediction:
    box: tuple[float, float, float, float]
    score: float
    source: int = 0


def patch_grid_short_side(base_short_side: int, scale: float, patch_size: int = 16) -> int:
    """Return the nearest positive patch-compatible target short side."""

    if base_short_side <= 0 or scale <= 0 or patch_size <= 0:
        raise ValueError("base short side, scale and patch size must be positive")
    return max(patch_size, int(round(base_short_side * scale / patch_size)) * patch_size)


def clip_box(
    box: Sequence[float], width: int | float, height: int | float
) -> tuple[float, float, float, float] | None:
    if len(box) != 4 or width <= 0 or height <= 0:
        raise ValueError("box must have four coordinates and dimensions must be positive")
    x1, y1, x2, y2 = (float(value) for value in box)
    clipped = (
        min(max(x1, 0.0), float(width) - 1.0),
        min(max(y1, 0.0), float(height) - 1.0),
        min(max(x2, 0.0), float(width) - 1.0),
        min(max(y2, 0.0), float(height) - 1.0),
    )
    return clipped if clipped[2] > clipped[0] and clipped[3] > clipped[1] else None


def invert_horizontal_box(
    box: Sequence[float], width: int | float
) -> tuple[float, float, float, float]:
    """Map an ``xyxy`` box from a flipped image back to original coordinates."""

    if len(box) != 4 or width <= 0:
        raise ValueError("box must have four coordinates and width must be positive")
    x1, y1, x2, y2 = (float(value) for value in box)
    return (float(width) - 1.0 - x2, y1, float(width) - 1.0 - x1, y2)


def invert_scale_box(
    box: Sequence[float], scale_x: float, scale_y: float
) -> tuple[float, float, float, float]:
    """Map an ``xyxy`` box from resized coordinates to original coordinates."""

    if len(box) != 4 or scale_x <= 0 or scale_y <= 0:
        raise ValueError("box must have four coordinates and scales must be positive")
    x1, y1, x2, y2 = (float(value) for value in box)
    return (x1 / scale_x, y1 / scale_y, x2 / scale_x, y2 / scale_y)


def validate_split_isolation(
    calibration_keys: Sequence[str], evaluation_keys: Sequence[str]
) -> None:
    if len(calibration_keys) != len(set(calibration_keys)):
        raise ValueError("Calibration split contains duplicates")
    if len(evaluation_keys) != len(set(evaluation_keys)):
        raise ValueError("Evaluation split contains duplicates")
    overlap = set(calibration_keys) & set(evaluation_keys)
    if overlap:
        raise ValueError(f"Calibration and evaluation splits overlap ({len(overlap)} keys)")


def box_iou_array(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if boxes.size == 0:
        return np.empty((0,), dtype=np.float32)
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.maximum(0.0, bottom_right - top_left), axis=1)
    area = np.prod(np.maximum(0.0, box[2:] - box[:2]))
    areas = np.prod(np.maximum(0.0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    return intersection / np.maximum(area + areas - intersection, 1e-12)


def _linear_soft_nms(
    boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float, minimum_score: float
) -> tuple[torch.Tensor, torch.Tensor]:
    remaining = torch.arange(scores.numel())
    working = scores.clone()
    selected: list[int] = []
    selected_scores: list[float] = []
    while remaining.numel() > 0:
        local = int(torch.argmax(working[remaining]).item())
        index = int(remaining[local].item())
        score = float(working[index].item())
        if score < minimum_score:
            break
        selected.append(index)
        selected_scores.append(score)
        remaining = torch.cat((remaining[:local], remaining[local + 1 :]))
        if remaining.numel() == 0:
            break
        box = boxes[index]
        candidates = boxes[remaining]
        top_left = torch.maximum(box[:2], candidates[:, :2])
        bottom_right = torch.minimum(box[2:], candidates[:, 2:])
        intersection = (bottom_right - top_left).clamp(min=0).prod(dim=1)
        area = (box[2:] - box[:2]).clamp(min=0).prod()
        areas = (candidates[:, 2:] - candidates[:, :2]).clamp(min=0).prod(dim=1)
        overlaps = intersection / (area + areas - intersection).clamp(min=1e-12)
        working[remaining] *= torch.where(
            overlaps > iou_threshold, 1.0 - overlaps, torch.ones_like(overlaps)
        )
    return torch.tensor(selected, dtype=torch.long), torch.tensor(selected_scores)


def _arrays(predictions: Iterable[TTAPrediction]) -> tuple[np.ndarray, np.ndarray]:
    rows = list(predictions)
    if not rows:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
    boxes = np.asarray([row.box for row in rows], dtype=np.float32)
    scores = np.asarray([row.score for row in rows], dtype=np.float32)
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("TTA predictions contain non-finite values")
    return boxes, scores


def hard_nms_fusion(
    predictions: Iterable[TTAPrediction], iou_threshold: float = 0.5, max_detections: int = 300
) -> list[TTAPrediction]:
    boxes, scores = _arrays(predictions)
    if len(scores) == 0:
        return []
    selected = nms(torch.from_numpy(boxes), torch.from_numpy(scores), iou_threshold)
    selected = selected[:max_detections].tolist()
    return [TTAPrediction(tuple(map(float, boxes[i])), float(scores[i])) for i in selected]


def soft_nms_fusion(
    predictions: Iterable[TTAPrediction], iou_threshold: float = 0.5,
    minimum_score: float = 0.001, max_detections: int = 300,
) -> list[TTAPrediction]:
    boxes, scores = _arrays(predictions)
    if len(scores) == 0:
        return []
    selected, decayed = _linear_soft_nms(
        torch.from_numpy(boxes), torch.from_numpy(scores), iou_threshold, minimum_score
    )
    result = []
    for index, score in zip(selected[:max_detections].tolist(), decayed[:max_detections].tolist()):
        result.append(TTAPrediction(tuple(map(float, boxes[index])), float(score)))
    return result


def weighted_box_fusion(
    predictions: Iterable[TTAPrediction], iou_threshold: float = 0.55,
    max_detections: int = 300,
) -> list[TTAPrediction]:
    """Greedy one-class WBF with mean confidence and score-weighted coordinates.

    Scores are averaged rather than summed, so repeated augmentations are not
    interpreted as independent probabilistic evidence.
    """

    rows = sorted(list(predictions), key=lambda row: row.score, reverse=True)
    clusters: list[list[TTAPrediction]] = []
    representatives: list[np.ndarray] = []
    for row in rows:
        box = np.asarray(row.box, dtype=np.float32)
        if not np.isfinite(box).all() or not np.isfinite(row.score):
            raise ValueError("TTA predictions contain non-finite values")
        if representatives:
            overlaps = box_iou_array(box, np.stack(representatives))
            best = int(np.argmax(overlaps))
        else:
            overlaps = np.empty((0,), dtype=np.float32)
            best = -1
        # Per-source de-duplication prevents one augmentation from dominating a cluster.
        sources = {item.source for item in clusters[best]} if best >= 0 else set()
        if best >= 0 and float(overlaps[best]) >= iou_threshold and row.source not in sources:
            clusters[best].append(row)
            member_boxes = np.asarray([item.box for item in clusters[best]], dtype=np.float32)
            weights = np.asarray([max(item.score, 1e-12) for item in clusters[best]], dtype=np.float32)
            representatives[best] = np.average(member_boxes, axis=0, weights=weights)
        else:
            clusters.append([row])
            representatives.append(box)
    fused = [
        TTAPrediction(
            tuple(map(float, representative)),
            float(np.mean([item.score for item in cluster])),
        )
        for cluster, representative in zip(clusters, representatives)
    ]
    return sorted(fused, key=lambda row: row.score, reverse=True)[:max_detections]


def fuse_predictions(
    predictions_by_source: Sequence[Sequence[TTAPrediction]], method: str,
    iou_threshold: float, max_detections: int = 300,
) -> list[TTAPrediction]:
    combined = [
        TTAPrediction(row.box, row.score, source_index)
        for source_index, rows in enumerate(predictions_by_source)
        for row in rows
    ]
    if method == "hard_nms":
        return hard_nms_fusion(combined, iou_threshold, max_detections)
    if method == "soft_nms":
        return soft_nms_fusion(combined, iou_threshold, max_detections=max_detections)
    if method == "wbf":
        return weighted_box_fusion(combined, iou_threshold, max_detections)
    raise ValueError(f"Unsupported TTA fusion method: {method}")
