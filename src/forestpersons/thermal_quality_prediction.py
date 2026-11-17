"""Candidate-only localization-quality prediction for fixed thermal FCOS boxes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .thermal_confidence import pairwise_iou_numpy


FEATURE_NAMES = (
    "class_logit", "centerness_logit", "canonical_score",
    "normalized_center_x", "normalized_center_y", "normalized_width",
    "normalized_height", "log_normalized_area", "log_aspect_ratio",
    "maximum_neighbor_iou", "neighbor_count_iou50", "maximum_neighbor_score",
    "score_margin_to_best_neighbor",
)


class LinearQualityPredictor(nn.Module):
    def __init__(self, input_dim: int = len(FEATURE_NAMES)) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("quality features must have shape [N,D]")
        return self.linear(features).squeeze(-1)


class MLPQualityPredictor(nn.Module):
    def __init__(self, input_dim: int = len(FEATURE_NAMES), hidden_dim: int = 32) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("quality features must have shape [N,D]")
        return self.network(features).squeeze(-1)


@dataclass(frozen=True)
class FeatureStandardizer:
    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, features: torch.Tensor) -> "FeatureStandardizer":
        if features.ndim != 2 or len(features) == 0:
            raise ValueError("non-empty [N,D] features required")
        return cls(features.mean(dim=0), features.std(dim=0).clamp(min=1e-5))

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.mean) / self.std


def logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def candidate_features(
    boxes: np.ndarray,
    class_scores: np.ndarray,
    centerness_scores: np.ndarray,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Build inference-available geometry, score and local-agreement features."""

    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    cls = np.asarray(class_scores, dtype=np.float64).reshape(-1)
    center = np.asarray(centerness_scores, dtype=np.float64).reshape(-1)
    if len(boxes) != len(cls) or len(boxes) != len(center):
        raise ValueError("box and score lengths differ")
    if not len(boxes):
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
    base = np.sqrt(np.clip(cls * center, 0.0, 1.0))
    width = np.maximum(boxes[:, 2] - boxes[:, 0], 1e-6)
    height = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-6)
    norm_width = width / float(image_width)
    norm_height = height / float(image_height)
    cx = (boxes[:, 0] + boxes[:, 2]) / (2.0 * image_width)
    cy = (boxes[:, 1] + boxes[:, 3]) / (2.0 * image_height)
    overlaps = pairwise_iou_numpy(boxes, boxes)
    np.fill_diagonal(overlaps, 0.0)
    maximum_neighbor_iou = overlaps.max(axis=1) if len(boxes) > 1 else np.zeros(len(boxes))
    neighbor_count = np.minimum((overlaps >= 0.50).sum(axis=1), 10) / 10.0
    masked_scores = np.where(overlaps > 0.0, base[None, :], -1.0)
    maximum_neighbor_score = masked_scores.max(axis=1)
    maximum_neighbor_score = np.maximum(maximum_neighbor_score, 0.0)
    margin = base - maximum_neighbor_score
    result = np.stack((
        logit(cls), logit(center), base, cx, cy, norm_width, norm_height,
        np.log(np.maximum(norm_width * norm_height, 1e-8)),
        np.log(np.maximum(norm_width / norm_height, 1e-8)),
        maximum_neighbor_iou, neighbor_count, maximum_neighbor_score, margin,
    ), axis=1)
    if not np.isfinite(result).all():
        raise ValueError("candidate features contain non-finite values")
    return result.astype(np.float32)


def maximum_iou_targets(boxes: np.ndarray, ground_truth_boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    ground_truth_boxes = np.asarray(ground_truth_boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return np.empty(0, dtype=np.float32)
    if len(ground_truth_boxes) == 0:
        return np.zeros(len(boxes), dtype=np.float32)
    return pairwise_iou_numpy(boxes, ground_truth_boxes).max(axis=1).astype(np.float32)


def select_balanced_rows(
    targets: np.ndarray,
    base_scores: np.ndarray,
    *,
    positive_min_iou: float = 0.10,
    background_ratio: int = 3,
) -> np.ndarray:
    """Keep all informative candidates and highest-score hard backgrounds."""

    targets = np.asarray(targets, dtype=np.float64)
    base_scores = np.asarray(base_scores, dtype=np.float64)
    informative = np.flatnonzero(targets >= positive_min_iou)
    background = np.flatnonzero(targets < positive_min_iou)
    background_count = min(len(background), max(30, background_ratio * len(informative)))
    if background_count:
        order = np.argsort(-base_scores[background], kind="stable")[:background_count]
        background = background[order]
    else:
        background = background[:0]
    return np.concatenate((informative, background)).astype(np.int64, copy=False)


def combine_quality_score(base_score: np.ndarray, quality: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    base = np.clip(np.asarray(base_score, dtype=np.float64), 0.0, 1.0)
    quality = np.clip(np.asarray(quality, dtype=np.float64), 1e-6, 1.0)
    return (base * np.power(quality, alpha)).astype(np.float32)


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Mann-Whitney AUROC with average ranks for deterministic ties."""

    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return float((ranks[labels].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def pairwise_inversion_accuracy(
    boxes_by_image: list[np.ndarray],
    base_by_image: list[np.ndarray],
    target_by_image: list[np.ndarray],
    predicted_by_image: list[np.ndarray],
    *,
    nms_iou: float = 0.50,
    quality_margin: float = 0.05,
) -> dict[str, float | int | None]:
    """Accuracy on overlap pairs where confidence prefers the worse-localized box."""

    correct = ties = total = 0
    for boxes, base, target, predicted in zip(
        boxes_by_image, base_by_image, target_by_image, predicted_by_image,
    ):
        overlap = pairwise_iou_numpy(boxes, boxes)
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if overlap[i, j] <= nms_iou:
                    continue
                if base[i] > base[j] and target[j] > target[i] + quality_margin:
                    worse, better = i, j
                elif base[j] > base[i] and target[i] > target[j] + quality_margin:
                    worse, better = j, i
                else:
                    continue
                total += 1
                if predicted[better] > predicted[worse]:
                    correct += 1
                elif predicted[better] == predicted[worse]:
                    ties += 1
    return {
        "pairs": total,
        "correct": correct,
        "ties": ties,
        "accuracy": correct / total if total else None,
    }
