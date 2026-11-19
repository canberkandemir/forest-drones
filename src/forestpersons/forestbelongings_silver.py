"""Noisy-label candidate construction and lightweight Phase 10E filters."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from .forestbelongings import box_iou


SILVER_FEATURE_NAMES = (
    "normalized_width", "normalized_height", "log_normalized_area", "log_aspect_ratio"
)


def xywh_to_xyxy(box: Sequence[float]) -> list[float]:
    x, y, width, height = map(float, box)
    return [x, y, x + width, y + height]


def geometry_features(
    box_xyxy: Sequence[float], *, image_width: int, image_height: int,
) -> np.ndarray:
    x1, y1, x2, y2 = map(float, box_xyxy)
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0 or image_width <= 0 or image_height <= 0:
        raise ValueError("candidate and image geometry must have positive size")
    normalized_width, normalized_height = width / image_width, height / image_height
    values = np.asarray([
        normalized_width,
        normalized_height,
        math.log(max(normalized_width * normalized_height, 1e-12)),
        math.log(max(normalized_width / normalized_height, 1e-12)),
    ], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("candidate geometry features are non-finite")
    return values


def matched_person_candidates(
    predictions: Iterable[Mapping[str, Any]],
    person_boxes: Iterable[Sequence[float]],
    *,
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Select at most one highest-score candidate per person GT."""

    people = [list(map(float, box)) for box in person_boxes]
    matched: set[int] = set()
    result: list[dict[str, Any]] = []
    for prediction in sorted(predictions, key=lambda row: float(row["score"]), reverse=True):
        candidates = [
            (box_iou(prediction["box_xyxy"], gt), index)
            for index, gt in enumerate(people) if index not in matched
        ]
        overlap, index = max(candidates, default=(0.0, -1))
        if overlap >= iou_threshold:
            matched.add(index)
            result.append({**prediction, "matched_gt_index": index, "matched_iou": overlap})
    return result


def silver_belonging_negatives(
    predictions: Iterable[Mapping[str, Any]],
    *,
    person_boxes: Iterable[Sequence[float]],
    belonging_rows: Iterable[Mapping[str, Any]],
    ignore_boxes: Iterable[Sequence[float]],
    belonging_iou: float = 0.3,
    exclusion_iou: float = 0.1,
) -> list[dict[str, Any]]:
    """Build conservative noisy negatives, one candidate per belonging object.

    These rows are silver proxies only. They are never represented as verified
    false positives.
    """

    people = [list(map(float, box)) for box in person_boxes]
    ignores = [list(map(float, box)) for box in ignore_boxes]
    belongings = [dict(row) for row in belonging_rows]
    selected: dict[int, dict[str, Any]] = {}
    for prediction in predictions:
        box = prediction["box_xyxy"]
        if max((box_iou(box, gt) for gt in people), default=0.0) >= exclusion_iou:
            continue
        if max((box_iou(box, gt) for gt in ignores), default=0.0) >= exclusion_iou:
            continue
        overlap, belonging = max(
            ((box_iou(box, row["box_xyxy"]), row) for row in belongings),
            key=lambda item: item[0], default=(0.0, None),
        )
        if belonging is None or overlap < belonging_iou:
            continue
        annotation_id = int(belonging["annotation_id"])
        row = {
            **prediction,
            "silver_label": 0,
            "silver_label_provenance": "belonging_overlap_person_and_ignore_excluded",
            "belonging_annotation_id": annotation_id,
            "belonging_category": str(belonging["category"]),
            "belonging_iou": float(overlap),
        }
        prior = selected.get(annotation_id)
        if prior is None or float(row["score"]) > float(prior["score"]):
            selected[annotation_id] = row
    return sorted(selected.values(), key=lambda row: int(row["belonging_annotation_id"]))


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or len(array) < 2:
            raise ValueError("at least two feature rows are required")
        return cls(array.mean(0), np.maximum(array.std(0), 1e-6))

    def transform(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != len(self.mean):
            raise ValueError("feature matrix does not match standardizer")
        return ((array - self.mean) / self.scale).astype(np.float32)


class LogisticFilter(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(features, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.linear(values).squeeze(-1)


class MLPFilter(nn.Module):
    def __init__(self, features: int, hidden: int = 8) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(features, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


def fit_binary_filter(
    model: nn.Module,
    features: np.ndarray,
    labels: Sequence[int],
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> list[float]:
    torch.manual_seed(seed)
    x = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.float32)
    if x.ndim != 2 or y.shape != (len(x),) or set(y.tolist()) != {0.0, 1.0}:
        raise ValueError("aligned features with both binary classes are required")
    positive_weight = torch.tensor([(y == 0).sum() / (y == 1).sum()], dtype=torch.float32)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    losses = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite filter loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def person_probabilities(model: nn.Module, features: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(torch.as_tensor(features, dtype=torch.float32))).numpy()


def count_model_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
