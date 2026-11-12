"""Utilities for the masked-background EfficientAD adaptation.

These helpers deliberately avoid importing Anomalib so crop/patch geometry can
be tested in the repository's normal development environment.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from PIL import Image


PATCH_SIZE = 16


@dataclass(frozen=True)
class ResizeInfo:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int

    @property
    def scale_x(self) -> float:
        return self.resized_width / self.original_width

    @property
    def scale_y(self) -> float:
        return self.resized_height / self.original_height

    @property
    def grid_width(self) -> int:
        return self.resized_width // PATCH_SIZE

    @property
    def grid_height(self) -> int:
        return self.resized_height // PATCH_SIZE


@dataclass(frozen=True)
class CropBox:
    """Integer ``xyxy`` crop in resized-image coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


def resize_to_patch_grid(image: Image.Image, short_side: int = 672) -> tuple[Image.Image, ResizeInfo]:
    """Use the canonical ForestPersons stride-16 resize geometry."""

    width, height = image.size
    scale = short_side / min(width, height)
    resized_width = max(PATCH_SIZE, int(round(width * scale / PATCH_SIZE)) * PATCH_SIZE)
    resized_height = max(PATCH_SIZE, int(round(height * scale / PATCH_SIZE)) * PATCH_SIZE)
    resized = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    return resized, ResizeInfo(width, height, resized_width, resized_height)


def annotations_to_ground_truth(annotations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert visibility-annotated COCO boxes to canonical xyxy records."""

    output: list[dict[str, Any]] = []
    for annotation in annotations:
        metadata = annotation.get("metadata", {})
        visibility = metadata.get("visibility_level")
        if visibility is None:
            continue
        x, y, width, height = [float(value) for value in annotation["bbox"]]
        output.append(
            {
                "annotation_id": annotation.get("id"),
                "box": [x, y, x + width, y + height],
                "visibility_level": int(visibility),
            }
        )
    return output


def labels_from_ground_truth(
    ground_truth: list[dict[str, Any]], info: ResizeInfo
) -> tuple[np.ndarray, np.ndarray]:
    """Create canonical intersecting-patch labels and visibility values."""

    person = np.zeros((info.grid_height, info.grid_width), dtype=bool)
    visibility = np.zeros((info.grid_height, info.grid_width), dtype=np.int16)
    for gt in ground_truth:
        x1, y1, x2, y2 = gt["box"]
        x1, x2 = x1 * info.scale_x, x2 * info.scale_x
        y1, y2 = y1 * info.scale_y, y2 * info.scale_y
        gx1 = max(0, int(np.floor(x1 / PATCH_SIZE)))
        gy1 = max(0, int(np.floor(y1 / PATCH_SIZE)))
        gx2 = min(info.grid_width, int(np.ceil(x2 / PATCH_SIZE)))
        gy2 = min(info.grid_height, int(np.ceil(y2 / PATCH_SIZE)))
        if gx2 <= gx1 or gy2 <= gy1:
            continue
        unset = visibility[gy1:gy2, gx1:gx2] == 0
        visibility[gy1:gy2, gx1:gx2][unset] = int(gt.get("visibility_level", 0) or 0)
        person[gy1:gy2, gx1:gx2] = True
    return person, visibility


def binary_classification_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int | None]:
    """Canonical patch AUROC and average precision implementation."""

    labels = np.asarray(labels, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return {"positives": positives, "negatives": negatives, "auroc": None, "average_precision": None}
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels, dtype=np.float64)
    fp = np.cumsum(~sorted_labels, dtype=np.float64)
    recall = tp / positives
    precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    average_precision = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    ascending = np.argsort(scores, kind="mergesort")
    rank_sum = (np.flatnonzero(labels[ascending]) + 1).sum()
    auroc = (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    return {"positives": positives, "negatives": negatives, "auroc": float(auroc), "average_precision": average_precision}


def dilate_boxes(
    boxes_xyxy: Iterable[Iterable[float]],
    scale_x: float,
    scale_y: float,
    width: int,
    height: int,
    margin: float,
) -> list[list[float]]:
    """Scale boxes to a resized image, dilate, and clip to image bounds."""

    output: list[list[float]] = []
    for box in boxes_xyxy:
        x1, y1, x2, y2 = [float(value) for value in box]
        output.append(
            [
                max(0.0, x1 * scale_x - margin),
                max(0.0, y1 * scale_y - margin),
                min(float(width), x2 * scale_x + margin),
                min(float(height), y2 * scale_y + margin),
            ]
        )
    return output


def crop_intersects_boxes(crop: CropBox, boxes_xyxy: Iterable[Iterable[float]]) -> bool:
    """Return whether a crop has positive-area overlap with any box."""

    for box in boxes_xyxy:
        x1, y1, x2, y2 = [float(value) for value in box]
        if crop.x1 < x2 and crop.x2 > x1 and crop.y1 < y2 and crop.y2 > y1:
            return True
    return False


def sample_background_crop(
    width: int,
    height: int,
    excluded_boxes: list[list[float]],
    rng: random.Random,
    min_size: int = 128,
    max_size: int = 336,
    attempts: int = 512,
) -> CropBox | None:
    """Sample one deterministic square crop outside all excluded boxes.

    Larger crops are tried first within each random draw. Returning ``None`` is
    intentional: callers must reject an image rather than relax its safety
    margin.
    """

    largest = min(max_size, width, height)
    if largest < min_size:
        return None
    for _ in range(attempts):
        size = rng.randint(min_size, largest)
        x1 = rng.randint(0, width - size)
        y1 = rng.randint(0, height - size)
        crop = CropBox(x1, y1, x1 + size, y1 + size)
        if not crop_intersects_boxes(crop, excluded_boxes):
            return crop
    return None


def patch_mean_scores(anomaly_map: np.ndarray, patch_size: int = 16) -> np.ndarray:
    """Average a pixel anomaly map into a non-overlapping patch grid."""

    array = np.asarray(anomaly_map, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected HxW anomaly map, got {array.shape}")
    height, width = array.shape
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"Anomaly map {array.shape} is not divisible by patch size {patch_size}"
        )
    return array.reshape(
        height // patch_size,
        patch_size,
        width // patch_size,
        patch_size,
    ).mean(axis=(1, 3))


def split_selected_records(
    records: list[dict[str, Any]], calibration_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split records with folder-proportional allocation."""

    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be between zero and one")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record["folder"]), []).append(record)
    target = int(round(len(records) * calibration_fraction))
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for folder, group in grouped.items():
        exact = len(group) * calibration_fraction
        allocations[folder] = int(np.floor(exact))
        remainders.append((exact - allocations[folder], folder))
    remaining = target - sum(allocations.values())
    for _fraction, folder in sorted(remainders, key=lambda item: (-item[0], item[1])):
        if remaining <= 0:
            break
        if allocations[folder] < len(grouped[folder]):
            allocations[folder] += 1
            remaining -= 1
    train: list[dict[str, Any]] = []
    calibration: list[dict[str, Any]] = []
    for folder in sorted(grouped):
        group = sorted(grouped[folder], key=lambda item: str(item["file_name"]))
        random.Random(f"{seed}:{folder}").shuffle(group)
        count = allocations[folder]
        calibration.extend(group[:count])
        train.extend(group[count:])
    return train, calibration
