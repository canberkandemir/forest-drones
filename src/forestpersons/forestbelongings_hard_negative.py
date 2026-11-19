"""Leakage-safe Phase 10D development splits and lightweight filter utilities."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .forestbelongings import acquisition_group, sequence_id
from .forestbelongings_review import validate_group_isolation


FEATURE_NAMES = (
    "confidence",
    "normalized_width",
    "normalized_height",
    "log_normalized_area",
    "log_aspect_ratio",
)


def confidence_stratum(model_id: str, score: float) -> str:
    """Return predeclared model-specific low/medium/high review strata."""

    if not 0.0 <= score <= 1.0:
        raise ValueError("candidate score must be in [0, 1]")
    model = str(model_id).lower()
    low_boundary, high_boundary = ((0.04, 0.25) if "yolo" in model else (0.30, 0.59))
    if score < low_boundary:
        return "low"
    if score < high_boundary:
        return "medium"
    return "high"


def stratified_review_sample(
    candidates: Iterable[Mapping[str, Any]], *, maximum: int, max_per_image: int = 3,
) -> list[dict[str, Any]]:
    """Deterministically round-robin review strata without assigning labels."""

    if maximum < 1 or max_per_image < 1:
        raise ValueError("sampling limits must be positive")
    buckets: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for candidate in candidates:
        row = dict(candidate)
        key = (
            str(row["model_id"]), str(row["automatic_outcome"]),
            str(row.get("belonging_category") or "none"),
            str(row["confidence_stratum"]),
            "agreement" if bool(row["detector_agreement"]) else "disagreement",
        )
        buckets.setdefault(key, []).append(row)
    for rows in buckets.values():
        rows.sort(key=lambda row: hashlib.sha256(
            str(row["detection_id"]).encode("utf-8")
        ).hexdigest())
    chosen: list[dict[str, Any]] = []
    per_image: Counter[str] = Counter()
    keys = sorted(buckets)
    while len(chosen) < maximum:
        progressed = False
        for key in keys:
            rows = buckets[key]
            while rows:
                row = rows.pop(0)
                sample_key = str(row["sample_key"])
                if per_image[sample_key] >= max_per_image:
                    continue
                chosen.append(row)
                per_image[sample_key] += 1
                progressed = True
                break
            if len(chosen) >= maximum:
                break
        if not progressed:
            break
    return chosen


def build_development_records(
    train_annotations: Mapping[str, Any],
    protected_evaluation_records: Iterable[Mapping[str, Any]],
    split_groups: Mapping[str, Sequence[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Select official-train images by acquisition group with strict isolation."""

    validate_group_isolation(split_groups)
    protected_groups = {
        str(record["acquisition_group"])
        for record in protected_evaluation_records
        if bool(record.get("primary_evaluation_eligible", False))
    }
    requested_groups = {str(group) for groups in split_groups.values() for group in groups}
    overlap = requested_groups.intersection(protected_groups)
    if overlap:
        raise ValueError(f"development groups overlap protected evaluation: {sorted(overlap)}")

    result = {str(split): [] for split in split_groups}
    group_to_split = {
        str(group): str(split) for split, groups in split_groups.items() for group in groups
    }
    for image in sorted(train_annotations["images"], key=lambda item: str(item["file_name"])):
        sequence = sequence_id(image)
        group = acquisition_group(sequence)
        split = group_to_split.get(group)
        if split is None:
            continue
        result[split].append({
            "sample_key": f"train:{int(image['id'])}",
            "image_id": int(image["id"]),
            "file_name": str(image["file_name"]),
            "width": int(image["width"]),
            "height": int(image["height"]),
            "official_split": "train",
            "phase10d_partition": split,
            "sequence_id": sequence,
            "acquisition_group": group,
            "primary_evaluation_eligible": True,
            "protected_phase10b_evaluation": False,
        })
    missing = requested_groups.difference(
        record["acquisition_group"] for rows in result.values() for record in rows
    )
    if missing:
        raise ValueError(f"requested acquisition groups are absent from train: {sorted(missing)}")
    if any(not rows for rows in result.values()):
        raise ValueError("every development partition must contain images")
    return result


def summarize_development_records(
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    annotations: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    categories = {int(row["id"]): str(row["name"]) for row in annotations["categories"]}
    image_to_split = {
        int(record["image_id"]): split for split, rows in records.items() for record in rows
    }
    counts = {
        split: Counter(images=len(rows), sequences=len({row["sequence_id"] for row in rows}),
                       acquisition_groups=len({row["acquisition_group"] for row in rows}))
        for split, rows in records.items()
    }
    for annotation in annotations["annotations"]:
        split = image_to_split.get(int(annotation["image_id"]))
        if split is None:
            continue
        if int(annotation.get("iscrowd", 0)):
            counts[split]["crowd_or_ignore"] += 1
        elif categories[int(annotation["category_id"])] == "person":
            counts[split]["person_boxes"] += 1
        else:
            counts[split]["belonging_boxes"] += 1
    return {split: dict(values) for split, values in counts.items()}


def candidate_feature_vector(
    box_xyxy: Sequence[float], score: float, *, image_width: int, image_height: int,
) -> np.ndarray:
    box = np.asarray(box_xyxy, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("candidate box must contain four finite xyxy values")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    width, height = box[2] - box[0], box[3] - box[1]
    if width <= 0 or height <= 0 or not 0.0 <= score <= 1.0:
        raise ValueError("candidate geometry or score is invalid")
    normalized_width = width / image_width
    normalized_height = height / image_height
    result = np.asarray([
        score,
        normalized_width,
        normalized_height,
        math.log(max(normalized_width * normalized_height, 1e-12)),
        math.log(max(normalized_width / normalized_height, 1e-12)),
    ], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("candidate features are non-finite")
    return result


@dataclass(frozen=True)
class TrainOnlyStandardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, training_features: np.ndarray) -> "TrainOnlyStandardizer":
        values = np.asarray(training_features, dtype=np.float64)
        if values.ndim != 2 or len(values) < 2:
            raise ValueError("at least two training rows are required")
        return cls(values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6))

    def transform(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.mean):
            raise ValueError("feature dimensions do not match standardizer")
        return ((values - self.mean) / self.std).astype(np.float32)


def deduplicate_candidates(
    candidates: Iterable[Mapping[str, Any]], *, coordinate_precision: int = 3,
) -> list[dict[str, Any]]:
    """Keep the highest-confidence exact candidate per model/image/rounded box."""

    selected: dict[tuple[Any, ...], dict[str, Any]] = {}
    for raw in candidates:
        row = dict(raw)
        box = tuple(round(float(value), coordinate_precision) for value in row["box_xyxy"])
        key = (str(row["model_id"]), str(row["sample_key"]), *box)
        previous = selected.get(key)
        if previous is None or float(row["score"]) > float(previous["score"]):
            selected[key] = row
    return sorted(selected.values(), key=lambda row: (
        str(row["sample_key"]), str(row["model_id"]), -float(row["score"])
    ))


def select_retention_threshold(
    labels: Sequence[int], person_probabilities: Sequence[float], *, minimum_person_recall: float,
) -> dict[str, float | int]:
    """Select on calibration data only: maximize negative suppression at recall floor."""

    y = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(person_probabilities, dtype=np.float64)
    if y.shape != scores.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError("non-empty aligned labels and scores are required")
    if set(np.unique(y)).difference({0, 1}) or not np.isfinite(scores).all():
        raise ValueError("binary labels and finite scores are required")
    if not 0.0 <= minimum_person_recall <= 1.0 or not (y == 1).any() or not (y == 0).any():
        raise ValueError("valid recall floor and both classes are required")
    best: dict[str, float | int] | None = None
    for threshold in sorted({0.0, 1.0, *scores.tolist()}):
        retained = scores >= threshold
        person_recall = float(retained[y == 1].mean())
        negative_suppression = float((~retained[y == 0]).mean())
        if person_recall + 1e-12 < minimum_person_recall:
            continue
        row = {
            "threshold": float(threshold),
            "person_recall": person_recall,
            "negative_suppression": negative_suppression,
            "retained": int(retained.sum()),
        }
        if best is None or (negative_suppression, threshold) > (
            float(best["negative_suppression"]), float(best["threshold"])
        ):
            best = row
    if best is None:
        raise ValueError("no threshold satisfies the person-recall constraint")
    return best
