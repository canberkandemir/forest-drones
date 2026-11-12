"""Protocol-aware benchmark and future-analysis utilities for LogXY.

The experiment registry remains the source of truth for execution status.  This
module supplies a small normalized layer for results that have sufficiently
explicit metric and protocol provenance.  It deliberately refuses to rank
records evaluated on incompatible datasets, splits, or metric families.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .detection import box_iou


UNAVAILABLE = "unavailable"
COMPLETED_PREFIX = "completed"


@dataclass(frozen=True)
class BenchmarkProtocol:
    dataset: str
    split: str
    metric_family: str
    iou_matching: str = UNAVAILABLE
    max_detections: str = UNAVAILABLE
    threshold_source: str = UNAVAILABLE
    nms: str = UNAVAILABLE
    image_set_id: str = UNAVAILABLE


@dataclass(frozen=True)
class BenchmarkRecord:
    record_id: str
    experiment: str
    status: str
    model: str
    protocol: BenchmarkProtocol
    metrics: Mapping[str, float | int | str | None]
    checkpoint: str = UNAVAILABLE
    configuration: str = UNAVAILABLE
    wandb_run_id: str = UNAVAILABLE
    report_path: str = UNAVAILABLE
    notes: str = ""

    def flat_dict(self, metric_names: Sequence[str]) -> dict[str, Any]:
        row: dict[str, Any] = {
            "record_id": self.record_id,
            "experiment": self.experiment,
            "status": self.status,
            "model": self.model,
            "dataset": self.protocol.dataset,
            "split": self.protocol.split,
            "metric_family": self.protocol.metric_family,
            "iou_matching": self.protocol.iou_matching,
            "max_detections": self.protocol.max_detections,
            "threshold_source": self.protocol.threshold_source,
            "nms": self.protocol.nms,
            "image_set_id": self.protocol.image_set_id,
            "checkpoint": self.checkpoint,
            "configuration": self.configuration,
            "wandb_run_id": self.wandb_run_id,
            "report_path": self.report_path,
            "notes": self.notes,
        }
        for name in metric_names:
            row[name] = normalize_metric_value(self.metrics.get(name))
        return row


def normalize_metric_value(value: Any) -> float | int | str:
    """Return a stable CSV value without inventing missing metrics."""

    if value is None or value == "":
        return UNAVAILABLE
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value if math.isfinite(float(value)) else UNAVAILABLE
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else UNAVAILABLE
    raise TypeError(f"Unsupported metric value type: {type(value).__name__}")


def load_experiment_registry(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "phase",
        "experiment",
        "status",
        "entry_point",
        "dependencies",
        "dataset",
        "checkpoint_or_model",
        "primary_outputs",
        "metrics_or_notes",
    }
    if not rows:
        raise ValueError("Experiment registry is empty")
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Experiment registry is missing columns: {sorted(missing)}")
    return rows


def load_benchmark_records(path: Path) -> list[BenchmarkRecord]:
    """Load the explicit, provenance-bearing subset of normalized results."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Benchmark record file must contain a JSON list")
    records: list[BenchmarkRecord] = []
    for item in payload:
        protocol = BenchmarkProtocol(**item.pop("protocol"))
        records.append(BenchmarkRecord(protocol=protocol, **item))
    duplicates = duplicate_record_ids(records)
    if duplicates:
        raise ValueError(f"Duplicate benchmark record IDs: {sorted(duplicates)}")
    return records


def execution_class(status: str) -> str:
    normalized = status.strip().lower()
    if normalized.startswith(COMPLETED_PREFIX) or normalized == "legacy":
        return "executed_or_verified"
    if normalized.startswith("prepared"):
        return "prepared_not_executed"
    if "blocked" in normalized:
        return "blocked"
    if "feasibility" in normalized or normalized == "not_started":
        return "not_executed"
    if normalized == "interrupted":
        return "interrupted"
    return "other"


def registry_report_path(row: Mapping[str, str]) -> str:
    candidates = (row["primary_outputs"] + ";" + row["entry_point"]).split(";")
    for candidate in candidates:
        value = candidate.strip()
        if value.startswith("docs/reports/") and value.endswith(".md"):
            return value
    return UNAVAILABLE


def build_registry_inventory(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    inventory = []
    for index, row in enumerate(rows, start=1):
        inventory.append(
            {
                "registry_row": index,
                "phase": row["phase"],
                "experiment": row["experiment"],
                "status": row["status"],
                "execution_class": execution_class(row["status"]),
                "dataset_and_split": row["dataset"],
                "identified_split": identify_split(row["dataset"]),
                "entry_point": row["entry_point"],
                "dependencies": row["dependencies"],
                "checkpoint_or_model": row["checkpoint_or_model"] or UNAVAILABLE,
                "primary_outputs": row["primary_outputs"] or UNAVAILABLE,
                "report_path": registry_report_path(row),
                "metrics_or_notes": row["metrics_or_notes"] or UNAVAILABLE,
            }
        )
    return inventory


def write_csv_rows(
    path: Path, rows: list[dict[str, Any]], fieldnames: Sequence[str]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def identify_split(dataset_description: str) -> str:
    """Identify split class conservatively from registry prose."""

    text = dataset_description.lower()
    ordered = (
        ("scene-disjoint216", "independent_scene216"),
        ("scene216", "independent_scene216"),
        ("holdout1200", "holdout1200"),
        ("test1376", "independent_test1376"),
        ("official thermal test", "independent_test1376"),
        ("val1172", "validation1172_near_duplicate_filtered"),
        ("val600", "validation600"),
        ("calibration200", "calibration200"),
        ("calibration100", "calibration100"),
        ("train5000", "train5000"),
        ("train4685", "train4685"),
        ("train1000", "train1000"),
        ("train400", "train400"),
        ("pilot200", "pilot200"),
        ("benchmark49", "development_benchmark49"),
    )
    found = [label for token, label in ordered if token in text]
    return "+".join(dict.fromkeys(found)) if found else UNAVAILABLE


def compatibility_issues(
    left: BenchmarkProtocol, right: BenchmarkProtocol
) -> list[str]:
    """List protocol differences that prevent a controlled comparison."""

    fields = (
        "dataset",
        "split",
        "metric_family",
        "iou_matching",
        "max_detections",
        "threshold_source",
        "nms",
        "image_set_id",
    )
    issues = []
    for field in fields:
        lhs = getattr(left, field)
        rhs = getattr(right, field)
        if lhs != rhs:
            issues.append(f"{field}: {lhs!r} != {rhs!r}")
    return issues


def are_comparable(left: BenchmarkRecord, right: BenchmarkRecord) -> bool:
    return not compatibility_issues(left.protocol, right.protocol)


def duplicate_record_ids(records: Iterable[BenchmarkRecord]) -> set[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for record in records:
        if record.record_id in seen:
            duplicates.add(record.record_id)
        seen.add(record.record_id)
    return duplicates


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float] | None:
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("Require 0 <= successes <= total")
    if total == 0:
        return None
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def subgroup_recall(
    outcomes: Iterable[Mapping[str, Any]],
    group_fields: Sequence[str],
) -> list[dict[str, Any]]:
    """Aggregate one-to-one GT outcomes by verified annotation fields.

    Each input row represents one ground-truth person and must contain a
    boolean ``matched`` value. Missing grouping values are retained as
    ``unavailable`` rather than mapped to invented categories.
    """

    if not group_fields:
        raise ValueError("At least one grouping field is required")
    grouped: dict[tuple[str, ...], list[bool]] = defaultdict(list)
    for row in outcomes:
        if "matched" not in row or not isinstance(row["matched"], (bool, np.bool_)):
            raise ValueError("Every outcome must contain boolean 'matched'")
        key = tuple(
            str(row.get(field, UNAVAILABLE))
            if row.get(field) not in (None, "")
            else UNAVAILABLE
            for field in group_fields
        )
        grouped[key].append(bool(row["matched"]))

    result = []
    for key in sorted(grouped):
        values = grouped[key]
        successes = sum(values)
        total = len(values)
        interval = wilson_interval(successes, total)
        record = {field: value for field, value in zip(group_fields, key)}
        record.update(
            {
                "true_positives": successes,
                "ground_truth": total,
                "recall": successes / total,
                "ci95_low": interval[0] if interval else UNAVAILABLE,
                "ci95_high": interval[1] if interval else UNAVAILABLE,
            }
        )
        result.append(record)
    return result


def _validate_xyxy(box: Sequence[float], label: str) -> list[float]:
    if len(box) != 4:
        raise ValueError(f"{label} box must contain four values")
    values = [float(value) for value in box]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{label} box must be finite")
    if values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError(f"{label} box must have positive area")
    return values


def validate_belongings_inputs(
    predictions: Iterable[Mapping[str, Any]],
    belongings: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate predictions and belongings annotations without changing labels."""

    checked_predictions: list[dict[str, Any]] = []
    for index, prediction in enumerate(predictions):
        if "image_id" not in prediction or "score" not in prediction:
            raise ValueError("Prediction requires image_id and score")
        score = float(prediction["score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError("Prediction score must be in [0, 1]")
        checked_predictions.append(
            {
                **prediction,
                "box": _validate_xyxy(prediction["box"], f"prediction[{index}]"),
                "score": score,
            }
        )

    checked_belongings: list[dict[str, Any]] = []
    for index, item in enumerate(belongings):
        category = str(item.get("category", "")).strip()
        if "image_id" not in item or not category:
            raise ValueError("Belongings annotation requires image_id and category")
        checked_belongings.append(
            {
                **item,
                "category": category,
                "box": _validate_xyxy(item["box"], f"belonging[{index}]"),
            }
        )
    return checked_predictions, checked_belongings


def candidate_belongings_overlaps(
    predictions: Iterable[Mapping[str, Any]],
    belongings: Iterable[Mapping[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Return candidate overlaps, never definitive false-positive labels."""

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")
    predictions_checked, belongings_checked = validate_belongings_inputs(
        predictions, belongings
    )
    by_image: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for item in belongings_checked:
        by_image[item["image_id"]].append(item)
    overlaps: list[dict[str, Any]] = []
    for prediction_index, prediction in enumerate(predictions_checked):
        for item in by_image.get(prediction["image_id"], []):
            iou = box_iou(prediction["box"], item["box"])
            if iou >= iou_threshold:
                overlaps.append(
                    {
                        "image_id": prediction["image_id"],
                        "prediction_index": prediction_index,
                        "score": prediction["score"],
                        "belongings_category": item["category"],
                        "iou": iou,
                        "review_status": "candidate_overlap_requires_person_review",
                    }
                )
    return overlaps


def _binary_masks(
    prediction: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target masks must have identical shapes")
    if prediction.ndim != 2:
        raise ValueError("Binary segmentation metrics expect 2D masks")
    return prediction, target


def dice_score(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction, target = _binary_masks(prediction, target)
    denominator = int(prediction.sum()) + int(target.sum())
    if denominator == 0:
        return 1.0
    return 2.0 * float(np.logical_and(prediction, target).sum()) / denominator


def mask_iou(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction, target = _binary_masks(prediction, target)
    union = int(np.logical_or(prediction, target).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(prediction, target).sum()) / union


def mean_iou(
    prediction: np.ndarray, target: np.ndarray, class_ids: Sequence[int]
) -> float | None:
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target masks must have identical shapes")
    values = []
    for class_id in class_ids:
        union = np.logical_or(prediction == class_id, target == class_id).sum()
        if union:
            values.append(
                float(np.logical_and(prediction == class_id, target == class_id).sum())
                / float(union)
            )
    return float(np.mean(values)) if values else None


def _surface_points(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.empty((0, 2), dtype=float)
    padded = np.pad(mask, 1, constant_values=False)
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return np.argwhere(mask & ~interior).astype(float)


def hd95(prediction: np.ndarray, target: np.ndarray) -> float | None:
    """Symmetric 95th-percentile surface distance in pixels.

    Returns ``None`` when exactly one mask is empty because the finite distance
    is undefined. Both-empty masks have distance zero.
    """

    prediction, target = _binary_masks(prediction, target)
    pred_points = _surface_points(prediction)
    target_points = _surface_points(target)
    if not len(pred_points) and not len(target_points):
        return 0.0
    if not len(pred_points) or not len(target_points):
        return None
    distances = np.sqrt(
        ((pred_points[:, None, :] - target_points[None, :, :]) ** 2).sum(axis=2)
    )
    directed = np.concatenate((distances.min(axis=1), distances.min(axis=0)))
    return float(np.percentile(directed, 95))


def record_to_dict(record: BenchmarkRecord) -> dict[str, Any]:
    return asdict(record)
