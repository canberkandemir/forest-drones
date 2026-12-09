"""Integrity and statistical helpers for saved-prediction validation."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .detection import box_iou
from .evaluation import DEFAULT_RECALL_THRESHOLDS, EvaluationGroundTruth, EvaluationPrediction


@dataclass(frozen=True)
class RankedOutcome:
    score: float
    folder_index: int
    true_positive: int
    visibility: int | None


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_artifact_path(value: str, artifact_root: Path) -> Path:
    expanded = value.replace("$LOGXY_ARTIFACT_ROOT", str(artifact_root))
    path = Path(os.path.expandvars(expanded)).expanduser()
    if not path.is_absolute():
        path = artifact_root / path
    return path.resolve()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_inventory(manifest: dict[str, Any]) -> dict[str, Any]:
    rows = manifest.get("images", [])
    image_ids = [int(row["image_id"]) for row in rows]
    file_names = [str(row["file_name"]) for row in rows]
    folders = [str(row.get("folder") or Path(row["file_name"]).parent) for row in rows]
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Manifest contains duplicate image IDs")
    if len(set(file_names)) != len(file_names):
        raise ValueError("Manifest contains duplicate file names")
    visibility_counts: Counter[int] = Counter()
    for row in rows:
        if row.get("visibility_counts"):
            visibility_counts.update(
                {int(key): int(value) for key, value in row["visibility_counts"].items()}
            )
        else:
            visibility_counts.update(int(value) for value in row.get("visibilities", []))
    return {
        "images": len(rows),
        "image_ids": image_ids,
        "folders": sorted(set(folders)),
        "folder_image_counts": dict(sorted(Counter(folders).items())),
        "manifest_ground_truth": sum(int(row.get("annotation_count", 0)) for row in rows),
        "visibility_counts": dict(sorted(visibility_counts.items())),
    }


def prediction_inventory(rows: list[dict[str, Any]], image_ids: set[int]) -> dict[str, Any]:
    selected = [row for row in rows if int(row["image_id"]) in image_ids]
    covered = {int(row["image_id"]) for row in selected}
    unknown = {int(row["image_id"]) for row in rows} - image_ids
    scores = [float(row["score"]) for row in selected]
    return {
        "predictions": len(selected),
        "covered_images": len(covered),
        "missing_images": sorted(image_ids - covered),
        "unknown_image_ids": sorted(unknown),
        "minimum_score": min(scores) if scores else None,
        "maximum_score": max(scores) if scores else None,
    }


def verify_inputs(config_path: Path, artifact_root: Path) -> dict[str, Any]:
    config = load_json(config_path)
    manifest_path = resolve_artifact_path(config["manifest"], artifact_root)
    if sha256_file(manifest_path) != config["manifest_sha256"]:
        raise ValueError("Manifest SHA-256 mismatch")
    manifest = load_json(manifest_path)
    manifest_stats = manifest_inventory(manifest)
    expected = {
        "images": int(config["expected_images"]),
        "manifest_ground_truth": int(config["expected_ground_truth"]),
        "folders": int(config["expected_folders"]),
    }
    observed = {
        "images": manifest_stats["images"],
        "manifest_ground_truth": manifest_stats["manifest_ground_truth"],
        "folders": len(manifest_stats["folders"]),
    }
    if observed != expected:
        raise ValueError(f"Manifest population mismatch: expected={expected} observed={observed}")

    models: dict[str, Any] = {}
    image_ids = set(manifest_stats["image_ids"])
    for model, spec in config["models"].items():
        path = resolve_artifact_path(spec["predictions"], artifact_root)
        digest = sha256_file(path)
        if digest != spec["prediction_sha256"]:
            raise ValueError(f"Prediction SHA-256 mismatch for {model}")
        inventory = prediction_inventory(load_json(path), image_ids)
        if inventory["predictions"] != int(spec["expected_saved_predictions"]):
            raise ValueError(f"Prediction count mismatch for {model}")
        if inventory["covered_images"] != len(image_ids) or inventory["missing_images"]:
            raise ValueError(f"Prediction image coverage mismatch for {model}")
        if inventory["unknown_image_ids"]:
            raise ValueError(f"Prediction file contains unknown image IDs for {model}")
        if abs(inventory["minimum_score"] - float(spec["expected_minimum_score"])) > 1e-12:
            raise ValueError(f"Minimum prediction score mismatch for {model}")
        models[model] = {"path": str(path), "sha256": digest, **inventory}

    return {
        "phase": config["phase"],
        "config": str(config_path.resolve()),
        "artifact_root": str(artifact_root.resolve()),
        "manifest": {"path": str(manifest_path), "sha256": config["manifest_sha256"], **manifest_stats},
        "models": models,
        "integrity": "PASS",
    }


def paired_folder_samples(folder_count: int, resamples: int, seed: int) -> np.ndarray:
    """Return multinomial folder multiplicities shared by every model."""
    if folder_count <= 0 or resamples <= 0:
        raise ValueError("folder_count and resamples must be positive")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, folder_count, size=(resamples, folder_count))
    counts = np.zeros((resamples, folder_count), dtype=np.int16)
    rows = np.repeat(np.arange(resamples), folder_count)
    np.add.at(counts, (rows, draws.ravel()), 1)
    return counts


def bootstrap_copy_ids(image_ids: list[int], folder_indices: list[int], counts: np.ndarray) -> list[str]:
    """Create collision-free IDs for a repeated-folder synthetic bootstrap sample."""
    result: list[str] = []
    copy_number = Counter()
    for folder_index, multiplicity in enumerate(counts.tolist()):
        for _ in range(int(multiplicity)):
            copy_number[folder_index] += 1
            copy_id = copy_number[folder_index]
            result.extend(
                f"f{folder_index}:c{copy_id}:i{image_id}"
                for image_id, item_folder in zip(image_ids, folder_indices)
                if item_folder == folder_index
            )
    if len(result) != len(set(result)):
        raise AssertionError("Bootstrap copy IDs are not unique")
    return result


def match_ranked_outcomes(
    ground_truth_by_image: dict[int, list[EvaluationGroundTruth]],
    predictions_by_image: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
    image_folder_indices: dict[int, int],
    iou_threshold: float,
    max_detections: int = 100,
) -> list[RankedOutcome]:
    outcomes: list[RankedOutcome] = []
    for image_id in image_ids:
        ground_truth = ground_truth_by_image.get(image_id, [])
        predictions = sorted(
            predictions_by_image.get(image_id, []),
            key=lambda item: item.confidence,
            reverse=True,
        )[:max_detections]
        unmatched = set(range(len(ground_truth)))
        for prediction in predictions:
            best_index = max(
                unmatched,
                key=lambda index: box_iou(prediction.box, ground_truth[index].box),
                default=None,
            )
            is_tp = int(
                best_index is not None
                and box_iou(prediction.box, ground_truth[best_index].box) >= iou_threshold
            )
            visibility = None
            if is_tp and best_index is not None:
                visibility = ground_truth[best_index].visibility_level
                unmatched.remove(best_index)
            outcomes.append(
                RankedOutcome(
                    float(prediction.confidence),
                    int(image_folder_indices[image_id]),
                    is_tp,
                    visibility,
                )
            )
    return sorted(outcomes, key=lambda item: item.score, reverse=True)


def weighted_ap(
    outcomes: list[RankedOutcome],
    folder_multiplicities: np.ndarray,
    ground_truth_by_folder: np.ndarray,
    recall_thresholds: tuple[float, ...] = DEFAULT_RECALL_THRESHOLDS,
) -> tuple[float, float]:
    total_gt = float(np.dot(folder_multiplicities, ground_truth_by_folder))
    if total_gt <= 0 or not outcomes:
        return 0.0, 0.0
    folder = np.fromiter((item.folder_index for item in outcomes), dtype=np.int16)
    true_positive = np.fromiter((item.true_positive for item in outcomes), dtype=np.float64)
    weight = folder_multiplicities[folder].astype(np.float64)
    tp = np.cumsum(weight * true_positive)
    fp = np.cumsum(weight * (1.0 - true_positive))
    recall = tp / total_gt
    precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.asarray(recall_thresholds), side="left")
    sampled = np.where(indices < len(envelope), envelope[np.minimum(indices, len(envelope) - 1)], 0.0)
    return float(np.mean(sampled)), float(recall[-1])


def froc_operating_point(
    outcomes: list[RankedOutcome],
    folder_multiplicities: np.ndarray,
    images_by_folder: np.ndarray,
    ground_truth_by_folder: np.ndarray,
    visibility_ground_truth_by_folder: dict[int, np.ndarray],
    fp_budget: float,
) -> dict[str, Any] | None:
    total_images = float(np.dot(folder_multiplicities, images_by_folder))
    total_gt = float(np.dot(folder_multiplicities, ground_truth_by_folder))
    if total_images <= 0 or total_gt <= 0 or not outcomes:
        return None
    folder = np.fromiter((item.folder_index for item in outcomes), dtype=np.int16)
    tp_flag = np.fromiter((item.true_positive for item in outcomes), dtype=np.float64)
    score = np.fromiter((item.score for item in outcomes), dtype=np.float64)
    weight = folder_multiplicities[folder].astype(np.float64)
    group_ends = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
    cumulative_tp = np.cumsum(weight * tp_flag)[group_ends]
    cumulative_fp = np.cumsum(weight * (1.0 - tp_flag))[group_ends]
    fp_per_image = cumulative_fp / total_images
    supported = np.flatnonzero(fp_per_image <= fp_budget + 1e-12)
    if supported.size == 0:
        return {"threshold": float("inf"), "recall": 0.0, "fp_per_image": 0.0, "visibility_recall": {str(k): 0.0 for k in visibility_ground_truth_by_folder}}
    selected_group = int(supported[-1])
    selected_end = int(group_ends[selected_group])
    visibility_recall = {}
    selected = outcomes[: selected_end + 1]
    for visibility, denominator_by_folder in visibility_ground_truth_by_folder.items():
        denominator = float(np.dot(folder_multiplicities, denominator_by_folder))
        numerator = sum(
            float(folder_multiplicities[item.folder_index])
            for item in selected
            if item.true_positive and item.visibility == visibility
        )
        visibility_recall[str(visibility)] = numerator / denominator if denominator else None
    return {
        "threshold": float(score[selected_end]),
        "recall": float(cumulative_tp[selected_group] / total_gt),
        "fp_per_image": float(fp_per_image[selected_group]),
        "visibility_recall": visibility_recall,
    }


def froc_curve(
    outcomes: list[RankedOutcome],
    folder_multiplicities: np.ndarray,
    images_by_folder: np.ndarray,
    ground_truth_by_folder: np.ndarray,
    visibility_ground_truth_by_folder: dict[int, np.ndarray],
) -> list[dict[str, Any]]:
    """Return tie-safe empirical FROC points, including the empty origin."""
    total_images = float(np.dot(folder_multiplicities, images_by_folder))
    total_gt = float(np.dot(folder_multiplicities, ground_truth_by_folder))
    if total_images <= 0 or total_gt <= 0:
        return []
    initial = {
        "threshold": float("inf"),
        "fp_per_image": 0.0,
        "recall": 0.0,
        **{f"R{visibility}": 0.0 for visibility in visibility_ground_truth_by_folder},
    }
    if not outcomes:
        return [initial]
    folder = np.fromiter((item.folder_index for item in outcomes), dtype=np.int16)
    score = np.fromiter((item.score for item in outcomes), dtype=np.float64)
    tp = np.fromiter((item.true_positive for item in outcomes), dtype=np.float64)
    weight = folder_multiplicities[folder].astype(np.float64)
    group_ends = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
    cumulative_tp = np.cumsum(weight * tp)[group_ends]
    cumulative_fp = np.cumsum(weight * (1.0 - tp))[group_ends]
    visibility_cumulative: dict[int, np.ndarray] = {}
    for visibility in visibility_ground_truth_by_folder:
        indicator = np.fromiter(
            (int(item.true_positive and item.visibility == visibility) for item in outcomes),
            dtype=np.float64,
        )
        visibility_cumulative[visibility] = np.cumsum(weight * indicator)[group_ends]
    rows = [initial]
    for index, end in enumerate(group_ends):
        row: dict[str, Any] = {
            "threshold": float(score[int(end)]),
            "fp_per_image": float(cumulative_fp[index] / total_images),
            "recall": float(cumulative_tp[index] / total_gt),
        }
        for visibility, denominator_by_folder in visibility_ground_truth_by_folder.items():
            denominator = float(np.dot(folder_multiplicities, denominator_by_folder))
            row[f"R{visibility}"] = (
                float(visibility_cumulative[visibility][index] / denominator)
                if denominator
                else None
            )
        rows.append(row)
    return rows


def partial_froc_area(
    rows: list[dict[str, Any]],
    max_fp_per_image: float,
    recall_key: str = "recall",
) -> dict[str, float] | None:
    """Trapezoidal partial FROC area with interpolation at the upper boundary."""
    valid = [
        (float(row["fp_per_image"]), float(row[recall_key]))
        for row in rows
        if row.get(recall_key) is not None
    ]
    if not valid or max_fp_per_image <= 0:
        return None
    points: list[tuple[float, float]] = []
    for x, y in valid:
        if x <= max_fp_per_image:
            if points and x == points[-1][0]:
                points[-1] = (x, max(y, points[-1][1]))
            else:
                points.append((x, y))
        else:
            if points:
                x0, y0 = points[-1]
                fraction = (max_fp_per_image - x0) / (x - x0) if x > x0 else 0.0
                points.append((max_fp_per_image, y0 + fraction * (y - y0)))
            break
    if not points:
        return None
    if points[-1][0] < max_fp_per_image:
        points.append((max_fp_per_image, points[-1][1]))
    x = np.asarray([item[0] for item in points], dtype=float)
    y = np.asarray([item[1] for item in points], dtype=float)
    area = float(np.trapezoid(y, x))
    return {"area": area, "normalized_area": area / max_fp_per_image}


def folder_counts_at_threshold(
    outcomes: list[RankedOutcome],
    threshold: float,
    folder_count: int,
    visibilities: tuple[int, ...] = (20, 40, 70, 100),
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    tp = np.zeros(folder_count, dtype=np.int64)
    fp = np.zeros(folder_count, dtype=np.int64)
    visibility_tp = {value: np.zeros(folder_count, dtype=np.int64) for value in visibilities}
    for item in outcomes:
        if item.score < threshold:
            break
        if item.true_positive:
            tp[item.folder_index] += 1
            if item.visibility in visibility_tp:
                visibility_tp[int(item.visibility)][item.folder_index] += 1
        else:
            fp[item.folder_index] += 1
    return tp, fp, visibility_tp


def percentile_interval(values: np.ndarray, confidence_level: float = 0.95) -> tuple[float, float]:
    alpha = 1.0 - confidence_level
    low, high = np.quantile(np.asarray(values, dtype=float), [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)
