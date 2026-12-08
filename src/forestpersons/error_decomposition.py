"""Single-class detection error decomposition for saved predictions.

The helpers in this module operate on already-decoded boxes.  They do not
pretend that post-NMS detections are raw proposals, and they keep the exclusive
prediction taxonomy separate from overlapping ground-truth stage diagnostics.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class Detection:
    image_id: int | str
    box: tuple[float, float, float, float]
    score: float
    source_index: int = 0


@dataclass(frozen=True)
class GroundTruth:
    image_id: int | str
    annotation_id: int | str
    box: tuple[float, float, float, float]
    visibility: int | None = None
    pose: str | None = None


def xywh_to_xyxy(box: Sequence[float]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError("A box must contain four values")
    x, y, width, height = (float(value) for value in box)
    if not np.isfinite([x, y, width, height]).all():
        raise ValueError("Box values must be finite")
    return x, y, x + max(width, 0.0), y + max(height, 0.0)


def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(value) for value in box_a)
    bx1, by1, bx2, by2 = (float(value) for value in box_b)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def _stable_score_order(detections: Sequence[Detection]) -> list[int]:
    return sorted(
        range(len(detections)),
        key=lambda index: (-detections[index].score, detections[index].source_index, index),
    )


def exclusive_prediction_taxonomy(
    detections: Sequence[Detection],
    ground_truth: Sequence[GroundTruth],
    *,
    match_iou: float = 0.50,
    localization_floor: float = 0.10,
) -> dict[str, Any]:
    """Assign every prediction to exactly one single-class error category.

    Score-ranked one-to-one matching defines ``correct`` and ``duplicate``.
    Unmatched predictions with best IoU in ``[localization_floor, match_iou)``
    are localization errors; lower-overlap predictions are background errors.
    Missed ground truths are reported separately because they are not a
    prediction category.
    """

    if not 0.0 <= localization_floor < match_iou <= 1.0:
        raise ValueError("Require 0 <= localization_floor < match_iou <= 1")
    gt_by_image: dict[int | str, list[GroundTruth]] = defaultdict(list)
    pred_by_image: dict[int | str, list[Detection]] = defaultdict(list)
    for item in ground_truth:
        gt_by_image[item.image_id].append(item)
    for item in detections:
        pred_by_image[item.image_id].append(item)

    counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    matched_annotations: set[int | str] = set()
    for image_id in sorted(set(gt_by_image) | set(pred_by_image), key=str):
        image_gt = gt_by_image.get(image_id, [])
        image_predictions = pred_by_image.get(image_id, [])
        matched_local: set[int] = set()
        for prediction_index in _stable_score_order(image_predictions):
            prediction = image_predictions[prediction_index]
            overlaps = [iou(prediction.box, item.box) for item in image_gt]
            best_any = max(overlaps, default=0.0)
            eligible = [
                (overlap, gt_index)
                for gt_index, overlap in enumerate(overlaps)
                if gt_index not in matched_local and overlap >= match_iou
            ]
            if eligible:
                best_iou, gt_index = max(eligible, key=lambda pair: (pair[0], -pair[1]))
                matched_local.add(gt_index)
                matched_annotations.add(image_gt[gt_index].annotation_id)
                category = "correct"
                annotation_id: int | str | None = image_gt[gt_index].annotation_id
            elif best_any >= match_iou:
                best_iou = best_any
                category = "duplicate"
                annotation_id = None
            elif best_any >= localization_floor:
                best_iou = best_any
                category = "localization"
                annotation_id = None
            else:
                best_iou = best_any
                category = "background"
                annotation_id = None
            counts[category] += 1
            rows.append(
                {
                    "image_id": image_id,
                    "source_index": prediction.source_index,
                    "score": prediction.score,
                    "category": category,
                    "best_iou": best_iou,
                    "matched_annotation_id": annotation_id,
                }
            )
    missed = [item for item in ground_truth if item.annotation_id not in matched_annotations]
    return {
        "counts": {
            "correct": counts["correct"],
            "duplicate": counts["duplicate"],
            "localization": counts["localization"],
            "background": counts["background"],
            "missed_ground_truth": len(missed),
        },
        "prediction_rows": rows,
        "matched_annotation_ids": sorted(matched_annotations, key=str),
        "missed_annotation_ids": sorted((item.annotation_id for item in missed), key=str),
    }


def ground_truth_coverage(
    detections: Sequence[Detection],
    ground_truth: Sequence[GroundTruth],
    *,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Return best saved-candidate geometry for every ground-truth instance."""

    by_image: dict[int | str, list[Detection]] = defaultdict(list)
    for item in detections:
        if threshold is None or item.score >= threshold:
            by_image[item.image_id].append(item)
    rows: list[dict[str, Any]] = []
    for item in ground_truth:
        candidates = by_image.get(item.image_id, [])
        if candidates:
            overlaps = np.asarray([iou(candidate.box, item.box) for candidate in candidates])
            best_index = int(np.argmax(overlaps))
            best = candidates[best_index]
            best_iou = float(overlaps[best_index])
            gx1, gy1, gx2, gy2 = item.box
            px1, py1, px2, py2 = best.box
            gt_width, gt_height = gx2 - gx1, gy2 - gy1
            pred_width, pred_height = px2 - px1, py2 - py1
            center_error = float(
                np.hypot((px1 + px2 - gx1 - gx2) / 2.0, (py1 + py2 - gy1 - gy2) / 2.0)
                / max(np.hypot(gt_width, gt_height), 1e-12)
            )
            width_ratio = pred_width / max(gt_width, 1e-12)
            height_ratio = pred_height / max(gt_height, 1e-12)
            area_ratio = pred_width * pred_height / max(gt_width * gt_height, 1e-12)
            best_score: float | None = best.score
        else:
            best_iou = 0.0
            center_error = width_ratio = height_ratio = area_ratio = None
            best_score = None
        rows.append(
            {
                "image_id": item.image_id,
                "annotation_id": item.annotation_id,
                "visibility": item.visibility,
                "pose": item.pose,
                "best_iou": best_iou,
                "iou50": best_iou >= 0.50,
                "iou75": best_iou >= 0.75,
                "best_score": best_score,
                "normalized_center_error": center_error,
                "width_ratio": width_ratio,
                "height_ratio": height_ratio,
                "area_ratio": area_ratio,
            }
        )
    return rows


def summarize_coverage(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ious = np.asarray([float(row["best_iou"]) for row in rows], dtype=np.float64)
    valid_geometry = [row for row in rows if row.get("width_ratio") is not None]

    def median(key: str) -> float | None:
        values = [float(row[key]) for row in valid_geometry if row.get(key) is not None]
        return float(np.median(values)) if values else None

    return {
        "ground_truth": len(rows),
        "iou50": int(np.count_nonzero(ious >= 0.50)),
        "iou75": int(np.count_nonzero(ious >= 0.75)),
        "median_best_iou": float(np.median(ious)) if len(ious) else None,
        "median_normalized_center_error": median("normalized_center_error"),
        "median_width_ratio": median("width_ratio"),
        "median_height_ratio": median("height_ratio"),
        "median_area_ratio": median("area_ratio"),
    }


def visibility_coverage(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("visibility") if row.get("visibility") is not None else "unavailable")].append(row)
    result = []
    for visibility in sorted(grouped, key=lambda value: (value == "unavailable", value)):
        summary = summarize_coverage(grouped[visibility])
        result.append({"visibility": visibility, **summary})
    return result


def candidate_stage_retention(
    stage_hits: Mapping[str, Iterable[int | str]],
    *,
    ground_truth_ids: Iterable[int | str],
) -> list[dict[str, Any]]:
    """Summarize explicit candidate stages without inferring absent stages."""

    gt_ids = set(ground_truth_ids)
    previous: set[int | str] | None = None
    result = []
    for stage, values in stage_hits.items():
        current = set(values) & gt_ids
        if previous is not None and not current.issubset(previous):
            raise ValueError(f"Candidate stage {stage!r} is not a subset of the previous stage")
        result.append(
            {
                "stage": stage,
                "covered_ground_truth": len(current),
                "ground_truth": len(gt_ids),
                "absolute_coverage": len(current) / len(gt_ids) if gt_ids else 0.0,
                "conditional_retention": (
                    len(current) / len(previous) if previous else (1.0 if previous == set() and not current else None)
                ),
            }
        )
        previous = current
    return result


def score_independent_error_labels(
    detections: Sequence[Detection],
    ground_truth: Sequence[GroundTruth],
    *,
    match_iou: float = 0.50,
) -> list[int]:
    """Return FP labels based only on geometric overlap, independent of score order."""

    gt_by_image: dict[int | str, list[GroundTruth]] = defaultdict(list)
    for item in ground_truth:
        gt_by_image[item.image_id].append(item)
    return [
        int(max((iou(item.box, gt.box) for gt in gt_by_image.get(item.image_id, [])), default=0.0) < match_iou)
        for item in detections
    ]


def binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Tie-safe Mann-Whitney AUROC for binary labels where 1 is positive."""

    labels_array = np.asarray(labels, dtype=np.int64)
    scores_array = np.asarray(scores, dtype=np.float64)
    positives = int(np.count_nonzero(labels_array == 1))
    negatives = int(np.count_nonzero(labels_array == 0))
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores_array, kind="stable")
    ranks = np.empty(len(scores_array), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and scores_array[order[end]] == scores_array[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = float(ranks[labels_array == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
