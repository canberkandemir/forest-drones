"""Saved-prediction diagnostics for Phase 16A.6 thermal YOLO."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from .detection import box_iou


def size_group(box: list[float]) -> str:
    side = max(float(box[2]) - float(box[0]), float(box[3]) - float(box[1]))
    return "lt32" if side < 32 else ("32_to_64" if side < 64 else "ge64")


def analyze_saved_predictions(
    ground_truth: list[dict[str, Any]], predictions: list[dict[str, Any]], threshold: float
) -> dict[str, Any]:
    gt_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    pred_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in ground_truth:
        gt_by_image[int(row["image_id"])].append(row)
    for row in predictions:
        x, y, width, height = map(float, row["bbox"])
        pred_by_image[int(row["image_id"])].append(
            {"box": [x, y, x + width, y + height], "score": float(row["score"])}
        )

    best_ious: list[float] = []
    matched_ious: list[float] = []
    groups: dict[str, dict[str, int]] = defaultdict(lambda: {"ground_truth": 0, "true_positives": 0})
    for image_id, rows in gt_by_image.items():
        boxes = []
        for row in rows:
            x, y, width, height = map(float, row["bbox"])
            box = [x, y, x + width, y + height]
            boxes.append(box)
            groups[size_group(box)]["ground_truth"] += 1
            best_ious.append(max((box_iou(box, p["box"]) for p in pred_by_image[image_id]), default=0.0))
        unmatched = set(range(len(rows)))
        for prediction in sorted(pred_by_image[image_id], key=lambda item: item["score"], reverse=True):
            if prediction["score"] < threshold or not unmatched:
                continue
            best = max(unmatched, key=lambda index: box_iou(prediction["box"], boxes[index]))
            iou = box_iou(prediction["box"], boxes[best])
            if iou >= 0.50:
                matched_ious.append(iou)
                groups[size_group(boxes[best])]["true_positives"] += 1
                unmatched.remove(best)

    return {
        "ground_truth": len(best_ious),
        "saved_candidate_coverage_iou50": sum(value >= 0.50 for value in best_ious) / len(best_ious),
        "saved_candidate_coverage_iou75": sum(value >= 0.75 for value in best_ious) / len(best_ious),
        "best_iou_median": median(best_ious),
        "operating_matched_iou_median": median(matched_ious) if matched_ious else None,
        "by_size": {
            key: {**value, "recall": value["true_positives"] / value["ground_truth"]}
            for key, value in sorted(groups.items())
        },
    }
