"""Operating-point diagnostics for occlusion-augmentation predictions."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from .detection import box_iou


def size_group(box: list[float]) -> str:
    width, height = float(box[2]) - float(box[0]), float(box[3]) - float(box[1])
    area = width * height
    return "small" if area < 32**2 else ("medium" if area < 96**2 else "large")


def analyze_operating_predictions(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    image_scenes: dict[int, str],
    threshold: float,
) -> dict[str, Any]:
    groups = defaultdict(lambda: {"ground_truth": 0, "true_positives": 0})
    scenes = defaultdict(lambda: {"images": 0, "ground_truth": 0, "true_positives": 0, "false_positives": 0})
    matched_ids: set[int] = set()
    matched_scores: list[float] = []
    false_scores: list[float] = []
    duplicates = background_false_positives = 0
    for image_id in sorted(image_scenes):
        scene = image_scenes[image_id]
        scenes[scene]["images"] += 1
        rows = ground_truth.get(image_id, [])
        boxes = [row["box"] for row in rows]
        scenes[scene]["ground_truth"] += len(rows)
        for row in rows:
            groups[size_group(row["box"])]["ground_truth"] += 1
        unmatched = set(range(len(rows)))
        for prediction in sorted(
            (row for row in predictions.get(image_id, []) if row["score"] >= threshold),
            key=lambda row: row["score"], reverse=True,
        ):
            all_ious = [box_iou(prediction["box"], box) for box in boxes]
            best = max(unmatched, key=lambda index: all_ious[index]) if unmatched else None
            if best is not None and all_ious[best] >= 0.50:
                unmatched.remove(best)
                matched_ids.add(int(rows[best]["annotation_id"]))
                matched_scores.append(float(prediction["score"]))
                groups[size_group(boxes[best])]["true_positives"] += 1
                scenes[scene]["true_positives"] += 1
            else:
                false_scores.append(float(prediction["score"]))
                scenes[scene]["false_positives"] += 1
                if max(all_ious, default=0.0) >= 0.50:
                    duplicates += 1
                else:
                    background_false_positives += 1
    return {
        "matched_annotation_ids": sorted(matched_ids),
        "matched_score_median": median(matched_scores) if matched_scores else None,
        "false_positive_score_median": median(false_scores) if false_scores else None,
        "duplicate_false_positives": duplicates,
        "background_or_localization_false_positives": background_false_positives,
        "by_size": {
            name: {
                **values,
                "recall": values["true_positives"] / values["ground_truth"]
                if values["ground_truth"] else None,
            }
            for name, values in sorted(groups.items())
        },
        "by_scene": {
            name: {
                **values,
                "recall": values["true_positives"] / values["ground_truth"]
                if values["ground_truth"] else None,
                "false_positives_per_image": values["false_positives"] / values["images"],
            }
            for name, values in sorted(scenes.items())
        },
    }
