#!/usr/bin/env python3
"""Offline localization and confidence diagnostics for Phase 14 RT-DETR."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou, greedy_match, xywh_to_xyxy


def average_ranks(values: list[float]) -> np.ndarray:
    values_array = np.asarray(values, dtype=np.float64)
    order = np.argsort(values_array, kind="mergesort")
    ranks = np.empty(len(values_array), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values_array[order[end]] == values_array[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman(values_a: list[float], values_b: list[float]) -> float | None:
    if len(values_a) < 2 or len(values_a) != len(values_b):
        return None
    rank_a, rank_b = average_ranks(values_a), average_ranks(values_b)
    if float(np.std(rank_a)) == 0.0 or float(np.std(rank_b)) == 0.0:
        return None
    return float(np.corrcoef(rank_a, rank_b)[0, 1])


def coverage(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    best_ious: list[float] = []
    by_visibility: dict[int, list[float]] = defaultdict(list)
    for image_id, targets in ground_truth.items():
        candidates = predictions.get(image_id, [])
        for target in targets:
            best = max((box_iou(target["box"], item["box"]) for item in candidates), default=0.0)
            best_ious.append(best)
            by_visibility[int(target["visibility_level"])].append(best)
    return {
        "ground_truth": len(best_ious),
        "iou50_count": sum(value >= 0.50 for value in best_ious),
        "iou50_fraction": float(np.mean(np.asarray(best_ious) >= 0.50)),
        "iou75_count": sum(value >= 0.75 for value in best_ious),
        "iou75_fraction": float(np.mean(np.asarray(best_ious) >= 0.75)),
        "mean_best_iou": float(np.mean(best_ious)),
        "median_best_iou": float(np.median(best_ious)),
        "by_visibility": {
            str(visibility): {
                "ground_truth": len(values),
                "iou50_fraction": float(np.mean(np.asarray(values) >= 0.50)),
                "iou75_fraction": float(np.mean(np.asarray(values) >= 0.75)),
                "mean_best_iou": float(np.mean(values)),
            }
            for visibility, values in sorted(by_visibility.items())
        },
    }


def operating_diagnostics(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    threshold: float,
) -> dict[str, Any]:
    scores: list[float] = []
    best_ious: list[float] = []
    matched_ious: list[float] = []
    center_errors: list[float] = []
    width_ratios: list[float] = []
    height_ratios: list[float] = []
    duplicates = localization = background = 0
    total_predictions = 0
    for image_id, targets in ground_truth.items():
        candidates = [item for item in predictions.get(image_id, []) if item["score"] >= threshold]
        candidates.sort(key=lambda item: item["score"], reverse=True)
        total_predictions += len(candidates)
        for candidate in candidates:
            scores.append(float(candidate["score"]))
            best_ious.append(
                max((box_iou(candidate["box"], target["box"]) for target in targets), default=0.0)
            )
        matches, _, matched_predictions = greedy_match(targets, candidates, 0.50)
        for match in matches:
            target = targets[match["gt_index"]]["box"]
            candidate = candidates[match["prediction_index"]]["box"]
            matched_ious.append(float(match["iou"]))
            target_w, target_h = target[2] - target[0], target[3] - target[1]
            pred_w, pred_h = candidate[2] - candidate[0], candidate[3] - candidate[1]
            target_cx, target_cy = (target[0] + target[2]) / 2, (target[1] + target[3]) / 2
            pred_cx, pred_cy = (candidate[0] + candidate[2]) / 2, (candidate[1] + candidate[3]) / 2
            center_errors.append(float(np.hypot(pred_cx - target_cx, pred_cy - target_cy)))
            width_ratios.append(pred_w / target_w)
            height_ratios.append(pred_h / target_h)
        for index, best_iou in enumerate(best_ious[-len(candidates):] if candidates else []):
            if index in matched_predictions:
                continue
            if best_iou >= 0.50:
                duplicates += 1
            elif best_iou >= 0.10:
                localization += 1
            else:
                background += 1
    return {
        "threshold": threshold,
        "predictions": total_predictions,
        "matched_predictions": len(matched_ious),
        "duplicate_false_positives": duplicates,
        "localization_false_positives_iou_010_to_049": localization,
        "background_false_positives_iou_below_010": background,
        "score_iou_spearman": spearman(scores, best_ious),
        "matched_iou_mean": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "matched_iou_median": float(np.median(matched_ious)) if matched_ious else 0.0,
        "center_error_pixels_median": float(np.median(center_errors)) if center_errors else 0.0,
        "predicted_to_gt_width_ratio_median": float(np.median(width_ratios)) if width_ratios else 0.0,
        "predicted_to_gt_height_ratio_median": float(np.median(height_ratios)) if height_ratios else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    dataset = ForestPersonsDataset(args.root, split="val")
    by_file = {sample.file_name: sample for sample in dataset.samples}
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))["images"]
    samples = [by_file[str(item["file_name"])] for item in manifest]
    ground_truth = {
        int(sample.image_id): [
            {
                "box": xywh_to_xyxy(annotation["bbox"]),
                "visibility_level": int(annotation["metadata"]["visibility_level"]),
            }
            for annotation in sample.annotations
            if annotation.get("metadata", {}).get("visibility_level") in {20, 40, 70, 100}
        ]
        for sample in samples
    }
    predictions: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in json.loads(args.predictions.read_text(encoding="utf-8")):
        predictions[int(item["image_id"])].append(
            {"box": xywh_to_xyxy(item["bbox"]), "score": float(item["score"])}
        )
    threshold = float(json.loads(args.metrics.read_text(encoding="utf-8"))["confidence_threshold"])
    selected = {
        image_id: [item for item in values if item["score"] >= threshold]
        for image_id, values in predictions.items()
    }
    result = {
        "scope": "saved native RT-DETR top-300 query outputs at confidence >=0.001; no conventional NMS",
        "pre_threshold_coverage": coverage(ground_truth, predictions),
        "operating_threshold_coverage": coverage(ground_truth, selected),
        "operating_diagnostics": operating_diagnostics(ground_truth, predictions, threshold),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
