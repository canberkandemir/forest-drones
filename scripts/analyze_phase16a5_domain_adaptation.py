#!/usr/bin/env python3
"""Offline diagnostics for the frozen Phase 16A.5 POP predictions.

The input prediction exports are already post-NMS and capped at 300 boxes per
image.  Consequently, this script reports *saved post-NMS candidate* coverage;
it deliberately does not label those values as raw-head proposal coverage.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from forestpersons.detection import box_iou, greedy_match


def load_ground_truth(path: Path) -> tuple[dict[int, list[dict[str, Any]]], dict[int, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = {int(row["id"]): str(row["file_name"]) for row in payload["images"]}
    ground_truth: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in payload["annotations"]:
        x, y, width, height = map(float, row["bbox"])
        if width <= 0 or height <= 0:
            continue
        ground_truth[int(row["image_id"])].append(
            {"box": [x, y, x + width, y + height], "width": width, "height": height}
        )
    return ground_truth, names


def load_predictions(path: Path) -> dict[int, list[dict[str, Any]]]:
    predictions: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        x, y, width, height = map(float, row["bbox"])
        predictions[int(row["image_id"])].append(
            {"box": [x, y, x + width, y + height], "confidence": float(row["score"])}
        )
    for image_predictions in predictions.values():
        image_predictions.sort(key=lambda item: item["confidence"], reverse=True)
    return predictions


def size_group(gt: dict[str, Any]) -> str:
    longest_side = max(float(gt["width"]), float(gt["height"]))
    if longest_side < 32:
        return "tiny_lt32px"
    if longest_side < 64:
        return "small_32_64px"
    return "large_ge64px"


def quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p25": None, "p75": None}
    return {
        "median": float(median(values)),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
    }


def analyze(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    threshold: float,
) -> dict[str, Any]:
    counts = defaultdict(int)
    by_size: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    matched_ious: list[float] = []
    candidate_best_ious: list[float] = []
    for image_id, image_gt in ground_truth.items():
        saved = predictions.get(image_id, [])
        operating = [item for item in saved if item["confidence"] >= threshold]
        for gt in image_gt:
            group = size_group(gt)
            by_size[group]["ground_truth"] += 1
            best = max((box_iou(gt["box"], pred["box"]) for pred in saved), default=0.0)
            candidate_best_ious.append(best)
            if best >= 0.50:
                by_size[group]["saved_post_nms_coverage_iou50"] += 1
            if best >= 0.75:
                by_size[group]["saved_post_nms_coverage_iou75"] += 1

        matches, matched_gt, matched_pred = greedy_match(image_gt, operating, 0.50)
        counts["predictions"] += len(operating)
        counts["true_positives"] += len(matches)
        counts["false_positives"] += len(operating) - len(matched_pred)
        counts["false_negatives"] += len(image_gt) - len(matched_gt)
        for match in matches:
            gt = image_gt[int(match["gt_index"])]
            by_size[size_group(gt)]["operating_true_positives"] += 1
            matched_ious.append(float(match["iou"]))
        for index, gt in enumerate(image_gt):
            if index not in matched_gt:
                by_size[size_group(gt)]["operating_false_negatives"] += 1

        for index, prediction in enumerate(operating):
            if index in matched_pred:
                continue
            best_iou = max((box_iou(gt["box"], prediction["box"]) for gt in image_gt), default=0.0)
            if best_iou >= 0.50:
                counts["duplicate_or_competing_fp_iou50"] += 1
            elif best_iou >= 0.10:
                counts["mislocalized_fp_iou10_50"] += 1
            else:
                counts["background_fp_iou_lt10"] += 1

    total_gt = sum(len(value) for value in ground_truth.values())
    image_count = len(ground_truth)
    for group in sorted(by_size):
        row = by_size[group]
        gt_count = row["ground_truth"]
        row["saved_post_nms_coverage_iou50_rate"] = row["saved_post_nms_coverage_iou50"] / gt_count
        row["saved_post_nms_coverage_iou75_rate"] = row["saved_post_nms_coverage_iou75"] / gt_count
        row["operating_recall"] = row["operating_true_positives"] / gt_count
    return {
        "images": image_count,
        "ground_truth": total_gt,
        "threshold": threshold,
        "operating": {
            **dict(counts),
            "recall": counts["true_positives"] / total_gt,
            "precision": counts["true_positives"] / max(1, counts["predictions"]),
            "false_positives_per_image": counts["false_positives"] / image_count,
        },
        "saved_post_nms_candidate_coverage": {
            "iou50": sum(value >= 0.50 for value in candidate_best_ious) / total_gt,
            "iou75": sum(value >= 0.75 for value in candidate_best_ious) / total_gt,
            "best_iou_distribution": quantiles(candidate_best_ious),
        },
        "matched_iou_distribution": quantiles(matched_ious),
        "by_size": {key: dict(value) for key, value in sorted(by_size.items())},
        "limitations": [
            "Predictions were exported after NMS=0.50 and top-300 selection.",
            "Raw dense-head/pre-NMS proposal coverage and direct NMS loss cannot be recovered from these files.",
            "POP has no visibility labels, so R20/R40 are unavailable rather than zero.",
        ],
    }


def flatten_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for model, payload in results["models"].items():
        operating = payload["operating"]
        rows.append({
            "model": model,
            "group": "all",
            "ground_truth": payload["ground_truth"],
            "recall": operating["recall"],
            "precision": operating["precision"],
            "fp_per_image": operating["false_positives_per_image"],
            "post_nms_coverage_iou50": payload["saved_post_nms_candidate_coverage"]["iou50"],
            "post_nms_coverage_iou75": payload["saved_post_nms_candidate_coverage"]["iou75"],
        })
        for group, values in payload["by_size"].items():
            rows.append({
                "model": model,
                "group": group,
                "ground_truth": values["ground_truth"],
                "recall": values["operating_recall"],
                "precision": "",
                "fp_per_image": "",
                "post_nms_coverage_iou50": values["saved_post_nms_coverage_iou50_rate"],
                "post_nms_coverage_iou75": values["saved_post_nms_coverage_iou75_rate"],
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--adapted-predictions", type=Path, required=True)
    parser.add_argument("--baseline-threshold", type=float, required=True)
    parser.add_argument("--adapted-threshold", type=float, required=True)
    parser.add_argument("--baseline-label", default="zero_shot")
    parser.add_argument("--adapted-label", default="adapted_train100")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    ground_truth, names = load_ground_truth(args.annotations)
    result = {
        "protocol": {
            "dataset": "Song et al. POP official test",
            "image_ids": len(names),
            "matching_iou": 0.50,
            "size_groups": "maximum GT box side: <32, 32-64, >=64 pixels",
            "candidate_stage": "saved post-NMS=0.50, top-300, confidence>=0.001",
        },
        "models": {
            args.baseline_label: analyze(
                ground_truth, load_predictions(args.baseline_predictions), args.baseline_threshold
            ),
            args.adapted_label: analyze(
                ground_truth, load_predictions(args.adapted_predictions), args.adapted_threshold
            ),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = flatten_rows(result)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
