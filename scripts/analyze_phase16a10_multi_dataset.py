#!/usr/bin/env python3
"""Offline Phase 16A.10 diagnostics from preserved POP prediction exports.

The exports are post-NMS and top-300 capped.  The script therefore reports
saved-candidate coverage, never raw-head/pre-NMS proposal coverage.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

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
            {
                "annotation_id": int(row["id"]),
                "box": [x, y, x + width, y + height],
                "width": width,
                "height": height,
            }
        )
    return ground_truth, names


def load_predictions(path: Path) -> dict[int, list[dict[str, Any]]]:
    predictions: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        x, y, width, height = map(float, row["bbox"])
        predictions[int(row["image_id"])].append(
            {"box": [x, y, x + width, y + height], "confidence": float(row["score"])}
        )
    for rows in predictions.values():
        rows.sort(key=lambda item: item["confidence"], reverse=True)
    return predictions


def size_group(gt: dict[str, Any]) -> str:
    longest = max(float(gt["width"]), float(gt["height"]))
    if longest < 32:
        return "tiny_lt32px"
    if longest < 64:
        return "small_32_64px"
    return "large_ge64px"


def analyze_model(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    threshold: float,
) -> tuple[dict[str, Any], set[int]]:
    counts: dict[str, int] = defaultdict(int)
    size_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    matched_ids: set[int] = set()
    for image_id, image_gt in ground_truth.items():
        saved = predictions.get(image_id, [])
        operating = [row for row in saved if row["confidence"] >= threshold]
        for gt in image_gt:
            group = size_group(gt)
            size_counts[group]["ground_truth"] += 1
            best = max((box_iou(gt["box"], pred["box"]) for pred in saved), default=0.0)
            if best >= 0.50:
                size_counts[group]["saved_post_nms_iou50"] += 1
            if best >= 0.75:
                size_counts[group]["saved_post_nms_iou75"] += 1

        matches, matched_gt, matched_pred = greedy_match(image_gt, operating, 0.50)
        counts["predictions"] += len(operating)
        counts["true_positives"] += len(matches)
        counts["false_positives"] += len(operating) - len(matched_pred)
        counts["false_negatives"] += len(image_gt) - len(matched_gt)
        for match in matches:
            gt = image_gt[int(match["gt_index"])]
            matched_ids.add(int(gt["annotation_id"]))
            size_counts[size_group(gt)]["true_positives"] += 1

    total_gt = sum(len(rows) for rows in ground_truth.values())
    images = len(ground_truth)
    by_size: dict[str, Any] = {}
    for group, row in sorted(size_counts.items()):
        denominator = row["ground_truth"]
        by_size[group] = {
            **dict(row),
            "recall": row["true_positives"] / denominator,
            "saved_post_nms_iou50_rate": row["saved_post_nms_iou50"] / denominator,
            "saved_post_nms_iou75_rate": row["saved_post_nms_iou75"] / denominator,
        }
    return (
        {
            "threshold": threshold,
            "images": images,
            "ground_truth": total_gt,
            "predictions": counts["predictions"],
            "true_positives": counts["true_positives"],
            "false_positives": counts["false_positives"],
            "false_negatives": counts["false_negatives"],
            "recall": counts["true_positives"] / total_gt,
            "precision": counts["true_positives"] / max(1, counts["predictions"]),
            "false_positives_per_image": counts["false_positives"] / images,
            "saved_post_nms_iou50_coverage": sum(
                row["saved_post_nms_iou50"] for row in size_counts.values()
            ) / total_gt,
            "saved_post_nms_iou75_coverage": sum(
                row["saved_post_nms_iou75"] for row in size_counts.values()
            ) / total_gt,
            "by_size": by_size,
        },
        matched_ids,
    )


def draw_gallery(
    output: Path,
    image_root: Path,
    names: dict[int, str],
    ground_truth: dict[int, list[dict[str, Any]]],
    models: dict[str, tuple[dict[int, list[dict[str, Any]]], float]],
    annotation_sets: dict[str, set[int]],
) -> list[dict[str, Any]]:
    output.mkdir(parents=True, exist_ok=True)
    ann_to_image = {
        int(gt["annotation_id"]): image_id
        for image_id, rows in ground_truth.items()
        for gt in rows
    }
    categories = {
        "b200_mixed_recovered_vs_b100": annotation_sets["mixed_b200"] - annotation_sets["mixed_b100"],
        "b200_mixed_lost_vs_b100": annotation_sets["mixed_b100"] - annotation_sets["mixed_b200"],
        "b200_target_only_not_mixed": annotation_sets["target_b200"] - annotation_sets["mixed_b200"],
    }
    manifest: list[dict[str, Any]] = []
    for category, annotation_ids in categories.items():
        selected_images: list[int] = []
        for annotation_id in sorted(annotation_ids):
            image_id = ann_to_image[annotation_id]
            if image_id not in selected_images:
                selected_images.append(image_id)
            if len(selected_images) == 3:
                break
        for image_id in selected_images:
            source = image_root / names[image_id]
            if not source.is_file():
                continue
            image = Image.open(source).convert("RGB")
            draw = ImageDraw.Draw(image)
            for gt in ground_truth[image_id]:
                draw.rectangle(gt["box"], outline="lime", width=3)
            colors = {"mixed_b100": "cyan", "target_b200": "yellow", "mixed_b200": "red"}
            for label, (predictions, threshold) in models.items():
                for pred in predictions.get(image_id, []):
                    if pred["confidence"] < threshold:
                        continue
                    draw.rectangle(pred["box"], outline=colors[label], width=2)
            draw.text((8, 8), "GT=green B100=cyan targetB200=yellow mixedB200=red", fill="white")
            destination = output / f"{category}_{image_id}.jpg"
            image.save(destination, quality=92)
            manifest.append(
                {"category": category, "image_id": image_id, "file_name": names[image_id], "path": str(destination)}
            )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mixed-b100", type=Path, required=True)
    parser.add_argument("--target-b200", type=Path, required=True)
    parser.add_argument("--mixed-b200", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    ground_truth, names = load_ground_truth(args.annotations)
    definitions = {
        "mixed_b100": (load_predictions(args.mixed_b100), 0.52),
        "target_b200": (load_predictions(args.target_b200), 0.50),
        "mixed_b200": (load_predictions(args.mixed_b200), 0.49),
    }
    results: dict[str, Any] = {}
    matched: dict[str, set[int]] = {}
    for label, (predictions, threshold) in definitions.items():
        results[label], matched[label] = analyze_model(ground_truth, predictions, threshold)

    comparisons: dict[str, Any] = {}
    for reference, candidate in (("mixed_b100", "mixed_b200"), ("target_b200", "mixed_b200")):
        comparisons[f"{candidate}_vs_{reference}"] = {
            "recovered_gt": len(matched[candidate] - matched[reference]),
            "lost_gt": len(matched[reference] - matched[candidate]),
            "shared_gt": len(matched[candidate] & matched[reference]),
            "net_gt": len(matched[candidate]) - len(matched[reference]),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gallery = draw_gallery(
        args.output_dir / "visualizations",
        args.image_root,
        names,
        ground_truth,
        definitions,
        matched,
    )
    payload = {
        "protocol": {
            "dataset": "Song et al. POP official protected test900",
            "matching_iou": 0.50,
            "candidate_stage": "saved post-NMS=0.50, top-300, confidence floor 0.001",
            "raw_candidate_coverage_available": False,
            "visibility_available": False,
            "limitation": "Raw/pre-NMS NMS-loss analysis and R20/R40 are unavailable from preserved POP artifacts.",
        },
        "models": results,
        "paired_detection_changes": comparisons,
        "gallery": gallery,
    }
    (args.output_dir / "diagnostics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    rows = []
    for model, result in results.items():
        rows.append({"model": model, "size_group": "all", **{key: result[key] for key in (
            "ground_truth", "recall", "precision", "false_positives_per_image",
            "saved_post_nms_iou50_coverage", "saved_post_nms_iou75_coverage")}})
        for group, values in result["by_size"].items():
            rows.append({
                "model": model,
                "size_group": group,
                "ground_truth": values["ground_truth"],
                "recall": values["recall"],
                "precision": "",
                "false_positives_per_image": "",
                "saved_post_nms_iou50_coverage": values["saved_post_nms_iou50_rate"],
                "saved_post_nms_iou75_coverage": values["saved_post_nms_iou75_rate"],
            })
    with (args.output_dir / "diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
