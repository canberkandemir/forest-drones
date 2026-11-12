#!/usr/bin/env python3
"""Summarize paired GT recovery for a completed MVR sampling experiment."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from forestpersons import ForestPersonsDataset


def iou(a: list[float], b: list[float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = (float(value) for value in box)
    return [x, y, x + w, y + h]


def matched(
    annotations: list[dict[str, Any]], predictions: list[dict[str, Any]], threshold: float
) -> dict[int, dict[str, float]]:
    unmatched = set(range(len(annotations)))
    output = {}
    for prediction in sorted(predictions, key=lambda row: row["score"], reverse=True):
        if prediction["score"] < threshold:
            continue
        box = xywh_to_xyxy(prediction["bbox"])
        best = max(
            unmatched,
            key=lambda index: iou(box, xywh_to_xyxy(annotations[index]["bbox"])),
            default=None,
        )
        overlap = iou(box, xywh_to_xyxy(annotations[best]["bbox"])) if best is not None else 0.0
        if best is not None and overlap >= 0.50:
            unmatched.remove(best)
            output[int(annotations[best]["id"])] = {
                "confidence": float(prediction["score"]), "iou": overlap,
            }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.results_dir / "summary.json").read_text())
    dataset = ForestPersonsDataset(args.root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    items = json.loads(args.manifest.read_text())["images"]
    names = tuple(summary["models"])
    if "baseline" not in names or len(names) < 2:
        raise ValueError("summary.json must contain baseline and at least one comparison model")
    comparison_names = tuple(name for name in names if name != "baseline")
    predictions = {}
    for name in names:
        rows = json.loads(
            (args.results_dir / f"{name}_holdout1200_predictions_coco.json").read_text()
        )
        grouped = {int(item["image_id"]): [] for item in items}
        for row in rows:
            grouped[int(row["image_id"])].append(row)
        predictions[name] = grouped
    thresholds = {
        name: float(summary["models"][name]["calibration200"]["locked_metrics"]["0.425"]["confidence_threshold"])
        for name in names
    }
    rows = []
    counts = {name: Counter() for name in comparison_names}
    for item in items:
        image_id = int(item["image_id"])
        sample = by_id[image_id]
        detections = {
            name: matched(sample.annotations, predictions[name][image_id], thresholds[name])
            for name in names
        }
        for annotation in sample.annotations:
            annotation_id = int(annotation["id"])
            visibility = int(annotation["metadata"]["visibility_level"])
            row = {
                "image_id": image_id, "file_name": sample.file_name,
                "annotation_id": annotation_id, "visibility": visibility,
            }
            for name in names:
                found = detections[name].get(annotation_id)
                row[f"{name}_detected"] = found is not None
                row[f"{name}_confidence"] = found["confidence"] if found else None
                row[f"{name}_iou"] = found["iou"] if found else None
            for name in comparison_names:
                baseline_found = bool(row["baseline_detected"])
                model_found = bool(row[f"{name}_detected"])
                outcome = "both" if baseline_found and model_found else (
                    f"{name}_only" if model_found else (
                        "baseline_only" if baseline_found else "neither"
                    )
                )
                row[f"{name}_vs_baseline"] = outcome
                counts[name][f"{outcome}_v{visibility}"] += 1
            rows.append(row)
    with (args.results_dir / "paired_per_gt.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    payload = {
        "thresholds_locked_from_calibration200": thresholds,
        "counts_by_visibility": {name: dict(value) for name, value in counts.items()},
        "examples": {
            name: [
                row for row in rows
                if row[f"{name}_vs_baseline"] in (f"{name}_only", "baseline_only")
            ][:20]
            for name in comparison_names
        },
    }
    (args.results_dir / "paired_analysis.json").write_text(json.dumps(payload, indent=2) + "\n")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for name in names:
        locked = summary["models"][name]["holdout1200"]["locked_metrics"]
        points = sorted(
            (
                float(metric["false_positives_per_image"]),
                float(metric["overall"]["recall"]),
                float(metric["by_visibility"].get("20", {}).get("recall", 0.0)),
            )
            for metric in locked.values()
        )
        axes[0].plot([p[0] for p in points], [p[1] for p in points], marker="o", label=name)
        axes[1].plot([p[0] for p in points], [p[2] for p in points], marker="o", label=name)
    for axis, title, ylabel in (
        (axes[0], "Overall recall", "Recall @ IoU 0.50"),
        (axes[1], "Visibility-20 recall", "R20 @ IoU 0.50"),
    ):
        axis.axvline(0.425, color="black", linestyle="--", linewidth=1, label="budget 0.425")
        axis.set_title(title); axis.set_xlabel("False positives / image"); axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25); axis.legend(fontsize=8)
    figure.savefig(args.results_dir / "locked_recall_vs_fp.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
