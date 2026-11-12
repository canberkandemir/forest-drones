#!/usr/bin/env python3
"""Consolidate saved detector predictions on one ForestPersons manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_custom_metrics,
)


def parse_named(values: list[str], cast=str):
    result = {}
    for value in values:
        name, separator, raw = value.partition("=")
        if not separator or not name or name in result:
            raise ValueError("Expected unique NAME=VALUE arguments")
        result[name] = cast(raw)
    return result


def load_split(root: Path, manifest_path: Path):
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    image_ids, gt, samples = [], {}, {}
    for row in manifest["images"]:
        image_id = int(row["image_id"])
        sample = by_id[image_id]
        if sample.file_name != row["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={image_id}")
        image_ids.append(image_id)
        samples[image_id] = sample
        gt[image_id] = annotations_to_eval_ground_truth(image_id, sample.annotations)
    return image_ids, gt, samples, manifest


def load_predictions(path: Path, image_ids: list[int]):
    result = {image_id: [] for image_id in image_ids}
    for row in json.loads(path.read_text(encoding="utf-8")):
        image_id = int(row["image_id"])
        if image_id not in result:
            continue
        x, y, width, height = map(float, row["bbox"])
        result[image_id].append(
            EvaluationPrediction(
                image_id=image_id,
                box=[x, y, x + width, y + height],
                confidence=float(row["score"]),
            )
        )
    missing = [image_id for image_id, rows in result.items() if not rows]
    if missing:
        raise ValueError(f"No saved predictions for {len(missing)} manifest images")
    return result


def flatten(mapping, image_ids):
    return [item for image_id in image_ids for item in mapping[image_id]]


def matched_gt(gt, predictions, image_ids, threshold: float):
    matched = set()
    for image_id in image_ids:
        unmatched = set(range(len(gt[image_id])))
        ranked = sorted(
            (item for item in predictions[image_id] if item.confidence >= threshold),
            key=lambda item: item.confidence,
            reverse=True,
        )
        for prediction in ranked:
            best = max(
                unmatched,
                key=lambda index: box_iou(prediction.box, gt[image_id][index].box),
                default=None,
            )
            if best is not None and box_iou(prediction.box, gt[image_id][best].box) >= 0.50:
                annotation = gt[image_id][best]
                unmatched.remove(best)
                matched.add((image_id, int(annotation.annotation_id)))
    return matched


def iou75_coverage(gt, predictions, image_ids):
    covered = set()
    for image_id in image_ids:
        for annotation in gt[image_id]:
            if max(
                (box_iou(annotation.box, item.box) for item in predictions[image_id]),
                default=0.0,
            ) >= 0.75:
                covered.add((image_id, int(annotation.annotation_id)))
    return covered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="NAME=PREDICTIONS_JSON")
    parser.add_argument("--threshold", action="append", required=True, help="NAME=FLOAT")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    models = parse_named(args.model, Path)
    thresholds = parse_named(args.threshold, float)
    if models.keys() != thresholds.keys():
        raise ValueError("Model and threshold names must match exactly")
    args.output_dir.mkdir(parents=True)

    image_ids, gt, samples, manifest = load_split(args.root, args.manifest)
    all_gt = flatten(gt, image_ids)
    summary = {
        "protocol": {
            "manifest": str(args.manifest.resolve()),
            "images": len(image_ids),
            "ground_truth": len(all_gt),
            "matching_iou": 0.50,
            "AP": "COCO IoU 0.50:0.95",
            "AR": "COCO maxDets=100",
            "thresholds": thresholds,
            "threshold_selection": "fixed calibration-only operating points; no holdout tuning",
            "candidate_coverage": "best saved post-NMS candidate IoU; candidate floors/top-k differ by detector",
            "manifest_selection": manifest.get("selection", {}),
        },
        "models": {},
        "paired": {},
    }
    prediction_maps, detected_maps, coverage_maps = {}, {}, {}
    metric_rows = []
    for name, path in models.items():
        predictions = load_predictions(path, image_ids)
        prediction_maps[name] = predictions
        coco = evaluate_coco_style(all_gt, flatten(predictions, image_ids), image_ids)
        operating = evaluate_custom_metrics(
            gt, predictions, image_ids, thresholds[name], 0.50
        )
        detected = matched_gt(gt, predictions, image_ids, thresholds[name])
        coverage = iou75_coverage(gt, predictions, image_ids)
        detected_maps[name], coverage_maps[name] = detected, coverage
        item = {
            "prediction_file": str(path.resolve()),
            "saved_predictions": sum(len(rows) for rows in predictions.values()),
            "minimum_saved_score": min(
                row.confidence for rows in predictions.values() for row in rows
            ),
            "AP": coco["AP"],
            "AP50": coco["AP50"],
            "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"],
            "operating_point": operating,
            "IoU75_coverage": {
                "covered": len(coverage),
                "ground_truth": len(all_gt),
                "fraction": len(coverage) / len(all_gt),
            },
        }
        summary["models"][name] = item
        op = operating
        metric_rows.append({
            "model": name,
            "threshold": thresholds[name],
            "AP": item["AP"], "AP50": item["AP50"], "AP75": item["AP75"],
            "AR100": item["AR100"],
            "TP": op["overall"]["true_positives"],
            "FP": op["overall"]["false_positives"],
            "FN": op["overall"]["false_negatives"],
            "recall": op["overall"]["recall"],
            "precision": op["overall"]["precision"],
            "R20": op["by_visibility"]["20"]["recall"],
            "R40": op["by_visibility"]["40"]["recall"],
            "R70": op["by_visibility"]["70"]["recall"],
            "R100": op["by_visibility"]["100"]["recall"],
            "FP_per_image": op["false_positives_per_image"],
            "FP_budget_satisfied": op["false_positives_per_image"] <= 0.425,
            "IoU75_covered": len(coverage),
            "IoU75_fraction": len(coverage) / len(all_gt),
        })

    names = list(models)
    all_keys = {
        (int(annotation.image_id), int(annotation.annotation_id))
        for annotation in all_gt
    }
    for first_index, first in enumerate(names):
        for second in names[first_index + 1:]:
            first_set, second_set = detected_maps[first], detected_maps[second]
            summary["paired"][f"{first}_vs_{second}"] = {
                "both": len(first_set & second_set),
                f"{first}_only": len(first_set - second_set),
                f"{second}_only": len(second_set - first_set),
                "neither": len(all_keys - first_set - second_set),
            }

    per_gt_rows = []
    for annotation in all_gt:
        key = (int(annotation.image_id), int(annotation.annotation_id))
        row = {
            "image_id": annotation.image_id,
            "annotation_id": annotation.annotation_id,
            "file_name": samples[int(annotation.image_id)].file_name,
            "visibility": annotation.visibility_level,
        }
        for name in names:
            predictions = prediction_maps[name][int(annotation.image_id)]
            row[f"{name}_detected"] = key in detected_maps[name]
            row[f"{name}_best_saved_iou"] = max(
                (box_iou(annotation.box, item.box) for item in predictions), default=0.0
            )
        per_gt_rows.append(row)

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader(); writer.writerows(metric_rows)
    with (args.output_dir / "per_gt.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_gt_rows[0]))
        writer.writeheader(); writer.writerows(per_gt_rows)
    print(json.dumps({"models": summary["models"], "paired": summary["paired"]}, indent=2))


if __name__ == "__main__":
    main()
