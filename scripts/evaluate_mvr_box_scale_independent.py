#!/usr/bin/env python3
"""Evaluate a fixed box-scale transform on an untouched scene-grouped split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from forestpersons import ForestPersonsDataset
from forestpersons.box_scale_calibration import scale_box_about_center
from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)


def load_split(root: Path, manifest_path: Path):
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["images"]
    ids: list[int] = []
    gt = {}
    dimensions = {}
    scenes = {}
    for row in rows:
        image_id = int(row["image_id"])
        sample = by_id[image_id]
        if sample.file_name != row["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={image_id}")
        scene = row.get("scene") or row.get("folder") or sample.file_name.split("/")[0]
        ids.append(image_id)
        gt[image_id] = annotations_to_eval_ground_truth(image_id, sample.annotations)
        dimensions[image_id] = (sample.width, sample.height)
        scenes[image_id] = scene
    return ids, gt, dimensions, scenes, manifest


def load_predictions(path: Path, image_ids: list[int]):
    result = {image_id: [] for image_id in image_ids}
    for row in json.loads(path.read_text(encoding="utf-8")):
        image_id = int(row["image_id"])
        if image_id not in result:
            continue
        x, y, width, height = map(float, row["bbox"])
        result[image_id].append(
            EvaluationPrediction(
                image_id, [x, y, x + width, y + height], float(row["score"])
            )
        )
    missing = [image_id for image_id, items in result.items() if not items]
    if missing:
        raise ValueError(f"Predictions missing for {len(missing)} images")
    return result


def corrected(predictions, dimensions, width_scale: float, height_scale: float):
    return {
        image_id: [
            EvaluationPrediction(
                image_id,
                scale_box_about_center(
                    item.box,
                    width_scale,
                    height_scale,
                    dimensions[image_id][0],
                    dimensions[image_id][1],
                ),
                item.confidence,
            )
            for item in rows
        ]
        for image_id, rows in predictions.items()
    }


def flatten(mapping, image_ids):
    return [item for image_id in image_ids for item in mapping[image_id]]


def coverage(gt, predictions, image_ids, threshold: float = 0.75):
    covered = 0
    count = 0
    for image_id in image_ids:
        for annotation in gt[image_id]:
            count += 1
            best = max(
                (box_iou(annotation.box, item.box) for item in predictions[image_id]),
                default=0.0,
            )
            covered += best >= threshold
    return {"covered": covered, "ground_truth": count, "fraction": covered / count if count else 0.0}


def metrics(gt, predictions, image_ids, confidence_threshold: float):
    coco = evaluate_coco_style(
        flatten(gt, image_ids), flatten(predictions, image_ids), image_ids
    )
    operating = evaluate_custom_metrics(
        gt, predictions, image_ids, confidence_threshold, 0.50
    )
    return {
        "AP": coco["AP"],
        "AP50": coco["AP50"],
        "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"],
        "operating_point": operating,
        "post_nms_iou75_coverage": coverage(gt, predictions, image_ids),
    }


def summary_row(scope: str, method: str, result: dict, image_count: int):
    op = result["operating_point"]
    return {
        "scope": scope,
        "method": method,
        "images": image_count,
        "ground_truth": op["overall"]["ground_truth"],
        "AP": result["AP"],
        "AP50": result["AP50"],
        "AP75": result["AP75"],
        "AR100": result["AR100"],
        "recall": op["overall"]["recall"],
        "precision": op["overall"]["precision"],
        "R20": op["by_visibility"].get("20", {}).get("recall", 0.0),
        "R40": op["by_visibility"].get("40", {}).get("recall", 0.0),
        "R70": op["by_visibility"].get("70", {}).get("recall", 0.0),
        "R100": op["by_visibility"].get("100", {}).get("recall", 0.0),
        "FP_per_image": op["false_positives_per_image"],
        "IoU75_covered": result["post_nms_iou75_coverage"]["covered"],
        "IoU75_fraction": result["post_nms_iou75_coverage"]["fraction"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width-scale", type=float, required=True)
    parser.add_argument("--height-scale", type=float, required=True)
    parser.add_argument("--confidence-threshold", type=float, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    image_ids, gt, dimensions, scenes, manifest = load_split(args.root, args.manifest)
    baseline = load_predictions(args.predictions, image_ids)
    scaled = corrected(baseline, dimensions, args.width_scale, args.height_scale)
    result = {
        "protocol": {
            "manifest": str(args.manifest.resolve()),
            "manifest_selection": manifest.get("selection", {}),
            "predictions": str(args.predictions.resolve()),
            "width_scale": args.width_scale,
            "height_scale": args.height_scale,
            "confidence_threshold": args.confidence_threshold,
            "matching_iou": 0.50,
            "transform_stage": "after canonical top-300 and NMS; scores unchanged",
            "uncertainty": (
                "No scene-cluster confidence interval: only two independent scenes. "
                "Per-scene paired results are reported without pseudo-replication."
            ),
        },
        "overall": {},
        "per_scene": {},
    }
    rows = []
    for name, predictions in (("baseline", baseline), ("corrected", scaled)):
        measured = metrics(gt, predictions, image_ids, args.confidence_threshold)
        result["overall"][name] = measured
        rows.append(summary_row("all", name, measured, len(image_ids)))
    for scene in sorted(set(scenes.values())):
        scene_ids = [image_id for image_id in image_ids if scenes[image_id] == scene]
        result["per_scene"][scene] = {}
        for name, predictions in (("baseline", baseline), ("corrected", scaled)):
            measured = metrics(gt, predictions, scene_ids, args.confidence_threshold)
            result["per_scene"][scene][name] = measured
            rows.append(summary_row(scene, name, measured, len(scene_ids)))

    (args.output_dir / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "corrected_predictions_coco.json").write_text(
        json.dumps(predictions_to_coco_results(flatten(scaled, image_ids))) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
