"""Calibrate a global FCOS box scale on calibration200 and lock it on holdout1200."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from forestpersons import ForestPersonsDataset
from forestpersons.box_scale_calibration import estimate_median_scale, scale_box_about_center
from forestpersons.evaluation import (
    EvaluationPrediction, annotations_to_eval_ground_truth, evaluate_coco_style,
    evaluate_confidence_sweep, evaluate_custom_metrics, predictions_to_coco_results,
)

THRESHOLDS = (0.001, 0.005) + tuple(value / 100 for value in range(1, 101))


def load_split(root: Path, manifest_path: Path):
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    manifest = json.loads(manifest_path.read_text())["images"]
    samples = [by_id[int(item["image_id"])] for item in manifest]
    for item, sample in zip(manifest, samples):
        if item["file_name"] != sample.file_name:
            raise ValueError(f"manifest mismatch: {item['image_id']}")
    ids = [int(sample.image_id) for sample in samples]
    gt = {image_id: annotations_to_eval_ground_truth(image_id, by_id[image_id].annotations) for image_id in ids}
    dimensions = {image_id: (by_id[image_id].width, by_id[image_id].height) for image_id in ids}
    return ids, gt, dimensions


def load_predictions(path: Path, image_ids: list[int]):
    result = {image_id: [] for image_id in image_ids}
    for row in json.loads(path.read_text()):
        image_id = int(row["image_id"])
        if image_id not in result:
            continue
        x, y, width, height = map(float, row["bbox"])
        result[image_id].append(EvaluationPrediction(image_id, [x, y, x + width, y + height], float(row["score"])))
    return result


def corrected(predictions, dimensions, width_scale, height_scale):
    started = time.perf_counter()
    result = {}
    for image_id, rows in predictions.items():
        width, height = dimensions[image_id]
        result[image_id] = [
            EvaluationPrediction(
                image_id,
                scale_box_about_center(row.box, width_scale, height_scale, width, height),
                row.confidence,
            ) for row in rows
        ]
    return result, time.perf_counter() - started


def flatten(mapping, image_ids):
    return [row for image_id in image_ids for row in mapping[image_id]]


def metrics(gt, predictions, image_ids, threshold=None):
    coco = evaluate_coco_style(flatten(gt, image_ids), flatten(predictions, image_ids), image_ids)
    if threshold is None:
        sweep = evaluate_confidence_sweep(gt, predictions, image_ids, THRESHOLDS, 0.50, (0.425,))
        custom = sweep["matched_false_positive_budgets"]["0.425"]
    else:
        custom = evaluate_custom_metrics(gt, predictions, image_ids, threshold, 0.50)
    return {
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"], "operating_point": custom,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--calibration-predictions", type=Path, required=True)
    parser.add_argument("--holdout-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    cal_ids, cal_gt, cal_dims = load_split(args.root, args.calibration_manifest)
    hold_ids, hold_gt, hold_dims = load_split(args.root, args.holdout_manifest)
    if set(cal_ids) & set(hold_ids):
        raise ValueError("calibration/holdout overlap")
    cal_base = load_predictions(args.calibration_predictions, cal_ids)
    scale = estimate_median_scale(cal_gt, cal_base)
    cal_corrected, cal_seconds = corrected(cal_base, cal_dims, scale["width_scale"], scale["height_scale"])
    cal_base_metrics = metrics(cal_gt, cal_base, cal_ids)
    cal_corrected_metrics = metrics(cal_gt, cal_corrected, cal_ids)
    base_op = cal_base_metrics["operating_point"]
    candidate_op = cal_corrected_metrics["operating_point"]
    gate = (
        candidate_op["false_positives_per_image"] <= 0.425
        and cal_corrected_metrics["AP"] >= cal_base_metrics["AP"] - 0.005
        and (
            cal_corrected_metrics["AP75"] > cal_base_metrics["AP75"]
            or candidate_op["by_visibility"]["20"]["recall"] > base_op["by_visibility"]["20"]["recall"]
            or candidate_op["by_visibility"]["40"]["recall"] > base_op["by_visibility"]["40"]["recall"]
        )
    )
    summary = {
        "protocol": {"calibration": "calibration200 only", "holdout": "holdout1200 once if calibration gate passes", "transform": "global median GT/pred width and height ratio from greedy IoU>=0.50 matches; center preserving; clamp [0.8,1.25]; applied after canonical NMS", "FP_budget": 0.425},
        "scale": scale, "calibration_gate_passed": gate,
        "calibration200": {"baseline": cal_base_metrics, "corrected": cal_corrected_metrics, "correction_seconds": cal_seconds},
    }
    if gate:
        hold_base = load_predictions(args.holdout_predictions, hold_ids)
        hold_corrected, hold_seconds = corrected(hold_base, hold_dims, scale["width_scale"], scale["height_scale"])
        baseline_threshold = float(base_op["confidence_threshold"])
        candidate_threshold = float(candidate_op["confidence_threshold"])
        summary["holdout1200"] = {
            "baseline": metrics(hold_gt, hold_base, hold_ids, baseline_threshold),
            "corrected": metrics(hold_gt, hold_corrected, hold_ids, candidate_threshold),
            "correction_seconds": hold_seconds,
        }
        (args.output_dir / "corrected_holdout1200_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(flatten(hold_corrected, hold_ids))) + "\n"
        )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    rows = []
    for split in ("calibration200", "holdout1200"):
        if split not in summary:
            continue
        for name in ("baseline", "corrected"):
            item = summary[split][name]; op = item["operating_point"]
            rows.append({"split": split, "method": name, "AP": item["AP"], "AP50": item["AP50"], "AP75": item["AP75"], "AR100": item["AR100"], "threshold": op["confidence_threshold"], "recall": op["overall"]["recall"], "precision": op["overall"]["precision"], "R20": op["by_visibility"]["20"]["recall"], "R40": op["by_visibility"]["40"]["recall"], "R70": op["by_visibility"]["70"]["recall"], "R100": op["by_visibility"]["100"]["recall"], "FP_per_image": op["false_positives_per_image"]})
    with (args.output_dir / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
