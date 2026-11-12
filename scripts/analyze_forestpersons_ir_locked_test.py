#!/usr/bin/env python3
"""Report fixed-threshold ForestPersonsIR test metrics by untouched sequence."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_custom_metrics,
)
from scripts.evaluate_forestpersons_ir_zero_shot import add_recall_intervals, pose_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    coco = json.loads((args.dataset_root / "annotations" / "test.json").read_text())
    raw_predictions = json.loads(args.predictions.read_text())
    image_by_id = {int(image["id"]): image for image in coco["images"]}
    gt_by_image: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    predictions_by_image: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for annotation in coco["annotations"]:
        x, y, width, height = map(float, annotation["bbox"])
        image_id = int(annotation["image_id"])
        gt_by_image[image_id].append(EvaluationGroundTruth(
            image_id=image_id, annotation_id=int(annotation["id"]),
            box=[x, y, x + width, y + height],
            visibility_level=int(annotation["visibility_level"]), pose=str(annotation["pose"]),
        ))
    for prediction in raw_predictions:
        x, y, width, height = map(float, prediction["bbox"])
        image_id = int(prediction["image_id"])
        predictions_by_image[image_id].append(EvaluationPrediction(
            image_id=image_id, box=[x, y, x + width, y + height],
            confidence=float(prediction["score"]),
        ))

    image_ids_by_sequence: dict[str, list[int]] = defaultdict(list)
    for image_id, image in image_by_id.items():
        image_ids_by_sequence[str(image["sequence_id"])].append(image_id)
    results = {}
    for sequence, image_ids in sorted(image_ids_by_sequence.items()):
        image_ids.sort()
        sequence_gt = {image_id: gt_by_image[image_id] for image_id in image_ids}
        sequence_predictions = {image_id: predictions_by_image[image_id] for image_id in image_ids}
        flat_gt = [item for image_id in image_ids for item in sequence_gt[image_id]]
        flat_predictions = [item for image_id in image_ids for item in sequence_predictions[image_id]]
        coco_metrics = evaluate_coco_style(flat_gt, flat_predictions, image_ids)
        operating = evaluate_custom_metrics(
            sequence_gt, sequence_predictions, image_ids, args.threshold, 0.50,
        )
        add_recall_intervals(operating)
        results[sequence] = {
            "images": len(image_ids), "ground_truth": len(flat_gt),
            "AP": coco_metrics["AP"], "AP50": coco_metrics["AP50"],
            "AP75": coco_metrics["AP75"], "AR100": coco_metrics["AR_by_max_dets"]["100"],
            "locked_operating_point": operating,
            "recall_by_pose": pose_metrics(sequence_gt, sequence_predictions, args.threshold),
        }
    payload = {
        "status": "completed_read_only_locked_test_sequence_analysis",
        "threshold": args.threshold,
        "selection_or_tuning": "none",
        "results_by_sequence": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
