#!/usr/bin/env python3
"""Analyze saved matched ForestPersons predictions without new detector inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forestpersons import ForestPersonsDataset
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.occlusion_analysis import analyze_operating_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evaluation-summary", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", default="16A.7")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))["images"]
    dataset = ForestPersonsDataset(args.root, split="val")
    samples = {int(sample.image_id): sample for sample in dataset.samples}
    ground_truth = {}
    scenes = {}
    visibility_by_id = {}
    for item in manifest:
        sample = samples[int(item["image_id"])]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch: {item['file_name']}")
        scenes[int(sample.image_id)] = Path(sample.file_name).parts[0]
        rows = []
        for annotation in sample.annotations:
            metadata = annotation.get("metadata", {})
            attributes = annotation.get("attributes", metadata.get("attributes", {}))
            visibility = metadata.get("visibility_level", attributes.get("visibility_level"))
            if visibility is None:
                continue
            x, y, width, height = map(float, annotation["bbox"])
            annotation_id = int(annotation["id"])
            rows.append({"annotation_id": annotation_id, "box": [x, y, x + width, y + height]})
            visibility_by_id[annotation_id] = int(visibility)
        ground_truth[int(sample.image_id)] = rows
    summary = json.loads(args.evaluation_summary.read_text(encoding="utf-8"))
    result = {"models": {}, "paired": {}}
    for name, model in summary["models"].items():
        rows = json.loads((args.predictions_dir / f"{name}_val600_predictions_coco.json").read_text())
        predictions = {}
        for row in rows:
            x, y, width, height = map(float, row["bbox"])
            predictions.setdefault(int(row["image_id"]), []).append(
                {"box": [x, y, x + width, y + height], "score": float(row["score"])}
            )
        threshold = float(model["val600"]["locked_metrics"]["0.425"]["confidence_threshold"])
        result["models"][name] = analyze_operating_predictions(
            ground_truth, predictions, scenes, threshold
        )
        result["models"][name]["threshold"] = threshold
    baseline = set(result["models"]["baseline"]["matched_annotation_ids"])
    for name, model in result["models"].items():
        if name == "baseline":
            continue
        detected = set(model["matched_annotation_ids"])
        result["paired"][name] = {
            "recovered": len(detected - baseline),
            "lost": len(baseline - detected),
            "net": len(detected) - len(baseline),
            "recovered_by_visibility": {
                str(value): sum(visibility_by_id.get(item) == value for item in detected - baseline)
                for value in (20, 40, 70, 100)
            },
            "lost_by_visibility": {
                str(value): sum(visibility_by_id.get(item) == value for item in baseline - detected)
                for value in (20, 40, 70, 100)
            },
        }
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "phase": args.phase, "operation": "saved_prediction_error_analysis",
            "manifest": str(args.manifest.resolve()), "threshold_source": "calibration200",
        },
        job_type="evaluation",
    )
    tracker.log({"analysis": result})
    tracker.update_summary({"analysis": result})
    tracker.finish()
    result["wandb_run_id"] = tracker.run_id
    result["wandb_run_url"] = tracker.run_url
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
