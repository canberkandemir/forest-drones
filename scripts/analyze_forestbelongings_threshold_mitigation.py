#!/usr/bin/env python3
"""Threshold sensitivity without selecting on ForestBelongings evaluation data."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from forestpersons import ForestPersonsDataset  # noqa: E402
from forestpersons.evaluation import (  # noqa: E402
    EvaluationPrediction, annotations_to_eval_ground_truth, evaluate_custom_metrics,
)
from forestpersons.experiment_tracking import (  # noqa: E402
    ExperimentTracker, add_wandb_arguments, wandb_config_from_args,
)


def parse_thresholds(value: str) -> list[float]:
    thresholds = [float(item) for item in value.split(",")]
    if thresholds != sorted(set(thresholds)) or not all(0 <= item <= 1 for item in thresholds):
        raise ValueError("thresholds must be unique, sorted, and within [0,1]")
    return thresholds


def load_forestpersons(
    root: Path, manifest_path: Path, prediction_path: Path
) -> tuple[dict[int, list], dict[int, list[EvaluationPrediction]], list[int]]:
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    manifest = json.loads(manifest_path.read_text())["images"]
    image_ids = [int(row["image_id"]) for row in manifest]
    ground_truth = {
        image_id: annotations_to_eval_ground_truth(image_id, by_id[image_id].annotations)
        for image_id in image_ids
    }
    predictions: defaultdict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in json.loads(prediction_path.read_text()):
        image_id = int(row["image_id"])
        if image_id not in ground_truth:
            continue
        x, y, width, height = map(float, row["bbox"])
        predictions[image_id].append(EvaluationPrediction(
            image_id=image_id, box=[x, y, x + width, y + height],
            confidence=float(row["score"]),
        ))
    return ground_truth, predictions, image_ids


def load_attributions(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["score"] = float(row["score"])
        row["box"] = ast.literal_eval(row["box"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--attributions", type=Path, required=True)
    parser.add_argument("--forest-root", type=Path, required=True)
    parser.add_argument("--forest-manifest", type=Path, required=True)
    parser.add_argument("--forest-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 10B saved-prediction evaluation requires online W&B")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    thresholds = parse_thresholds(args.thresholds)
    attribution_rows = load_attributions(args.attributions)
    gt, forest_predictions, image_ids = load_forestpersons(
        args.forest_root, args.forest_manifest, args.forest_predictions
    )
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "protocol": "phase10b_threshold_sensitivity_v1",
            "model": args.model_name, "thresholds": thresholds,
            "selection_rule": "diagnostic-only; no threshold selected on ForestBelongings",
            "forestpersons_split": "val600 development",
        },
        job_type="evaluation",
    )
    try:
        results = []
        for threshold in thresholds:
            selected = [row for row in attribution_rows if row["score"] >= threshold]
            outcomes = Counter(row["outcome"] for row in selected)
            categories = Counter(
                row.get("belonging_category") or ""
                for row in selected if row["outcome"] == "belonging_overlap_requires_review"
            )
            forest = evaluate_custom_metrics(
                gt, forest_predictions, image_ids, threshold, iou_threshold=0.50
            )
            results.append({
                "threshold": threshold,
                "forestbelongings": {
                    "predictions": len(selected), "outcomes": dict(outcomes),
                    "belonging_overlap_candidates": sum(categories.values()),
                    "by_category": dict(categories),
                    "note": "candidate overlaps are not confirmed false positives",
                },
                "forestpersons_val600": forest,
            })
        payload = {
            "model": args.model_name,
            "selection_status": "no mitigation selected; evaluation-partition sensitivity only",
            "ap_note": "Thresholding does not change the saved ranked-box AP computation; fixed-threshold recall/FP trade-offs are reported.",
            "results": results,
            "wandb_url": getattr(tracker._run, "url", None),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        tracker.log({"threshold_sensitivity": {str(row["threshold"]): row for row in results}})
        tracker.update_summary({"thresholds_evaluated": len(results)})
        print(json.dumps(payload, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
