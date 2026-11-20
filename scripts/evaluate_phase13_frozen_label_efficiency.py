#!/usr/bin/env python3
"""Calibration-locked Phase 13 evaluation for cached-feature Frozen Full-MVR."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from forestpersons import ForestPersonsDataset
from forestpersons.evaluation import (
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from scripts.evaluate_dinov3_mvr_fcos import THRESHOLDS, evaluate_arm
from scripts.evaluate_dinov3_mvr_label_efficiency import (
    checkpoint_initialization,
    checkpoint_specs,
)


def collect_manifest_samples(root: Path, manifest_path: Path) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_file = {sample.file_name: sample for sample in dataset.samples}
    items = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    samples = []
    for item in items:
        sample = by_file.get(str(item["file_name"]))
        if sample is None:
            raise KeyError(f"Manifest image missing from val annotations: {item['file_name']}")
        if int(sample.image_id) != int(item["image_id"]):
            raise ValueError(f"Image-ID mismatch for {item['file_name']}")
        samples.append(sample)
    if len(samples) != len({sample.file_name for sample in samples}):
        raise ValueError("Evaluation manifest contains duplicate images")
    return samples


def prediction_maps(
    samples: list[Any], predictions: list[EvaluationPrediction]
) -> tuple[dict[int, list[Any]], dict[int, list[EvaluationPrediction]], list[int]]:
    image_ids = [int(sample.image_id) for sample in samples]
    gt = {
        int(sample.image_id): annotations_to_eval_ground_truth(
            int(sample.image_id), sample.annotations
        )
        for sample in samples
    }
    pred = {image_id: [] for image_id in image_ids}
    for item in predictions:
        pred[int(item.image_id)].append(item)
    return gt, pred, image_ids


def selected_calibration_row(metrics: dict[str, Any], budget: float) -> dict[str, Any]:
    row = metrics["matched_fp_budgets"].get(str(budget))
    if row is None:
        raise RuntimeError(f"No calibration threshold satisfies FP/image <= {budget}")
    return row


def scalar_result(
    size: int,
    checkpoint: Path,
    training: dict[str, Any],
    calibration: dict[str, Any],
    evaluation: dict[str, Any],
    locked: dict[str, Any],
    run_id: str | None,
    run_url: str | None,
) -> dict[str, Any]:
    by_visibility = locked["by_visibility"]
    return {
        "model_family": "frozen_dinov3_vits16_full_mvr_fcos",
        "training_images": size,
        "checkpoint": str(checkpoint.resolve()),
        "training_epochs": int(training["training_config"]["epochs"]),
        "optimizer_steps": size * int(training["training_config"]["epochs"]),
        "training_seconds": float(training.get("runtime_seconds", 0.0)),
        "peak_mps_bytes": int(training.get("peak_mps_driver_bytes", 0)),
        "trainable_parameters": sum(
            value.numel() for value in training["model_state"].values()
        ),
        "AP": evaluation["AP"],
        "AP50": evaluation["AP50"],
        "AP75": evaluation["AP75"],
        "AR100": evaluation["AR100"],
        "confidence_threshold": locked["confidence_threshold"],
        "precision": locked["overall"]["precision"],
        "recall": locked["overall"]["recall"],
        "R20": by_visibility.get("20", {}).get("recall", 0.0),
        "R40": by_visibility.get("40", {}).get("recall", 0.0),
        "R70": by_visibility.get("70", {}).get("recall", 0.0),
        "R100": by_visibility.get("100", {}).get("recall", 0.0),
        "false_positives_per_image": locked["false_positives_per_image"],
        "true_positives": locked["overall"]["true_positives"],
        "false_positives": locked["overall"]["false_positives"],
        "false_negatives": locked["overall"]["false_negatives"],
        "calibration_fp_per_image": calibration["false_positives_per_image"],
        "calibration_recall": calibration["overall"]["recall"],
        "cached_head_seconds_per_image": evaluation["seconds_per_image"],
        "wandb_run_id": run_id,
        "wandb_run_url": run_url,
        "training_wandb_run_id": training.get("wandb_run_id"),
        "training_wandb_run_url": training.get("wandb_run_url"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--calibration-final-cache", type=Path, required=True)
    parser.add_argument("--calibration-mvr-cache", type=Path, required=True)
    parser.add_argument("--evaluation-final-cache", type=Path, required=True)
    parser.add_argument("--evaluation-mvr-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", required=True, help="SIZE=PATH")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    specs = checkpoint_specs(args.checkpoint)
    digests = {checkpoint_initialization(path, size) for size, path in specs}
    if len(digests) != 1:
        raise ValueError("Frozen checkpoints do not share canonical initialization")
    calibration_samples = collect_manifest_samples(args.root, args.calibration_manifest)
    evaluation_samples = collect_manifest_samples(args.root, args.evaluation_manifest)
    if {sample.file_name for sample in calibration_samples} & {
        sample.file_name for sample in evaluation_samples
    }:
        raise ValueError("Calibration and evaluation image sets overlap")
    args.output_dir.mkdir(parents=True)
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    rows = []
    for size, checkpoint in specs:
        tracking = wandb_config_from_args(args)
        tracking = WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=f"phase13_frozen_mvr_b{size}_evaluation",
            group=tracking.group or "phase13_few_shot_label_efficiency",
            tags=(*tracking.tags, "phase13", "evaluation", "frozen"),
            directory=tracking.directory,
        )
        tracker = ExperimentTracker.start(
            tracking,
            config={
                "phase": 13,
                "model_family": "frozen_dinov3_vits16_full_mvr_fcos",
                "training_images": size,
                "checkpoint": str(checkpoint.resolve()),
                "calibration_manifest": str(args.calibration_manifest.resolve()),
                "evaluation_manifest": str(args.evaluation_manifest.resolve()),
                "fp_budget": args.fp_budget,
                "threshold_selection": "calibration200 only",
            },
            job_type="evaluation",
        )
        calibration_metrics, calibration_predictions = evaluate_arm(
            "mvr", checkpoint, calibration_samples,
            args.calibration_final_cache, args.calibration_mvr_cache, device,
        )
        selected = selected_calibration_row(calibration_metrics, args.fp_budget)
        evaluation_metrics, evaluation_predictions = evaluate_arm(
            "mvr", checkpoint, evaluation_samples,
            args.evaluation_final_cache, args.evaluation_mvr_cache, device,
        )
        gt, pred, image_ids = prediction_maps(evaluation_samples, evaluation_predictions)
        locked = evaluate_custom_metrics(
            gt, pred, image_ids, float(selected["confidence_threshold"]), iou_threshold=0.50
        )
        training = torch.load(checkpoint, map_location="cpu", weights_only=False)
        row = scalar_result(
            size, checkpoint, training, selected, evaluation_metrics, locked,
            tracker.run_id, tracker.run_url,
        )
        rows.append(row)
        tracker.log({"evaluation": row})
        tracker.update_summary({"evaluation": row})
        tracker.finish()
        budget_dir = args.output_dir / f"frozen_b{size}"
        budget_dir.mkdir()
        (budget_dir / "calibration_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(calibration_predictions)) + "\n"
        )
        (budget_dir / "evaluation_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(evaluation_predictions)) + "\n"
        )
        (budget_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    (args.output_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
