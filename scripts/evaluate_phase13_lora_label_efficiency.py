#!/usr/bin/env python3
"""Calibration-locked Phase 13 evaluation for an independently trained LoRA arm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from forestpersons.evaluation import evaluate_custom_metrics, predictions_to_coco_results
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from scripts.evaluate_dinov3_lora_mvr_fcos import evaluate_arm
from scripts.evaluate_phase13_frozen_label_efficiency import (
    collect_manifest_samples,
    prediction_maps,
    selected_calibration_row,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("arm") != "lora" or checkpoint.get("head") != "mvr_fcos":
        raise ValueError("Phase 13 LoRA evaluation requires a LoRA Full-MVR checkpoint")
    if int(checkpoint.get("processed_images", -1)) != args.budget:
        raise ValueError("Checkpoint training budget does not match --budget")
    calibration = collect_manifest_samples(args.root, args.calibration_manifest)
    evaluation = collect_manifest_samples(args.root, args.evaluation_manifest)
    if {item.file_name for item in calibration} & {item.file_name for item in evaluation}:
        raise ValueError("Calibration and evaluation images overlap")
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode, project=tracking.project, entity=tracking.entity,
            run_name=f"phase13_lora_mvr_b{args.budget}_evaluation",
            group=tracking.group or "phase13_few_shot_label_efficiency",
            tags=(*tracking.tags, "phase13", "evaluation", "lora"),
            directory=tracking.directory,
        ),
        config={
            "phase": 13,
            "model_family": "lora_dinov3_vits16_full_mvr_fcos",
            "training_images": args.budget,
            "checkpoint": str(args.checkpoint.resolve()),
            "fp_budget": args.fp_budget,
            "threshold_selection": "calibration200 only",
            "initialization": "fresh canonical Full-MVR/FCOS plus pretrained DINOv3 and fresh LoRA",
        },
        job_type="evaluation",
    )
    try:
        device = torch.device(
            "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
        )
        cal_metrics, cal_predictions = evaluate_arm(args.checkpoint, calibration, device)
        selected = selected_calibration_row(cal_metrics, args.fp_budget)
        eval_metrics, eval_predictions = evaluate_arm(args.checkpoint, evaluation, device)
        gt, pred, image_ids = prediction_maps(evaluation, eval_predictions)
        locked = evaluate_custom_metrics(
            gt, pred, image_ids, float(selected["confidence_threshold"]), 0.50
        )
        row = {
            "model_family": "lora_dinov3_vits16_full_mvr_fcos",
            "training_images": args.budget,
            "checkpoint": str(args.checkpoint.resolve()),
            "training_epochs": int(checkpoint["training_config"]["epochs"]),
            "optimizer_steps": int(checkpoint["optimizer_steps"]),
            "training_seconds": float(checkpoint["runtime_seconds"]),
            "peak_mps_bytes": int(checkpoint.get("peak_mps_driver_bytes", 0)),
            "trainable_parameters": int(
                checkpoint["parameter_summary"]["total_trainable"]
            ),
            "AP": eval_metrics["AP"], "AP50": eval_metrics["AP50"],
            "AP75": eval_metrics["AP75"], "AR100": eval_metrics["AR100"],
            "confidence_threshold": selected["confidence_threshold"],
            "precision": locked["overall"]["precision"],
            "recall": locked["overall"]["recall"],
            "R20": locked["by_visibility"].get("20", {}).get("recall", 0.0),
            "R40": locked["by_visibility"].get("40", {}).get("recall", 0.0),
            "R70": locked["by_visibility"].get("70", {}).get("recall", 0.0),
            "R100": locked["by_visibility"].get("100", {}).get("recall", 0.0),
            "false_positives_per_image": locked["false_positives_per_image"],
            "true_positives": locked["overall"]["true_positives"],
            "false_positives": locked["overall"]["false_positives"],
            "false_negatives": locked["overall"]["false_negatives"],
            "calibration_fp_per_image": selected["false_positives_per_image"],
            "calibration_recall": selected["overall"]["recall"],
            "online_seconds_per_image": eval_metrics["seconds_per_image"],
            "evaluation_peak_mps_bytes": eval_metrics["peak_mps_driver_bytes"],
            "wandb_run_id": tracker.run_id, "wandb_run_url": tracker.run_url,
        }
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
        (args.output_dir / "calibration_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(cal_predictions)) + "\n"
        )
        (args.output_dir / "evaluation_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(eval_predictions)) + "\n"
        )
        tracker.log({"evaluation": row})
        tracker.update_summary({"evaluation": row})
        print(json.dumps(row, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
