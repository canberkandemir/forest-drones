#!/usr/bin/env python3
"""Calibration-locked evaluation for matched Phase 16A.16 online DINO arms."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from forestpersons import ForestPersonsDataset
from forestpersons.evaluation import evaluate_custom_metrics, predictions_to_coco_results
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from scripts.evaluate_dinov3_lora_mvr_fcos import evaluate_arm


def collect_manifest_samples(root: Path, manifest_path: Path) -> list[object]:
    dataset = ForestPersonsDataset(root, split="val")
    by_file = {sample.file_name: sample for sample in dataset.samples}
    items = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    samples = [by_file[str(item["file_name"])] for item in items]
    if len(samples) != len({sample.file_name for sample in samples}):
        raise ValueError(f"Duplicate images in {manifest_path}")
    return samples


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
    arm = str(checkpoint.get("arm"))
    if checkpoint.get("experiment") != "frozen_vs_lora_full_mvr" or arm not in {"frozen", "lora"}:
        raise ValueError("Expected an online Frozen/LoRA Full-MVR checkpoint")
    if int(checkpoint.get("processed_images", -1)) != args.budget:
        raise ValueError("Checkpoint training budget does not match --budget")
    calibration = collect_manifest_samples(args.root, args.calibration_manifest)
    evaluation = collect_manifest_samples(args.root, args.evaluation_manifest)
    if {sample.file_name for sample in calibration} & {sample.file_name for sample in evaluation}:
        raise ValueError("Calibration and evaluation overlap")
    tracking = wandb_config_from_args(args)
    if tracking.mode != "online":
        raise RuntimeError("Phase 16A.16 evaluation requires online W&B")
    tracker = ExperimentTracker.start(
        replace(
            tracking,
            run_name=tracking.run_name or f"phase16a16_{arm}_mvr_b{args.budget}_evaluation",
            group=tracking.group or "phase16a16_few_shot_completion",
            tags=(*tracking.tags, "phase16a16", "evaluation", arm),
            phase="phase16a16_few_shot_completion",
        ),
        config={
            "phase": "16A.16", "arm": arm, "training_images": args.budget,
            "checkpoint": str(args.checkpoint.resolve()), "fp_budget": args.fp_budget,
            "threshold_selection": "calibration200 only", "evaluation": "val600",
        },
        job_type="evaluation",
    )
    try:
        device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
        cal_metrics, cal_predictions = evaluate_arm(args.checkpoint, calibration, device)
        selected = cal_metrics["matched_fp_budgets"].get(str(args.fp_budget))
        if selected is None:
            raise RuntimeError("No calibration threshold satisfies the FP budget")
        eval_metrics, eval_predictions = evaluate_arm(args.checkpoint, evaluation, device)
        from scripts.evaluate_phase13_frozen_label_efficiency import prediction_maps
        gt, pred, image_ids = prediction_maps(evaluation, eval_predictions)
        locked = evaluate_custom_metrics(gt, pred, image_ids, float(selected["confidence_threshold"]), 0.50)
        row = {
            "model_family": f"{arm}_dinov3_vits16_full_mvr_fcos",
            "arm": arm, "training_images": args.budget,
            "checkpoint": str(args.checkpoint.resolve()),
            "AP": eval_metrics["AP"], "AP50": eval_metrics["AP50"], "AP75": eval_metrics["AP75"],
            "AR100": eval_metrics["AR100"], "confidence_threshold": selected["confidence_threshold"],
            "precision": locked["overall"]["precision"], "recall": locked["overall"]["recall"],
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
            "evaluation_seconds_per_image": eval_metrics["seconds_per_image"],
            "peak_mps_driver_bytes": eval_metrics["peak_mps_driver_bytes"],
            "training_epochs": checkpoint["training_config"]["epochs"],
            "optimizer_steps": checkpoint["optimizer_steps"],
            "image_exposures": checkpoint["processed_images"] * checkpoint["training_config"]["epochs"],
            "training_seconds": checkpoint["runtime_seconds"],
            "trainable_parameters": checkpoint["parameter_summary"]["total_trainable"],
            "manifest_sha256": checkpoint["manifest_sha256"],
            "wandb_run_id": tracker.run_id, "wandb_run_url": tracker.run_url,
        }
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
        (args.output_dir / "calibration_predictions_coco.json").write_text(json.dumps(predictions_to_coco_results(cal_predictions)) + "\n")
        (args.output_dir / "evaluation_predictions_coco.json").write_text(json.dumps(predictions_to_coco_results(eval_predictions)) + "\n")
        tracker.log({"evaluation": row})
        tracker.update_summary({"evaluation": row})
        print(json.dumps(row, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
