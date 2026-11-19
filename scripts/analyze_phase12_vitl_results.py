#!/usr/bin/env python3
"""Add pose and aggregate representation diagnostics to completed Phase 12 arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from forestpersons.dinov3_detector import DINOv3MVRFCOSHead
from forestpersons.experiment_tracking import ExperimentTracker, WandbConfig
from forestpersons.phase12_pretraining import (
    aggregate_representation_statistics,
    patch_center_foreground_mask,
    pose_recall,
    representation_statistics,
)
from scripts.run_phase12_vitl_frozen_mvr import (
    MODELS,
    MVR_LAYERS,
    layer_features,
    load_backbone,
    predict,
    resolve_samples,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--representation-images", type=int, default=100)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--wandb-entity")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    summary = json.loads((args.experiment_dir / "summary.json").read_text(encoding="utf-8"))
    samples = resolve_samples(args.root, "val", args.validation_manifest)
    device = torch.device(args.device)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="online", project="logxy", entity=args.wandb_entity,
            run_name="phase12_vitl_pretraining_pose_representation_analysis",
            group="phase12_satellite_vs_web_dinov3",
            tags=("phase12", "analysis", "pose", "representation"),
        ),
        config={
            "models": MODELS, "mvr_layers": MVR_LAYERS,
            "validation_images": len(samples),
            "representation_images": args.representation_images,
            "threshold_source": "existing calibration200 selection",
            "training": False, "uploads_media_or_artifacts": False,
        },
        job_type="analysis",
    )
    results = {}
    try:
        for arm in ("web", "satellite"):
            checkpoint = torch.load(
                args.experiment_dir / f"{arm}_head.pt", map_location="cpu", weights_only=False
            )
            head = DINOv3MVRFCOSHead(input_dim=1024).to(device)
            head.load_state_dict(checkpoint["model_state"], strict=True)
            predictions, ground_truth, runtime = predict(head, MODELS[arm], samples, device)
            threshold = float(summary["evaluation"][arm]["threshold"])
            pose = pose_recall(ground_truth, predictions, list(ground_truth), threshold)

            processor, backbone = load_backbone(MODELS[arm], device)
            representation_rows = []
            for sample in samples[: args.representation_images]:
                image = Image.open(sample.image_path).convert("RGB")
                with torch.inference_mode():
                    features, info = layer_features(image, processor, backbone, device)
                gt = ground_truth[int(sample.image_id)]
                mask = patch_center_foreground_mask(
                    info.grid_height, info.grid_width, 16, info.scale,
                    [item.box for item in gt],
                )
                representation_rows.append(representation_statistics(features, mask))
            del backbone
            if device.type == "mps":
                torch.mps.empty_cache()
            results[arm] = {
                "model_id": MODELS[arm], "threshold": threshold,
                "pose_recall": pose, "prediction_runtime": runtime,
                "representation": {
                    "definition": "patch-center foreground versus remaining patches; per-image then averaged",
                    "images_requested": args.representation_images,
                    "layers": dict(zip(map(str, range(1, 5)), MVR_LAYERS)),
                    "statistics": aggregate_representation_statistics(representation_rows),
                },
            }
            tracker.log({arm: {"pose_recall": pose, "representation": results[arm]["representation"]["statistics"]}})
        args.output_dir.mkdir(parents=True)
        output = {
            "protocol": {
                "split": "val600", "prediction_thresholds": "fixed from calibration200",
                "pose_matching": "one-to-one greedy IoU=0.50",
                "representation_subset": "first 100 val-manifest images; no model selection",
                "raw_predictions_saved": False,
            },
            "results": results,
            "wandb_url": getattr(tracker._run, "url", None),
        }
        (args.output_dir / "analysis.json").write_text(
            json.dumps(output, indent=2) + "\n", encoding="utf-8"
        )
        tracker.update_summary({
            f"{arm}_pose_{pose_name}_recall": values["recall"]
            for arm, arm_result in results.items()
            for pose_name, values in arm_result["pose_recall"].items()
        })
        print(json.dumps({"output": str(args.output_dir), "wandb_url": output["wandb_url"]}, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
