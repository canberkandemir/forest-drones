#!/usr/bin/env python3
"""Train one bounded thermal YOLO11s arm with mandatory online W&B."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.runtime import DEVICE_HELP, peak_memory_bytes, select_device, synchronize


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_dataset(path: Path, budget: int, expected_val_images: int = 100) -> dict[str, Any]:
    summary = json.loads((path.parent / "conversion_summary.json").read_text(encoding="utf-8"))
    if int(summary["train"]["images"]) != budget or int(summary["val"]["images"]) != expected_val_images:
        raise ValueError("Thermal YOLO dataset does not match the requested train/calibration budget")
    if int(summary.get("overlap_images", -1)) != 0:
        raise ValueError("Training/calibration overlap is not zero")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True, help="Expected number of training images (e.g. 400, 1000, 3000, or full split size)")
    parser.add_argument("--expected-val-images", type=int, default=100, help="Expected number of calibration/validation monitor images")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Resume Ultralytics training from --model last.pt checkpoint")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.budget <= 0:
        raise ValueError("--budget must be positive")
    device = select_device(args.device)
    if args.output_dir.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    dataset = verify_dataset(args.data_yaml, args.budget, args.expected_val_images)
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "phase": "16A.6", "model_family": "yolo11s", "modality": "thermal",
            "training_images": args.budget, "calibration_images": args.expected_val_images,
            "dataset_yaml": str(args.data_yaml.resolve()), "dataset_summary": dataset,
            "initialization": "resumed checkpoint" if args.resume else "standard pretrained YOLO11s",
            "pretrained_checkpoint_sha256": sha256_file(args.model),
            "epochs": args.epochs, "batch": args.batch, "imgsz": args.imgsz,
            "seed": args.seed, "device": str(device),
            "checkpoint_selection": "predeclared final epoch (last.pt)",
            "thermal_augmentation": "Ultralytics geometric defaults; hsv_h/s/v all disabled",
            "uploads": "scalar/config only; no datasets, images, predictions, or checkpoints",
        },
        job_type="train",
    )
    started = time.perf_counter()
    peak = 0
    try:
        from ultralytics import YOLO, settings

        settings.update({"wandb": False})
        model = YOLO(str(args.model))
        initial_total_parameters = sum(parameter.numel() for parameter in model.model.parameters())
        observed_trainable_parameters = 0

        def on_fit_epoch_end(trainer: Any) -> None:
            nonlocal peak, observed_trainable_parameters
            observed_trainable_parameters = max(
                observed_trainable_parameters,
                sum(parameter.numel() for parameter in trainer.model.parameters() if parameter.requires_grad),
            )
            values = {str(k): float(v) for k, v in dict(trainer.metrics).items() if hasattr(v, "__float__")}
            if getattr(trainer, "tloss", None) is not None:
                values.update({str(k): float(v) for k, v in trainer.label_loss_items(trainer.tloss, prefix="train").items()})
            values.update({f"lr/{k}": float(v) for k, v in getattr(trainer, "lr", {}).items()})
            synchronize(device)
            current_mem = peak_memory_bytes(device) or 0
            peak = max(peak, current_mem)
            values.update({"epoch": int(trainer.epoch) + 1, "peak_memory_bytes": peak})
            tracker.log({"train": values}, step=int(trainer.epoch) + 1)

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        results = model.train(
            data=str(args.data_yaml), project=str(args.output_dir.parent), name=args.output_dir.name,
            exist_ok=bool(args.resume), resume=bool(args.resume),
            epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
            seed=args.seed, deterministic=True, device=str(device), workers=args.workers,
            patience=0, pretrained=True, save=True, save_period=-1, plots=False,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, verbose=True,
        )
        summary = {
            "status": "completed", "training_images": args.budget, "epochs": args.epochs,
            "batch": args.batch, "image_exposures": args.budget * args.epochs,
            "optimizer_steps_estimate": args.epochs * ((args.budget + args.batch - 1) // args.batch),
            "training_seconds": time.perf_counter() - started,
            "peak_mps_driver_bytes": peak,
            "total_parameters": initial_total_parameters,
            "trainable_parameters": observed_trainable_parameters,
            "final_checkpoint": str((args.output_dir / "weights" / "last.pt").resolve()),
            "best_checkpoint_monitor_only": str((args.output_dir / "weights" / "best.pt").resolve()),
            "wandb_run_id": tracker.run_id, "wandb_run_url": tracker.run_url,
            "ultralytics_results": {str(k): float(v) for k, v in dict(getattr(results, "results_dict", {})).items() if isinstance(v, (int, float))},
        }
        (args.output_dir / "phase16a6_training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        tracker.update_summary({"train": summary})
        print(json.dumps(summary, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
