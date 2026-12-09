#!/usr/bin/env python3
"""Train a fixed-schedule YOLO11s Phase 13 label-budget arm with required W&B."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.runtime import DEVICE_HELP, select_device


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_dataset(
    yaml_path: Path, expected_budget: int, expected_val_images: int = 200
) -> dict[str, Any]:
    summary_path = yaml_path.parent / "conversion_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(summary["train"]["images"]) != expected_budget:
        raise ValueError("YOLO training set does not match requested label budget")
    if int(summary["val"]["images"]) != expected_val_images:
        raise ValueError(
            f"YOLO validation/monitor set must contain {expected_val_images} images"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--expected-val-images", type=int, default=200)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    device = select_device(args.device)
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    dataset = verified_dataset(args.data_yaml, args.budget, args.expected_val_images)
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "phase": 13,
            "model_family": "yolo11s",
            "training_images": args.budget,
            "dataset_yaml": str(args.data_yaml.resolve()),
            "dataset_summary": dataset,
            "pretrained_checkpoint": str(args.model.resolve()),
            "pretrained_checkpoint_sha256": sha256_file(args.model),
            "epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "seed": args.seed,
            "device": str(device),
            "checkpoint_selection": "final epoch; fixed schedule; no evaluation-set selection",
        },
        job_type="train",
    )
    started = time.perf_counter()
    try:
        from ultralytics import YOLO, settings

        settings.update({"wandb": False})
        model = YOLO(str(args.model))

        def on_fit_epoch_end(trainer: Any) -> None:
            values = {
                str(key): float(value)
                for key, value in dict(trainer.metrics).items()
                if hasattr(value, "__float__")
            }
            if getattr(trainer, "tloss", None) is not None:
                values.update(
                    {
                        str(key): float(value)
                        for key, value in trainer.label_loss_items(
                            trainer.tloss, prefix="train"
                        ).items()
                    }
                )
            values.update(
                {
                    f"lr/{key}": float(value)
                    for key, value in getattr(trainer, "lr", {}).items()
                }
            )
            values["epoch"] = int(trainer.epoch) + 1
            tracker.log({"train": values}, step=int(trainer.epoch) + 1)

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        results = model.train(
            data=str(args.data_yaml),
            project=str(args.output_dir.parent),
            name=args.output_dir.name,
            exist_ok=False,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            seed=args.seed,
            deterministic=True,
            device=str(device),
            workers=args.workers,
            patience=0,
            pretrained=True,
            save=True,
            save_period=-1,
            plots=False,
            verbose=True,
        )
        runtime = time.perf_counter() - started
        summary = {
            "status": "completed",
            "model_family": "yolo11s",
            "training_images": args.budget,
            "epochs": args.epochs,
            "batch": args.batch,
            "optimizer_steps_estimate": args.epochs
            * ((args.budget + args.batch - 1) // args.batch),
            "training_seconds": runtime,
            "best_checkpoint": str((args.output_dir / "weights" / "best.pt").resolve()),
            "last_checkpoint": str((args.output_dir / "weights" / "last.pt").resolve()),
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
            "ultralytics_results": {
                str(key): float(value)
                for key, value in dict(getattr(results, "results_dict", {})).items()
                if isinstance(value, (int, float))
            },
        }
        (args.output_dir / "phase13_training_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        tracker.update_summary({"train": summary})
        print(json.dumps(summary, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
