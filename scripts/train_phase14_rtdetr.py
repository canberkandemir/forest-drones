#!/usr/bin/env python3
"""Train the bounded Phase 14 RT-DETR-L ForestPersons pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_dataset(yaml_path: Path, expected_budget: int) -> dict[str, Any]:
    """Reject a converted dataset that is not the requested train/calibration pair."""

    summary_path = yaml_path.parent / "conversion_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(summary["train"]["images"]) != expected_budget:
        raise ValueError("RT-DETR training set does not match requested label budget")
    if int(summary["val"]["images"]) != 200:
        raise ValueError("RT-DETR validation must be calibration200")
    if int(summary.get("overlap_images", -1)) != 0:
        raise ValueError("RT-DETR train and calibration data overlap")
    return summary


def scalar_metrics(values: dict[str, Any]) -> dict[str, float]:
    return {
        str(key): float(value)
        for key, value in values.items()
        if hasattr(value, "__float__")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-yaml", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--workers", type=int, default=0)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    dataset = verified_dataset(args.data_yaml, args.budget)
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or f"phase14_rtdetr_l_train{args.budget}_e{args.epochs}",
            group=tracking.group or "phase14_alternative_detectors_efficientad",
            tags=(*tracking.tags, "phase14", "rtdetr", "training"),
            directory=tracking.directory,
        ),
        config={
            "phase": 14,
            "model_family": "rtdetr-l",
            "training_images": args.budget,
            "dataset_yaml": str(args.data_yaml.resolve()),
            "dataset_summary": dataset,
            "pretrained_checkpoint": str(args.model.resolve()),
            "pretrained_checkpoint_sha256": sha256_file(args.model),
            "epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "seed": args.seed,
            "device": args.device,
            "checkpoint_selection": "final epoch; fixed schedule; no evaluation-set selection",
            "media_or_artifact_uploads": False,
        },
        job_type="train",
    )
    started = time.perf_counter()
    try:
        from ultralytics import RTDETR, settings

        settings.update({"wandb": False})
        model = RTDETR(str(args.model))

        def on_fit_epoch_end(trainer: Any) -> None:
            values = scalar_metrics(dict(trainer.metrics))
            if getattr(trainer, "tloss", None) is not None:
                values.update(
                    scalar_metrics(
                        dict(trainer.label_loss_items(trainer.tloss, prefix="train"))
                    )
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
            device=args.device,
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
            "model_family": "rtdetr-l",
            "training_images": args.budget,
            "epochs": args.epochs,
            "batch": args.batch,
            "optimizer_steps": args.epochs * ((args.budget + args.batch - 1) // args.batch),
            "training_seconds": runtime,
            "checkpoint_selection": "last.pt",
            "last_checkpoint": str((args.output_dir / "weights" / "last.pt").resolve()),
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
            "ultralytics_results": scalar_metrics(
                dict(getattr(results, "results_dict", {}))
            ),
        }
        (args.output_dir / "phase14_training_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        tracker.update_summary({"train": summary})
        print(json.dumps(summary, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
