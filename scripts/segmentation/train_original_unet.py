#!/usr/bin/env python3
"""Train an original U-Net against explicit box-derived weak thermal targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.segmentation import (
    BoxSupervisedSegmentationLoss,
    BoxSupervisedThermalDataset,
    OriginalUNet,
    verify_split_sequences,
)


def parse_widths(value: str) -> tuple[int, ...]:
    widths = tuple(int(item) for item in value.split(","))
    if len(widths) < 2 or any(item <= 0 for item in widths):
        raise argparse.ArgumentTypeError("widths must be comma-separated positive integers")
    return widths


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def evaluate_weak_loss(
    model: OriginalUNet,
    loader: DataLoader,
    criterion: BoxSupervisedSegmentationLoss,
    device: torch.device,
) -> dict[str, float]:
    totals = {"loss": 0.0, "bce": 0.0, "dice": 0.0}
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            values = criterion(
                model(batch["image"].to(device)), batch["weak_mask"].to(device)
            )
            for key in totals:
                totals[key] += float(values[key].item())
    return {key: value / max(1, len(loader)) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-height", type=int, default=240)
    parser.add_argument("--image-width", type=int, default=320)
    parser.add_argument("--widths", type=parse_widths, default=(16, 32, 64, 128, 256))
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--max-train-images", type=int)
    parser.add_argument("--max-calibration-images", type=int)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch size must be positive")
    split_sequences = verify_split_sequences(
        args.dataset_root, ("train", "calibration", "val")
    )
    audit = json.loads((args.dataset_root / "audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "validated":
        raise ValueError("ForestPersonsIR development data has not passed validation")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    config = {
        "experiment": "forestpersons_ir_original_unet_box_supervised",
        "supervision": "weak rectangular union masks derived from training boxes",
        "genuine_segmentation_ground_truth": False,
        "dataset_root": str(args.dataset_root.resolve()),
        "dataset_revision": audit.get("revision"),
        "split_sequences": split_sequences,
        "locked_test_sequences_excluded": ["055", "076", "084"],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "image_size": [args.image_height, args.image_width],
        "widths": list(args.widths),
        "seed": args.seed,
        "device": str(device),
        "augmentation": "deterministic horizontal flip only",
        "loss": "BCE + soft Dice against weak box masks",
    }
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args), config=config, job_type="training"
    )
    args.output_dir.mkdir(parents=True)

    train_dataset = BoxSupervisedThermalDataset(
        args.dataset_root,
        "train",
        (args.image_height, args.image_width),
        training=True,
        seed=args.seed,
    )
    calibration_dataset = BoxSupervisedThermalDataset(
        args.dataset_root,
        "calibration",
        (args.image_height, args.image_width),
        training=False,
        seed=args.seed,
    )
    if args.max_train_images:
        train_dataset = Subset(train_dataset, range(min(args.max_train_images, len(train_dataset))))
    if args.max_calibration_images:
        calibration_dataset = Subset(
            calibration_dataset,
            range(min(args.max_calibration_images, len(calibration_dataset))),
        )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    calibration_loader = DataLoader(
        calibration_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = OriginalUNet(in_channels=1, out_channels=1, widths=args.widths).to(device)
    criterion = BoxSupervisedSegmentationLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    peak_memory = 0
    global_step = 0
    for epoch in range(args.epochs):
        base_dataset = train_dataset.dataset if isinstance(train_dataset, Subset) else train_dataset
        base_dataset.set_epoch(epoch)
        model.train()
        totals = {"loss": 0.0, "bce": 0.0, "dice": 0.0}
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            images = batch["image"].to(device)
            targets = batch["weak_mask"].to(device)
            values = criterion(model(images), targets)
            if not torch.isfinite(values["loss"]):
                raise RuntimeError("Non-finite U-Net training loss")
            values["loss"].backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("Non-finite U-Net gradient norm")
            optimizer.step()
            for key in totals:
                totals[key] += float(values[key].item())
            global_step += 1
            tracker.log(
                {
                    "train/loss": float(values["loss"].item()),
                    "train/bce": float(values["bce"].item()),
                    "train/dice_weak_target_loss": float(values["dice"].item()),
                    "train/gradient_norm": float(gradient_norm.item()),
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                },
                step=global_step,
            )
            if device.type == "mps":
                peak_memory = max(peak_memory, int(torch.mps.driver_allocated_memory()))
        train_metrics = {key: value / len(train_loader) for key, value in totals.items()}
        calibration_metrics = evaluate_weak_loss(
            model, calibration_loader, criterion, device
        )
        row = {
            "epoch": epoch + 1,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"calibration_weak_{key}": value for key, value in calibration_metrics.items()},
        }
        history.append(row)
        tracker.log({"epoch": row}, step=global_step)
        print(json.dumps(row), flush=True)
    synchronize(device)
    training_seconds = time.perf_counter() - started

    checkpoint = {
        "format": "logxy_original_unet_box_supervised_v1",
        "model_state": model.state_dict(),
        "model": {"in_channels": 1, "out_channels": 1, "widths": list(args.widths)},
        "preprocessing": {
            "mode": "thermal_luminance_0_1",
            "image_size": [args.image_height, args.image_width],
        },
        "supervision": {
            "type": "box_derived_weak_masks",
            "genuine_person_masks": False,
            "target": "union of resized annotation rectangles",
        },
        "seed": args.seed,
        "history": history,
        "training_seconds": training_seconds,
        "trainable_parameters": parameter_count,
        "peak_mps_driver_bytes": peak_memory if device.type == "mps" else None,
        "split_sequences": split_sequences,
        "wandb_url": getattr(tracker._run, "url", None),
    }
    checkpoint_path = args.output_dir / "original_unet_box_supervised.pt"
    torch.save(checkpoint, checkpoint_path)
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    summary = {
        "status": "completed_training",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "training_seconds": training_seconds,
        "trainable_parameters": parameter_count,
        "peak_mps_driver_bytes": checkpoint["peak_mps_driver_bytes"],
        "history": history,
        "wandb_url": checkpoint["wandb_url"],
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    tracker.update_summary({"training": summary})
    tracker.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
