#!/usr/bin/env python3
"""Train Original U-Net on genuine ISIC 2016 Task 1 lesion masks."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.segmentation import (
    BinarySegmentationLoss,
    GenuineMaskDataset,
    OriginalUNet,
    validate_genuine_mask_dataset,
)


def parse_widths(value: str) -> tuple[int, ...]:
    widths = tuple(int(item) for item in value.split(","))
    if len(widths) < 2 or any(item <= 0 for item in widths):
        raise argparse.ArgumentTypeError("widths must be comma-separated positive integers")
    return widths


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def validation_epoch(
    model: OriginalUNet,
    loader: DataLoader,
    criterion: BinarySegmentationLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "bce": 0.0, "dice_loss": 0.0}
    tp = fp = fn = 0
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["mask"].unsqueeze(1).to(device=device, dtype=torch.float32)
            logits = model(images)
            values = criterion(logits, targets)
            predictions = torch.sigmoid(logits) >= 0.5
            truth = targets >= 0.5
            tp += int((predictions & truth).sum().item())
            fp += int((predictions & ~truth).sum().item())
            fn += int((~predictions & truth).sum().item())
            totals["loss"] += float(values["loss"].item())
            totals["bce"] += float(values["bce"].item())
            totals["dice_loss"] += float(values["dice"].item())
    count = max(1, len(loader))
    return {
        **{key: value / count for key, value in totals.items()},
        "foreground_Dice": (2 * tp) / max(1, 2 * tp + fp + fn),
        "foreground_IoU": tp / max(1, tp + fp + fn),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=256)
    parser.add_argument("--widths", type=parse_widths, default=(16, 32, 64, 128, 256))
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--max-train-images", type=int)
    parser.add_argument("--max-calibration-images", type=int)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        raise ValueError("epochs, patience and batch size must be positive")
    audit = validate_genuine_mask_dataset(args.dataset_root, args.manifest)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    train_dataset = GenuineMaskDataset(
        args.dataset_root,
        args.manifest,
        "train",
        image_size=(args.image_height, args.image_width),
        training=True,
        seed=args.seed,
        image_mode="RGB",
    )
    calibration_dataset = GenuineMaskDataset(
        args.dataset_root,
        args.manifest,
        "calibration",
        image_size=(args.image_height, args.image_width),
        training=False,
        seed=args.seed,
        image_mode="RGB",
    )
    if args.max_train_images:
        train_dataset.records = train_dataset.records[: args.max_train_images]
    if args.max_calibration_images:
        calibration_dataset.records = calibration_dataset.records[: args.max_calibration_images]
    config = {
        "experiment": "phase3b_isic2016_original_unet",
        "dataset": "ISIC 2016 Task 1",
        "dataset_manifest": str(args.manifest.resolve()),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "split_counts": {"train": len(train_dataset), "calibration": len(calibration_dataset)},
        "genuine_pixel_masks": True,
        "test_accessed_during_training": False,
        "epochs_max": args.epochs,
        "early_stopping_patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "optimizer": "AdamW",
        "loss": "BCE + soft Dice",
        "gradient_clip_norm": 5.0,
        "image_size": [args.image_height, args.image_width],
        "augmentation": "deterministic paired horizontal flip",
        "widths": list(args.widths),
        "seed": args.seed,
        "device": str(device),
        "uploads_enabled": False,
        "audit_status": audit["status"],
    }
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args), config=config, job_type="training"
    )
    args.output_dir.mkdir(parents=True)
    try:
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )
        calibration_loader = DataLoader(
            calibration_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        model = OriginalUNet(in_channels=3, out_channels=1, widths=args.widths).to(device)
        criterion = BinarySegmentationLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        history = []
        best_dice = -1.0
        best_epoch = 0
        stale_epochs = 0
        global_step = 0
        peak_memory = 0
        started = time.perf_counter()
        for epoch in range(args.epochs):
            train_dataset.set_epoch(epoch)
            model.train()
            totals = {"loss": 0.0, "bce": 0.0, "dice_loss": 0.0}
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                images = batch["image"].to(device)
                targets = batch["mask"].unsqueeze(1).to(device=device, dtype=torch.float32)
                values = criterion(model(images), targets)
                if not torch.isfinite(values["loss"]):
                    raise RuntimeError("Non-finite ISIC U-Net loss")
                values["loss"].backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if not torch.isfinite(gradient_norm):
                    raise RuntimeError("Non-finite ISIC U-Net gradient norm")
                optimizer.step()
                totals["loss"] += float(values["loss"].item())
                totals["bce"] += float(values["bce"].item())
                totals["dice_loss"] += float(values["dice"].item())
                global_step += 1
                tracker.log(
                    {
                        "train/loss": float(values["loss"].item()),
                        "train/bce": float(values["bce"].item()),
                        "train/dice_loss": float(values["dice"].item()),
                        "train/gradient_norm": float(gradient_norm.item()),
                        "train/learning_rate": optimizer.param_groups[0]["lr"],
                    },
                    step=global_step,
                )
                if device.type == "mps":
                    peak_memory = max(peak_memory, int(torch.mps.driver_allocated_memory()))
            calibration = validation_epoch(model, calibration_loader, criterion, device)
            row = {
                "epoch": epoch + 1,
                **{f"train_{key}": value / len(train_loader) for key, value in totals.items()},
                **{f"calibration_{key}": value for key, value in calibration.items()},
            }
            history.append(row)
            tracker.log({"epoch": row}, step=global_step)
            print(json.dumps(row), flush=True)
            if calibration["foreground_Dice"] > best_dice + 1e-6:
                best_dice = calibration["foreground_Dice"]
                best_epoch = epoch + 1
                stale_epochs = 0
                torch.save(
                    {
                        "format": "logxy_isic2016_original_unet_v1",
                        "model_state": model.state_dict(),
                        "model": {
                            "in_channels": 3,
                            "out_channels": 1,
                            "widths": list(args.widths),
                        },
                        "preprocessing": {
                            "mode": "RGB_0_1",
                            "image_size": [args.image_height, args.image_width],
                        },
                        "seed": args.seed,
                        "best_epoch": best_epoch,
                        "best_calibration_Dice_at_0_5": best_dice,
                        "manifest_sha256": config["manifest_sha256"],
                    },
                    args.output_dir / "best.pt",
                )
            else:
                stale_epochs += 1
            if stale_epochs >= args.patience:
                break
        synchronize(device)
        training_seconds = time.perf_counter() - started
        checkpoint_path = args.output_dir / "best.pt"
        summary = {
            "status": "completed_training",
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_calibration_Dice_at_0_5": best_dice,
            "training_seconds": training_seconds,
            "trainable_parameters": parameter_count,
            "peak_mps_driver_bytes": peak_memory if device.type == "mps" else None,
            "history": history,
            "wandb_url": getattr(tracker._run, "url", None),
        }
        (args.output_dir / "training_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        tracker.update_summary({"training": summary})
        print(json.dumps(summary, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
