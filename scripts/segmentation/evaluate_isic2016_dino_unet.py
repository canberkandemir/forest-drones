#!/usr/bin/env python3
"""Calibrate and evaluate the ISIC 2016 Dino U-Net-inspired model once."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.segmentation import (
    efficient_hd95,
    load_dino_unet_inspired,
    load_genuine_manifest,
    read_class_id_mask,
    records_for_split,
    validate_genuine_mask_dataset,
)


THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.30, 0.701, 0.05))


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "logxy_isic2016_dino_unet_inspired_v1":
        raise ValueError("Checkpoint is not the Phase 3C Dino U-Net-inspired model")
    settings = checkpoint["model"]
    model = load_dino_unet_inspired(
        model_id=settings["model_id"],
        local_files_only=True,
        layer_indices=tuple(settings["layer_indices"]),
        adapter_dim=int(settings["adapter_dim"]),
        fapm_rank=int(settings["fapm_rank"]),
        decoder_channels=tuple(settings["decoder_channels"]),
    )
    model.load_trainable_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint


def preprocess(path: Path, image_size: tuple[int, int]) -> torch.Tensor:
    height, width = image_size
    with Image.open(path) as opened:
        image = opened.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(values).permute(2, 0, 1).unsqueeze(0)


def infer_probability(model, image_path: Path, target_shape, image_size, device):
    inputs = preprocess(image_path, image_size).to(device)
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model(inputs)
        logits = F.interpolate(logits, size=target_shape, mode="bilinear", align_corners=False)
        probabilities = torch.sigmoid(logits)[0, 0]
    synchronize(device)
    return probabilities.detach().cpu().numpy(), time.perf_counter() - started


def counts(prediction: np.ndarray, target: np.ndarray) -> tuple[int, int, int, int]:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    return (
        int((prediction & target).sum()),
        int((prediction & ~target).sum()),
        int((~prediction & target).sum()),
        int((~prediction & ~target).sum()),
    )


def binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    lesion_iou = tp / max(1, tp + fp + fn)
    background_iou = tn / max(1, tn + fp + fn)
    return {
        "Dice": (2 * tp) / max(1, 2 * tp + fp + fn),
        "pixel_IoU": lesion_iou,
        "mIoU": (lesion_iou + background_iou) / 2,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
    }


def calibrate_threshold(model, root, manifest, image_size, device):
    aggregate = {threshold: [0, 0, 0, 0] for threshold in THRESHOLDS}
    per_image_dice = {threshold: [] for threshold in THRESHOLDS}
    for record in records_for_split(manifest, "calibration"):
        target = read_class_id_mask(root / record.mask).astype(bool)
        probability, _ = infer_probability(
            model, root / record.image, target.shape, image_size, device
        )
        for threshold in THRESHOLDS:
            values = counts(probability >= threshold, target)
            aggregate[threshold] = [a + b for a, b in zip(aggregate[threshold], values)]
            per_image_dice[threshold].append(binary_metrics(*values)["Dice"])
    rows = [
        {
            "threshold": threshold,
            "mean_per_image_Dice": float(np.mean(per_image_dice[threshold])),
            **binary_metrics(*aggregate[threshold]),
        }
        for threshold in THRESHOLDS
    ]
    selected = max(
        rows,
        key=lambda row: (
            row["mean_per_image_Dice"],
            row["pixel_IoU"],
            -abs(row["threshold"] - 0.5),
        ),
    )
    return float(selected["threshold"]), {"candidates": rows, "selected": selected}


def gallery_panel(image_path, target, prediction, sample_id, dice):
    with Image.open(image_path) as opened:
        image = opened.convert("RGB").resize((384, 256), Image.Resampling.BILINEAR)
    target_image = Image.fromarray((target.astype(np.uint8) * 255)).resize(
        (384, 256), Image.Resampling.NEAREST
    ).convert("RGB")
    prediction_image = Image.fromarray((prediction.astype(np.uint8) * 255)).resize(
        (384, 256), Image.Resampling.NEAREST
    ).convert("RGB")
    panel = Image.new("RGB", (1152, 286), "white")
    panel.paste(image, (0, 30))
    panel.paste(target_image, (384, 30))
    panel.paste(prediction_image, (768, 30))
    ImageDraw.Draw(panel).text(
        (8, 8), f"{sample_id} | image / target / prediction | Dice={dice:.4f}", fill="black"
    )
    return panel


def evaluate_test(model, root, manifest, threshold, image_size, device, gallery_dir):
    total = [0, 0, 0, 0]
    metric_names = ("Dice", "pixel_IoU", "mIoU", "precision", "recall")
    per_image = {key: [] for key in metric_names}
    hd95_values = []
    normalized_hd95 = []
    hd95_undefined = 0
    latencies = []
    worst = []
    for record in records_for_split(manifest, "test"):
        target = read_class_id_mask(root / record.mask).astype(bool)
        probability, latency = infer_probability(
            model, root / record.image, target.shape, image_size, device
        )
        prediction = probability >= threshold
        values = counts(prediction, target)
        metrics = binary_metrics(*values)
        total = [a + b for a, b in zip(total, values)]
        for key in metric_names:
            per_image[key].append(metrics[key])
        hd95 = efficient_hd95(prediction, target)
        if hd95 is None:
            hd95_undefined += 1
        else:
            hd95_values.append(hd95)
            normalized_hd95.append(hd95 / float(np.hypot(*target.shape)))
        latencies.append(latency)
        worst.append((metrics["Dice"], record.sample_id, root / record.image, target, prediction))
        worst = sorted(worst, key=lambda item: item[0])[:8]
    gallery_dir.mkdir(parents=True, exist_ok=True)
    for rank, (dice, sample_id, image_path, target, prediction) in enumerate(worst, start=1):
        gallery_panel(image_path, target, prediction, sample_id, dice).save(
            gallery_dir / f"worst_{rank:02d}_{sample_id}.png"
        )
    return {
        "images": len(per_image["Dice"]),
        "threshold": threshold,
        "dataset_level": binary_metrics(*total),
        "mean_per_image": {key: float(np.mean(values)) for key, values in per_image.items()},
        "median_per_image": {key: float(np.median(values)) for key, values in per_image.items()},
        "HD95_pixels_mean": float(np.mean(hd95_values)) if hd95_values else None,
        "HD95_pixels_median": float(np.median(hd95_values)) if hd95_values else None,
        "HD95_normalized_diagonal_mean": float(np.mean(normalized_hd95)) if normalized_hd95 else None,
        "HD95_valid_images": len(hd95_values),
        "HD95_undefined_images": hd95_undefined,
        "model_latency_ms_median": statistics.median(latencies) * 1000,
        "model_latency_ms_p90": float(np.percentile(latencies, 90)) * 1000,
        "model_latency_ms_p95": float(np.percentile(latencies, 95)) * 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    audit = validate_genuine_mask_dataset(args.dataset_root, args.manifest)
    manifest = load_genuine_manifest(args.manifest)
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if checkpoint.get("manifest_sha256") != manifest_hash:
        raise ValueError("Checkpoint and evaluation manifest differ")
    image_size = tuple(map(int, checkpoint["preprocessing"]["image_size"]))
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "phase3c_isic2016_dino_unet_inspired_evaluation",
            "architecture_label": "Dino U-Net-inspired MPS adaptation",
            "dataset": manifest["dataset"],
            "manifest_sha256": manifest_hash,
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "calibration_images": len(manifest["splits"]["calibration"]),
            "official_test_images": len(manifest["splits"]["test"]),
            "threshold_selection": "calibration mean per-image Dice only",
            "test_used_for_selection": False,
            "image_size": list(image_size),
            "device": str(device),
            "uploads_enabled": False,
        },
        job_type="evaluation",
    )
    args.output_dir.mkdir(parents=True)
    try:
        threshold, calibration = calibrate_threshold(
            model, args.dataset_root, manifest, image_size, device
        )
        test = evaluate_test(
            model,
            args.dataset_root,
            manifest,
            threshold,
            image_size,
            device,
            args.output_dir / "gallery",
        )
        test["total_parameters"] = total_parameters
        test["trainable_parameters"] = trainable_parameters
        test["peak_mps_driver_bytes"] = (
            int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None
        )
        result = {
            "status": "completed_locked_official_test_evaluation",
            "audit_status": audit["status"],
            "calibration": calibration,
            "test": test,
            "wandb_url": getattr(tracker._run, "url", None),
        }
        (args.output_dir / "metrics.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        tracker.log({"calibration": calibration["selected"], "test": test})
        tracker.update_summary({"calibration": calibration["selected"], "test": test})
        print(json.dumps(result, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
