#!/usr/bin/env python3
"""Train matched fresh FCOS or DETR heads over a frozen trained Full-MVR readout."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forestpersons import ForestPersonsDataset
from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    annotations_to_ground_truth,
    build_fcos_targets,
    cache_path_for_file,
    load_feature_cache,
    load_mvr_feature_cache,
)
from forestpersons.dinov3_mvr_detr import DETRLoss, MVRDETRHead, load_and_freeze_mvr_readout, normalized_targets
from scripts.train_dinov3_detector_head import fcos_box_loss, fcos_centerness_loss, sigmoid_focal_loss


class CachedDetectionDataset:
    def __init__(self, root: Path, manifest: Path, final_cache: Path, mvr_cache: Path, limit: int | None = None) -> None:
        dataset = ForestPersonsDataset(root, split="train")
        by_id = {int(sample.image_id): sample for sample in dataset.samples}
        items = json.loads(manifest.read_text(encoding="utf-8"))["images"]
        self.samples = []
        for item in items:
            sample = by_id[int(item["image_id"])]
            if sample.file_name != item["file_name"]:
                raise ValueError(f"Manifest filename mismatch for image_id={item['image_id']}")
            self.samples.append(sample)
        if limit is not None:
            self.samples = self.samples[:limit]
        self.final_cache = final_cache
        self.mvr_cache = mvr_cache

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        final, info = load_feature_cache(cache_path_for_file(self.final_cache, sample.file_name))
        intermediate, mvr_info, layers = load_mvr_feature_cache(cache_path_for_file(self.mvr_cache, sample.file_name))
        if info != mvr_info or layers != (3, 6, 9):
            raise ValueError(f"MVR cache mismatch for {sample.file_name}")
        ground_truth = annotations_to_ground_truth(sample.annotations)
        classification, boxes, centerness, positive, stats = build_fcos_targets(ground_truth, info)
        return {
            "features": torch.cat((intermediate, final.unsqueeze(0)), dim=0),
            "detr_targets": normalized_targets(ground_truth, info),
            "classification": classification,
            "boxes": boxes,
            "centerness": centerness,
            "positive": positive,
            "stats": stats,
            "image_id": int(sample.image_id),
        }


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_readout(model: DINOv3MVRFCOSHead, checkpoint_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("arm") != "mvr":
        raise ValueError("Initialization checkpoint is not Full MVR")
    state = {key.removeprefix("readout."): value for key, value in checkpoint["model_state"].items() if key.startswith("readout.")}
    model.readout.load_state_dict(state, strict=True)
    for parameter in model.readout.parameters():
        parameter.requires_grad_(False)
    model.readout.eval()
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("fcos", "detr"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--final-cache-root", type=Path, required=True)
    parser.add_argument("--mvr-cache-root", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--expected-samples", type=int, default=5000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    if device.type == "mps":
        torch.mps.empty_cache()
    peak_mps_driver_bytes = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else 0

    if args.arm == "detr":
        model: torch.nn.Module = MVRDETRHead()
        source = load_and_freeze_mvr_readout(model, args.initial_checkpoint)
        criterion = DETRLoss().to(device)
    else:
        model = DINOv3MVRFCOSHead()
        source = load_frozen_readout(model, args.initial_checkpoint)
        criterion = None
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    dataset = CachedDetectionDataset(args.root, args.manifest, args.final_cache_root, args.mvr_cache_root, args.limit)
    if len(dataset) != args.expected_samples:
        raise ValueError(f"Expected {args.expected_samples} samples, found {len(dataset)}")

    args.output_dir.mkdir(parents=True)
    configuration = {
        "experiment": "frozen_full_mvr_detr_head_pilot",
        "arm": args.arm,
        "architecture": ({
            "input_dim": 384, "hidden_dim": 192, "decoder_layers": 3,
            "attention_heads": 6, "queries": 100, "dropout": 0.1,
            "matching_costs": {"classification": 1.0, "l1": 5.0, "giou": 2.0},
            "loss_weights": {"classification": 1.0, "l1": 5.0, "giou": 2.0, "no_object": 0.1},
            "nms": False,
        } if args.arm == "detr" else {"head": "canonical_shared_fcos", "nms": True}),
        "readout": "trained_full_mvr_frozen",
        "mvr_layers": [3, 6, 9, 12],
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": digest(args.manifest),
        "initial_checkpoint": str(args.initial_checkpoint.resolve()),
        "initial_checkpoint_sha256": digest(args.initial_checkpoint),
        "initial_checkpoint_epoch": source.get("completed_epoch"),
        "final_cache_root": str(args.final_cache_root.resolve()),
        "mvr_cache_root": str(args.mvr_cache_root.resolve()),
        "epochs": args.epochs, "samples": len(dataset), "seed": args.seed,
        "optimizer": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay,
        "gradient_clip": args.gradient_clip, "device": str(device),
        "parameter_counts": {
            "total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "frozen": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        },
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")

    history = []
    total_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.readout.eval()
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed + epoch))
        totals = {"loss": 0.0, "classification": 0.0, "box": 0.0, "giou": 0.0, "centerness": 0.0, "auxiliary": 0.0}
        positives = matches = clipped_steps = 0
        epoch_started = time.perf_counter()
        for index in order.tolist():
            item = dataset[index]
            features = item["features"].to(device)
            optimizer.zero_grad(set_to_none=True)
            if args.arm == "detr":
                output = model(features)
                loss_items = criterion(output, item["detr_targets"].to(device))
                loss = loss_items["total"]
                totals["classification"] += float(loss_items["classification"].detach().cpu())
                totals["box"] += float(loss_items["l1"].detach().cpu())
                totals["giou"] += float(loss_items["giou"].detach().cpu())
                totals["auxiliary"] += float(loss_items["auxiliary"].detach().cpu())
                matches += int(loss_items["matches"])
            else:
                class_logits, box_raw, center_logits = model(features)
                classification = sigmoid_focal_loss(class_logits.reshape(-1), item["classification"].to(device).reshape(-1), alpha=0.75, gamma=2.0)
                box = fcos_box_loss(box_raw, item["boxes"].to(device), item["positive"].to(device), loss_type="smooth_l1_log")
                center, _ = fcos_centerness_loss(center_logits, item["centerness"].to(device), box_raw, item["boxes"].to(device), item["positive"].to(device), target_type="geometry")
                loss = classification + 2.0 * box + center
                totals["classification"] += float(classification.detach().cpu())
                totals["box"] += float(box.detach().cpu())
                totals["centerness"] += float(center.detach().cpu())
                positives += int(item["positive"].sum())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch={epoch}, index={index}")
            loss.backward()
            if any(parameter.grad is not None for parameter in model.readout.parameters()):
                raise RuntimeError("Frozen MVR readout unexpectedly received gradients")
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.gradient_clip)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Non-finite gradient norm")
            clipped_steps += int(float(grad_norm) > args.gradient_clip)
            optimizer.step()
            if device.type == "mps":
                peak_mps_driver_bytes = max(
                    peak_mps_driver_bytes, int(torch.mps.driver_allocated_memory())
                )
            totals["loss"] += float(loss.detach().cpu())
        duration = time.perf_counter() - epoch_started
        row = {
            "epoch": epoch, "samples": len(dataset), "optimizer_steps": len(dataset),
            **{key: value / len(dataset) for key, value in totals.items()},
            "positive_cells": positives, "matches": matches, "clipped_steps": clipped_steps,
            "runtime_seconds": duration,
        }
        history.append(row)
        checkpoint = {
            "format_version": 1, "experiment": configuration["experiment"], "arm": args.arm,
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "completed_epoch": epoch, "configuration": configuration, "history": history,
            "runtime_seconds": time.perf_counter() - total_started,
            "peak_mps_driver_bytes": peak_mps_driver_bytes,
        }
        temporary = args.output_dir / "last.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(args.output_dir / "last.pt")
        print(json.dumps(row, sort_keys=True), flush=True)
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
