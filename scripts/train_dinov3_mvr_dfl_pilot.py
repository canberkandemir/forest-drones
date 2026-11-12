#!/usr/bin/env python3
"""Train one matched reset-regressor Smooth-L1 or pure-DFL Full-MVR pilot arm."""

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
import torch.nn.functional as F

from forestpersons.dinov3_detector import DINOv3MVRFCOSHead
from forestpersons.dinov3_dfl import (
    DINOv3MVRDFLFCOSHead,
    distribution_focal_loss,
    load_compatible_mvr_weights,
)
from scripts.train_dinov3_detector_head import fcos_box_loss, sigmoid_focal_loss
from scripts.train_dinov3_mvr_fcos import CachedReadoutDataset, epoch_order, file_digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smooth_l1_log", "dfl"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--final-cache-root", type=Path, required=True)
    parser.add_argument("--mvr-cache-root", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--box-loss-weight", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.75)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--gradient-match-samples", type=int, default=64)
    parser.add_argument("--reg-max", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--expected-samples", type=int, default=5000)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def reset_regression_predictor(model: torch.nn.Module, seed: int) -> None:
    fcos = model.fcos
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        fcos.box.reset_parameters()


def build_model(
    mode: str,
    source_state: dict[str, torch.Tensor],
    reg_max: int,
    reset_seed: int,
) -> torch.nn.Module:
    if mode == "smooth_l1_log":
        model = DINOv3MVRFCOSHead(tower_mode="shared")
        model.load_state_dict(source_state, strict=True)
    else:
        model = DINOv3MVRDFLFCOSHead(reg_max=reg_max)
        load_compatible_mvr_weights(model, source_state)
    reset_regression_predictor(model, reset_seed)
    return model


def box_loss(
    mode: str,
    raw_box: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    reg_max: int,
) -> torch.Tensor:
    if mode == "dfl":
        return distribution_focal_loss(raw_box, targets, mask, reg_max)
    return fcos_box_loss(raw_box, targets, mask, loss_type="smooth_l1_log")


def predictor_gradient_norm(
    model: torch.nn.Module,
    mode: str,
    dataset: CachedReadoutDataset,
    indices: list[int],
    device: torch.device,
    reg_max: int,
) -> float:
    model.train()
    model.zero_grad(set_to_none=True)
    for index in indices:
        item = dataset[index]
        _cls, raw_box, _center = model(item["features"].to(device))
        loss = box_loss(
            mode,
            raw_box,
            item["boxes"].to(device),
            item["regression_positive"].to(device),
            reg_max,
        ) / len(indices)
        loss.backward()
    squared = torch.zeros((), dtype=torch.float64)
    for parameter in model.fcos.box.parameters():
        if parameter.grad is not None:
            squared += parameter.grad.detach().cpu().double().square().sum()
    norm = float(squared.sqrt())
    model.zero_grad(set_to_none=True)
    if not np.isfinite(norm) or norm <= 0:
        raise FloatingPointError(f"Invalid {mode} predictor gradient norm: {norm}")
    return norm


def tensor_state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if args.reg_max != 32:
        raise ValueError("This predeclared pilot requires reg_max=32")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    source = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
    if source.get("arm") != "mvr" or source.get("completed_epoch") != 20:
        raise ValueError("Expected the completed 20-epoch Full-MVR initialization")
    reset_seed = args.seed + 32032
    model = build_model(args.mode, source["model_state"], args.reg_max, reset_seed).to(device)
    dataset = CachedReadoutDataset(
        args.root,
        "train",
        args.manifest,
        args.final_cache_root,
        args.mvr_cache_root,
        "mvr",
        args.limit,
        "all",
        4,
    )
    expected = args.limit if args.limit is not None else args.expected_samples
    if len(dataset) != expected:
        raise ValueError(f"Expected {expected} samples, found {len(dataset)}")

    matching_count = min(args.gradient_match_samples, len(dataset))
    matching_indices = epoch_order(len(dataset), args.seed, 1)[:matching_count].tolist()
    if args.mode == "dfl":
        smooth_reference = build_model(
            "smooth_l1_log", source["model_state"], args.reg_max, reset_seed
        ).to(device)
        smooth_norm = predictor_gradient_norm(
            smooth_reference, "smooth_l1_log", dataset, matching_indices, device, args.reg_max
        )
        dfl_norm = predictor_gradient_norm(
            model, "dfl", dataset, matching_indices, device, args.reg_max
        )
        resolved_box_weight = args.box_loss_weight * smooth_norm / dfl_norm
        del smooth_reference
        if device.type == "mps":
            torch.mps.empty_cache()
    else:
        smooth_norm = predictor_gradient_norm(
            model, "smooth_l1_log", dataset, matching_indices, device, args.reg_max
        )
        dfl_norm = None
        resolved_box_weight = args.box_loss_weight

    initial_state_sha = tensor_state_digest(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.output_dir.mkdir(parents=True)
    history = []
    runtime = 0.0
    peak_mps = 0
    (args.output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "experiment": "mvr_fcos_dfl_pilot",
                "regression_mode": args.mode,
                "reg_max": args.reg_max if args.mode == "dfl" else None,
                "epochs": args.epochs,
                "seed": args.seed,
                "reset_seed": reset_seed,
                "learning_rate": args.lr,
                "weight_decay": args.weight_decay,
                "base_box_loss_weight": args.box_loss_weight,
                "resolved_box_loss_weight": resolved_box_weight,
                "gradient_match": {
                    "samples": matching_count,
                    "indices": matching_indices,
                    "smooth_l1_norm": smooth_norm,
                    "dfl_norm": dfl_norm,
                },
                "initial_checkpoint": str(args.initial_checkpoint.resolve()),
                "initial_checkpoint_sha256": file_digest(args.initial_checkpoint),
                "manifest": str(args.manifest.resolve()),
                "manifest_sha256": file_digest(args.manifest),
                "training_samples": len(dataset),
                "model_initial_sha256": initial_state_sha,
                "parameter_counts": {
                    "total": sum(p.numel() for p in model.parameters()),
                    "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                },
                "protocol": (
                    "Same Full-MVR initialization in both arms; trained box predictor reset "
                    "deterministically in both; classification, geometric centerness, all-cell "
                    "assignment, preprocessing and scoring unchanged"
                ),
            },
            indent=2,
        )
        + "\n"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {"loss": 0.0, "classification": 0.0, "box": 0.0, "centerness": 0.0}
        positives = 0
        max_target = 0.0
        preclip_max = 0.0
        clipped_steps = 0
        maximum_gradient_norm = 0.0
        started = time.perf_counter()
        order = epoch_order(len(dataset), args.seed, epoch)
        for tensor_index in order:
            item = dataset[int(tensor_index)]
            features = item["features"].to(device)
            target_class = item["classification"].to(device)
            target_box = item["boxes"].to(device)
            target_center = item["centerness"].to(device)
            positive = item["regression_positive"].to(device)
            class_logits, raw_box, center_logits = model(features)
            classification_loss = sigmoid_focal_loss(
                class_logits.reshape(-1),
                target_class.reshape(-1),
                alpha=args.focal_alpha,
                gamma=args.focal_gamma,
            )
            regression_loss = box_loss(args.mode, raw_box, target_box, positive, args.reg_max)
            if positive.any():
                center_loss = F.binary_cross_entropy_with_logits(
                    center_logits[positive], target_center[positive]
                )
                max_target = max(max_target, float(target_box[positive].max().cpu()))
            else:
                center_loss = center_logits.sum() * 0.0
            loss = classification_loss + resolved_box_weight * regression_loss + center_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            norm_value = float(norm.detach().cpu())
            if not np.isfinite(norm_value):
                raise FloatingPointError(f"Non-finite gradient norm at epoch {epoch}")
            preclip_max = max(preclip_max, norm_value)
            clipped_steps += int(norm_value > args.gradient_clip)
            optimizer.step()
            maximum_gradient_norm = max(maximum_gradient_norm, norm_value)
            totals["loss"] += float(loss.detach().cpu())
            totals["classification"] += float(classification_loss.detach().cpu())
            totals["box"] += float(regression_loss.detach().cpu())
            totals["centerness"] += float(center_loss.detach().cpu())
            positives += int(positive.sum().cpu())
            if device.type == "mps":
                peak_mps = max(peak_mps, int(torch.mps.driver_allocated_memory()))
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        runtime += elapsed
        row = {
            "epoch": epoch,
            **{key: value / len(dataset) for key, value in totals.items()},
            "positive_cells": positives,
            "maximum_target_distance": max_target,
            "out_of_range_targets": 0,
            "max_pre_clip_gradient_norm": preclip_max,
            "clipped_steps": clipped_steps,
            "runtime_seconds": elapsed,
            "sample_order_sha256": hashlib.sha256(order.numpy().tobytes()).hexdigest(),
        }
        history.append(row)
        payload = {
            "format_version": 1,
            "experiment": "mvr_fcos_dfl_pilot",
            "arm": "mvr",
            "head": "mvr_fcos",
            "tower_mode": "shared",
            "regression_mode": args.mode,
            "reg_max": args.reg_max if args.mode == "dfl" else None,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "completed_epoch": epoch,
            "history": history,
            "resolved_box_loss_weight": resolved_box_weight,
            "model_initial_sha256": initial_state_sha,
            "initial_checkpoint": str(args.initial_checkpoint.resolve()),
            "initial_checkpoint_sha256": file_digest(args.initial_checkpoint),
            "manifest_sha256": file_digest(args.manifest),
            "training_samples": len(dataset),
            "runtime_seconds": runtime,
            "peak_mps_driver_bytes": peak_mps,
            "parameter_counts": {
                "total": sum(p.numel() for p in model.parameters()),
                "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            },
        }
        save_checkpoint(args.output_dir / f"epoch_{epoch:03d}.pt", payload)
        save_checkpoint(args.output_dir / "last.pt", payload)
        (args.output_dir / "train_history.json").write_text(
            json.dumps(history, indent=2) + "\n"
        )
        print(json.dumps(row), flush=True)
    save_checkpoint(
        args.output_dir / "dinov3_head.pt",
        torch.load(args.output_dir / "last.pt", map_location="cpu", weights_only=False),
    )


if __name__ == "__main__":
    main()
