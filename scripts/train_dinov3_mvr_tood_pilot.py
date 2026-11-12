#!/usr/bin/env python3
"""Train a matched FCOS control or lightweight TOOD-inspired head."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.dinov3_detector import (  # noqa: E402
    DINOv3FCOSHead,
    annotations_to_ground_truth,
    build_fcos_targets,
    choose_device,
)
from forestpersons.dinov3_tood import LightweightTOODHead, tood_parameter_groups  # noqa: E402
from scripts.train_dinov3_detector_head import (  # noqa: E402
    fcos_box_loss,
    fcos_centerness_loss,
    sigmoid_focal_loss,
)
from scripts.train_dinov3_mvr_roi_refiner import (  # noqa: E402
    DEFAULT_DETECTOR,
    DEFAULT_MANIFEST,
    DEFAULT_PROJECT,
    DEFAULT_ROOT,
    extract_full_mvr,
    load_frozen_detector,
    load_samples,
)


DEFAULT_OUTPUT = DEFAULT_PROJECT / "outputs/dinov3_mvr/tood_pilot"


def make_head(arm: str, source: DINOv3FCOSHead) -> nn.Module:
    if arm == "control":
        head = DINOv3FCOSHead()
        head.load_state_dict(copy.deepcopy(source.state_dict()), strict=True)
        return head
    if arm == "tood":
        return LightweightTOODHead.from_fcos(source)
    raise ValueError(f"Unsupported arm: {arm}")


def save_checkpoint(path: Path, head: nn.Module, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({**payload, "head_state": head.state_dict()}, temporary)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("control", "tood"), required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--detector-checkpoint", type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-images", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--box-loss-weight", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.75)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--device", default="mps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = DEFAULT_OUTPUT / f"train400_{args.arm}_e2_seed{args.seed}"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = choose_device(args.device)
    samples = load_samples(args.root, args.manifest, args.max_images)
    processor, backbone, detector = load_frozen_detector(args.detector_checkpoint, device)
    head = make_head(args.arm, detector.fcos).to(device)
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    history = []
    peak_driver = 0
    total_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(samples)))
        random.Random(args.seed + epoch).shuffle(order)
        totals = {name: 0.0 for name in ("loss", "classification", "box", "centerness")}
        positives = fallbacks = overwrites = 0
        epoch_started = time.perf_counter()
        head.train()
        for step, sample_index in enumerate(order, start=1):
            sample = samples[sample_index]
            with Image.open(sample.image_path) as handle:
                image = handle.convert("RGB")
            ground_truth = annotations_to_ground_truth(sample.annotations)
            with torch.inference_mode():
                features, info, _ = extract_full_mvr(
                    image, processor, backbone, detector, device, args.short_side
                )
            # Tensors created under inference_mode cannot be saved by the
            # trainable head's autograd graph.  Clone outside that context to
            # create an ordinary, detached leaf while keeping the extractor frozen.
            features = features.detach().clone()
            classification, box_targets, centerness, positive, stats = build_fcos_targets(
                ground_truth, info
            )
            classification = classification.to(device)
            box_targets = box_targets.to(device)
            centerness = centerness.to(device)
            positive = positive.to(device)
            optimizer.zero_grad(set_to_none=True)
            class_logits, raw_box, center_logits = head(features)
            classification_loss = sigmoid_focal_loss(
                class_logits.reshape(-1), classification.reshape(-1),
                alpha=args.focal_alpha, gamma=args.focal_gamma,
            )
            box_loss = fcos_box_loss(raw_box, box_targets, positive)
            center_loss, _ = fcos_centerness_loss(
                center_logits, centerness, raw_box, box_targets, positive,
            )
            loss = classification_loss + args.box_loss_weight * box_loss + center_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(head.parameters(), args.gradient_clip)
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError("Nonfinite gradient norm")
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            totals["classification"] += float(classification_loss.detach().cpu())
            totals["box"] += float(box_loss.detach().cpu())
            totals["centerness"] += float(center_loss.detach().cpu())
            positives += int(positive.sum().item())
            fallbacks += int(stats["center_fallbacks"])
            overwrites += int(stats["multi_gt_overwrites"])
            if device.type == "mps":
                peak_driver = max(peak_driver, int(torch.mps.driver_allocated_memory()))
            if step == 1 or step % 50 == 0 or step == len(order):
                print(json.dumps({"arm": args.arm, "epoch": epoch, "step": step,
                                  "total": len(order), "loss": float(loss.detach().cpu())}), flush=True)
        row = {
            "epoch": epoch, "optimizer_steps": len(order),
            **{name: value / len(order) for name, value in totals.items()},
            "positive_cells": positives, "center_fallbacks": fallbacks,
            "multi_gt_overwrites": overwrites,
            "runtime_seconds": time.perf_counter() - epoch_started,
        }
        history.append(row); print(json.dumps(row), flush=True)
        save_checkpoint(args.output_dir / f"epoch_{epoch}.pt", head, {
            "experiment": "full_mvr_tood_pilot", "arm": args.arm,
            "source_detector_checkpoint": str(args.detector_checkpoint.resolve()),
            "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "history": history,
        })
    final = args.output_dir / "head.pt"
    parameter_counts = (
        tood_parameter_groups(head) if isinstance(head, LightweightTOODHead)
        else {"total": sum(p.numel() for p in head.parameters()), "tood_specific": 0,
              "reused_fcos": sum(p.numel() for p in head.parameters())}
    )
    payload = {
        "experiment": "full_mvr_tood_pilot", "arm": args.arm,
        "source_detector_checkpoint": str(args.detector_checkpoint.resolve()),
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "history": history, "parameter_counts": parameter_counts,
    }
    save_checkpoint(final, head, payload)
    summary = {
        **payload, "checkpoint": str(final), "images": len(samples),
        "runtime_seconds": time.perf_counter() - total_started,
        "peak_mps_driver_memory_bytes": peak_driver if device.type == "mps" else None,
        "frozen_backbone_readout_fcos_trainable_parameters": 0,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
