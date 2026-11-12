#!/usr/bin/env python3
"""Matched depth-12 versus depth-9 MVR-3 pilots on Forest and thermal data."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys

for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons import ForestPersonsDataset  # noqa: E402
from forestpersons.dinov3_depth import (  # noqa: E402
    DepthMVR3FCOS,
    DepthMVR3ThermalFCOS,
    extract_relative_mvr_features,
    extract_relative_mvr_features_from_tensor,
    load_dinov3_depth,
    relative_mvr_layers,
)
from forestpersons.dinov3_detector import (  # noqa: E402
    build_fcos_targets,
    decode_fcos_predictions,
    image_to_tensor,
    resize_to_patch_grid,
)
from forestpersons.evaluation import (  # noqa: E402
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from scripts.evaluate_dinov3_mvr_fcos import THRESHOLDS  # noqa: E402
from scripts.run_rgbtdroneperson_fusion_pilot import (  # noqa: E402
    _filter_ignore,
    _ground_truth,
    _group,
    _records_for_role,
    state_digest,
)
from scripts.run_rgbtdroneperson_thermal_highres_pilot import _ignore_grid  # noqa: E402
from scripts.run_rgbtdroneperson_thermal_tiling_pilot import _metrics as thermal_metrics  # noqa: E402
from scripts.train_dinov3_detector_head import fcos_box_loss, sigmoid_focal_loss  # noqa: E402
from scripts.train_dinov3_lora_fcos import OnlineForestPersonsDataset  # noqa: E402
from scripts.train_dinov3_mvr_fcos import epoch_order, file_digest  # noqa: E402


DATA_ROOT = Path("/Users/canberk/Desktop/LogXY")
FOREST_ROOT = DATA_ROOT / "data"
FOREST_TRAIN = DATA_ROOT / "outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json"
FOREST_CALIBRATION = DATA_ROOT / "outputs/subsets/forestpersons_val_fusion_calibration_200_seed20261015_manifest.json"
FOREST_VAL = DATA_ROOT / "outputs/subsets/forestpersons_val_600_seed20261010_manifest.json"
FOREST_HOLDOUT = DATA_ROOT / "outputs/subsets/forestpersons_val_fusion_independent_1200_seed20261015_manifest.json"
THERMAL_PREPARED = DATA_ROOT / "outputs/rgbtdroneperson/thermal_highres_stride8_full_train_20261105/prepared"
OUTPUT_ROOT = DATA_ROOT / "outputs/phase5/depth12_vs_depth9_mvr3_20261105"


def collect_forest_samples(root: Path, manifest_path: Path) -> list[Any]:
    """Resolve an arbitrary ForestPersons manifest without assuming val600 size."""
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    items = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    samples = []
    seen: set[int] = set()
    for item in items:
        image_id = int(item["image_id"])
        if image_id in seen:
            raise ValueError(f"Duplicate image_id {image_id} in {manifest_path}")
        seen.add(image_id)
        sample = by_id[image_id]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Filename mismatch for image_id {image_id}")
        samples.append(sample)
    return samples


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def mps_memory(device: torch.device) -> int | None:
    return int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None


def atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _forest_loss(model: DepthMVR3FCOS, item: dict[str, Any], processor: Any,
                 backbone: torch.nn.Module, device: torch.device, depth: int):
    with torch.no_grad():
        features, info = extract_relative_mvr_features(
            item["image"], processor, backbone, device, depth=depth,
        )
    targets = build_fcos_targets(item["ground_truth"], info)
    classification, boxes, centerness, positive, stats = targets
    classification, boxes, centerness, positive = (
        value.to(device) for value in (classification, boxes, centerness, positive)
    )
    logits, raw_box, center_logits = model(features)
    classification_loss = sigmoid_focal_loss(
        logits.reshape(-1), classification.reshape(-1), alpha=0.75, gamma=2.0,
    )
    box_loss = fcos_box_loss(raw_box, boxes, positive)
    center_loss = (
        F.binary_cross_entropy_with_logits(center_logits[positive], centerness[positive])
        if positive.any() else center_logits.sum() * 0.0
    )
    total = classification_loss + 2.0 * box_loss + center_loss
    return total, {
        "classification": classification_loss, "box": box_loss,
        "centerness": center_loss, "total": total,
    }, stats


def _thermal_inputs(record: dict[str, Any], processor: Any, backbone: torch.nn.Module,
                    device: torch.device, depth: int):
    with Image.open(record["thermal_path"]) as opened:
        image = opened.convert("L").convert("RGB")
    resized, info = resize_to_patch_grid(image, 672)
    tensor = image_to_tensor(resized, processor, device)
    with torch.no_grad():
        features, _ = extract_relative_mvr_features_from_tensor(
            tensor, info, backbone, depth=depth,
        )
    return tensor, features, info


def _thermal_loss(model: DepthMVR3ThermalFCOS, record: dict[str, Any], processor: Any,
                  backbone: torch.nn.Module, device: torch.device, depth: int):
    image, features, info = _thermal_inputs(record, processor, backbone, device, depth)
    outputs = model(image, features)
    targets = build_fcos_targets(
        record["human_boxes"], info, stride=8,
        grid_height=outputs[0].shape[0], grid_width=outputs[0].shape[1],
    )
    classification, boxes, centerness, positive, stats = targets
    classification, boxes, centerness, positive = (
        value.to(device) for value in (classification, boxes, centerness, positive)
    )
    ignored = _ignore_grid(record["ignore_boxes"], info).to(device)
    valid = (~ignored) | positive
    classification_loss = sigmoid_focal_loss(
        outputs[0][valid], classification[valid], alpha=0.75, gamma=2.0,
    )
    box_loss = fcos_box_loss(outputs[1], boxes, positive)
    center_loss = (
        F.binary_cross_entropy_with_logits(outputs[2][positive], centerness[positive])
        if positive.any() else outputs[2].sum() * 0.0
    )
    total = classification_loss + 2.0 * box_loss + center_loss
    return total, {
        "classification": classification_loss, "box": box_loss,
        "centerness": center_loss, "total": total,
    }, stats


def _new_model(dataset: str, seed: int, device: torch.device):
    torch.manual_seed(seed)
    model = DepthMVR3FCOS() if dataset == "forest" else DepthMVR3ThermalFCOS()
    return model.to(device)


def _records(dataset: str, args: argparse.Namespace):
    if dataset == "forest":
        return OnlineForestPersonsDataset(args.root, "train", args.train_manifest)
    manifest = json.loads((args.thermal_prepared / "manifest.json").read_text())
    return _records_for_role(manifest, "full_train")


def train(args: argparse.Namespace) -> None:
    output = args.output_dir
    if output.exists() and not args.resume:
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    processor, backbone = load_dinov3_depth(device, args.depth)
    model = _new_model(args.dataset, args.seed, device).train()
    initial_digest = state_digest(model.state_dict())
    records = _records(args.dataset, args)
    expected = 5000 if args.dataset == "forest" else 4685
    if len(records) != expected:
        raise ValueError(f"expected {expected} training records, got {len(records)}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    latest = output / "latest.pt"
    history, completed, optimizer_steps, runtime = [], 0, 0, 0.0
    if args.resume:
        payload = torch.load(latest, map_location="cpu", weights_only=False)
        if payload["dataset"] != args.dataset or payload["depth"] != args.depth:
            raise ValueError("resume identity mismatch")
        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        history = payload["history"]
        completed = int(payload["completed_epochs"])
        optimizer_steps = int(payload["optimizer_steps"])
        runtime = float(payload["runtime_seconds"])
        if payload["initial_state_sha256"] != initial_digest:
            raise ValueError("resume initialization mismatch")
    elif latest.exists():
        raise FileExistsError(latest)
    config = {
        "dataset": args.dataset, "depth": args.depth,
        "relative_layers": list(relative_mvr_layers(args.depth)),
        "epochs": args.epochs, "gradient_accumulation": 4,
        "short_side": 672, "lr": 3e-4, "weight_decay": 1e-4,
        "box_loss_weight": 2.0, "focal_alpha": 0.75, "focal_gamma": 2.0,
        "gradient_clip": 5.0, "seed": args.seed,
        "train_count": len(records), "initial_state_sha256": initial_digest,
        "train_manifest": str(args.train_manifest.resolve()) if args.dataset == "forest" else str((args.thermal_prepared / "manifest.json").resolve()),
        "backbone_frozen": True, "fp32": True,
    }
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    peak = mps_memory(device) or 0
    optimizer.zero_grad(set_to_none=True)
    stop = False
    for epoch in range(completed, args.epochs):
        if args.dataset == "forest":
            order = epoch_order(len(records), args.seed, epoch + 1).tolist()
            keys = [f"{records.samples[i].image_id}\t{records.samples[i].file_name}" for i in order]
        else:
            order = list(range(len(records))); random.Random(args.seed + epoch).shuffle(order)
            keys = [records[i]["uid"] for i in order]
        totals: dict[str, float] = defaultdict(float)
        positives = fallbacks = processed = steps_epoch = 0
        started = time.perf_counter()
        for position, index in enumerate(order, start=1):
            item = records[index]
            if args.dataset == "forest":
                loss, parts, stats = _forest_loss(model, item, processor, backbone, device, args.depth)
            else:
                loss, parts, stats = _thermal_loss(model, item, processor, backbone, device, args.depth)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at image {position}")
            (loss / 4).backward(); processed += 1
            for name, value in parts.items(): totals[name] += float(value.detach().cpu())
            positives += int(stats["positive_cells"]); fallbacks += int(stats["center_fallbacks"])
            if position % 4 == 0 or position == len(order):
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if not torch.isfinite(norm): raise FloatingPointError("non-finite gradients")
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1; steps_epoch += 1
                if args.max_optimizer_steps and optimizer_steps >= args.max_optimizer_steps:
                    stop = True
            peak = max(peak, mps_memory(device) or 0)
            if stop: break
            if position % 500 == 0: print(f"{args.dataset} depth{args.depth} epoch{epoch+1} {position}/{len(order)}", flush=True)
        synchronize(device)
        elapsed = time.perf_counter() - started; runtime += elapsed
        row = {
            "epoch": epoch + 1, "processed_images": processed,
            "epoch_complete": processed == len(order), "optimizer_steps_epoch": steps_epoch,
            "optimizer_steps_total": optimizer_steps, "positive_cells": positives,
            "center_fallbacks": fallbacks, "runtime_seconds": elapsed,
            "images_per_second": processed / elapsed, "peak_mps_driver_bytes": peak,
            "order_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
            **{name: value / processed for name, value in totals.items()},
        }
        history.append(row)
        payload = {
            "format_version": 1, "experiment": "phase5_depth_mvr3",
            "dataset": args.dataset, "depth": args.depth,
            "relative_layers": list(relative_mvr_layers(args.depth)),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state": optimizer.state_dict(), "completed_epochs": epoch + 1,
            "optimizer_steps": optimizer_steps, "history": history,
            "runtime_seconds": runtime, "peak_mps_driver_bytes": peak,
            "initial_state_sha256": initial_digest, "config": config,
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "backbone_parameters": sum(p.numel() for p in backbone.parameters()),
            "smoke_or_estimate": bool(args.max_optimizer_steps),
        }
        atomic_save(payload, latest)
        atomic_save(payload, output / f"epoch_{epoch + 1:03d}.pt")
        (output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        if stop: break
    final_payload = torch.load(latest, map_location="cpu", weights_only=False)
    atomic_save(final_payload, output / ("smoke.pt" if args.max_optimizer_steps else "final.pt"))


def _load_trained(path: Path, device: torch.device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    depth = int(payload["depth"]); dataset = payload["dataset"]
    processor, backbone = load_dinov3_depth(device, depth)
    model = _new_model(dataset, int(payload["config"]["seed"]), device).eval()
    model.load_state_dict(payload["model_state"], strict=True)
    return payload, processor, backbone, model


def _predict_forest(samples, processor, backbone, model, device, depth):
    predictions, by_image, gt_by_image, elapsed = [], {}, {}, 0.0
    peak = mps_memory(device) or 0
    with torch.inference_mode():
        for sample in samples:
            with Image.open(sample.image_path) as opened: image = opened.convert("RGB")
            started = time.perf_counter()
            features, info = extract_relative_mvr_features(image, processor, backbone, device, depth=depth)
            outputs = model(features)
            decoded = decode_fcos_predictions(*outputs, info, 0.001, 0.5, 300)
            synchronize(device); elapsed += time.perf_counter() - started
            rows = [EvaluationPrediction(int(sample.image_id), row["box"], row["confidence"]) for row in decoded]
            predictions.extend(rows); by_image[int(sample.image_id)] = rows
            gt_by_image[int(sample.image_id)] = annotations_to_eval_ground_truth(int(sample.image_id), sample.annotations)
            peak = max(peak, mps_memory(device) or 0)
    return predictions, by_image, gt_by_image, elapsed, peak


def _forest_fixed_metrics(gt_by_image, pred_by_image, threshold):
    ids = list(gt_by_image)
    gt = [row for values in gt_by_image.values() for row in values]
    predictions = [row for values in pred_by_image.values() for row in values]
    coco = evaluate_coco_style(gt, predictions, ids)
    custom = evaluate_custom_metrics(gt_by_image, pred_by_image, ids, threshold, 0.5)
    return {
        "images": len(ids), "gt": len(gt), "threshold": threshold,
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"],
        "recall": custom["overall"]["recall"], "precision": custom["overall"]["precision"],
        "FP_per_image": custom["false_positives_per_image"],
        "R20": custom["by_visibility"].get("20", {}).get("recall", 0.0),
        "R40": custom["by_visibility"].get("40", {}).get("recall", 0.0),
        "R70": custom["by_visibility"].get("70", {}).get("recall", 0.0),
        "R100": custom["by_visibility"].get("100", {}).get("recall", 0.0),
    }


def _predict_thermal(records, processor, backbone, model, device, depth):
    predictions, elapsed = [], 0.0; peak = mps_memory(device) or 0
    with torch.inference_mode():
        for record in records:
            started = time.perf_counter()
            image, features, info = _thermal_inputs(record, processor, backbone, device, depth)
            outputs = model(image, features)
            decoded = decode_fcos_predictions(*outputs, info, 0.001, 0.5, 300, stride=8)[:100]
            synchronize(device); elapsed += time.perf_counter() - started
            predictions.extend(EvaluationPrediction(record["image_id"], row["box"], row["confidence"]) for row in decoded)
            peak = max(peak, mps_memory(device) or 0)
    return _filter_ignore(predictions, records), elapsed, peak


def _benchmark(dataset, payload, processor, backbone, model, device, sample):
    depth = int(payload["depth"])
    def run_once():
        if dataset == "forest":
            with Image.open(sample.image_path) as opened: image = opened.convert("RGB")
            features, info = extract_relative_mvr_features(image, processor, backbone, device, depth=depth)
            outputs = model(features); decode_fcos_predictions(*outputs, info, 0.001, 0.5, 300)
        else:
            image, features, info = _thermal_inputs(sample, processor, backbone, device, depth)
            outputs = model(image, features); decode_fcos_predictions(*outputs, info, 0.001, 0.5, 300, stride=8)[:100]
        synchronize(device)
    with torch.inference_mode():
        for _ in range(3): run_once()
        values = []
        for _ in range(12):
            started = time.perf_counter(); run_once(); values.append(time.perf_counter() - started)
    return {
        "median_ms": statistics.median(values) * 1000,
        "p95_ms": float(np.percentile(values, 95)) * 1000,
        "fps": 1.0 / statistics.median(values),
        "peak_mps_driver_bytes": mps_memory(device),
    }


def evaluate(args: argparse.Namespace) -> None:
    if args.output_dir.exists(): raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    checkpoint_paths = {9: args.depth9_checkpoint, 12: args.depth12_checkpoint}
    results = {}
    if args.dataset == "forest":
        splits = {
            "calibration200": collect_forest_samples(args.root, args.calibration_manifest),
            "val600": collect_forest_samples(args.root, args.val_manifest),
            "holdout1200": collect_forest_samples(args.root, args.holdout_manifest),
        }
        for depth, checkpoint in checkpoint_paths.items():
            payload, processor, backbone, model = _load_trained(checkpoint, device)
            arm = f"depth{depth}"
            split_data = {}
            threshold = None
            for split, samples in splits.items():
                predictions, pred_by, gt_by, elapsed, peak = _predict_forest(samples, processor, backbone, model, device, depth)
                if split == "calibration200":
                    sweep = evaluate_confidence_sweep(gt_by, pred_by, list(gt_by), THRESHOLDS, 0.5, (0.425,))
                    chosen = sweep["matched_false_positive_budgets"]["0.425"]
                    if chosen is None: raise RuntimeError(f"no calibration threshold for {arm}")
                    threshold = float(chosen["confidence_threshold"])
                    (args.output_dir / f"{arm}_calibration_sweep.json").write_text(json.dumps(sweep, indent=2) + "\n")
                split_data[split] = {
                    "metrics": None if threshold is None else _forest_fixed_metrics(gt_by, pred_by, threshold),
                    "seconds": elapsed, "seconds_per_image": elapsed / len(samples), "peak_mps_driver_bytes": peak,
                }
                (args.output_dir / f"{arm}_{split}_predictions_coco.json").write_text(json.dumps(predictions_to_coco_results(predictions)) + "\n")
            benchmark = _benchmark("forest", payload, processor, backbone, model, device, splits["val600"][0])
            results[arm] = {"checkpoint": str(checkpoint.resolve()), "threshold": threshold, "splits": split_data, "benchmark": benchmark,
                            "trainable_parameters": payload["trainable_parameters"], "backbone_parameters": payload["backbone_parameters"], "training": payload["history"]}
    else:
        manifest = json.loads((args.thermal_prepared / "manifest.json").read_text())
        calibration = _records_for_role(manifest, "calibration")
        evaluation_records = _records_for_role(manifest, "evaluation_filtered")
        for depth, checkpoint in checkpoint_paths.items():
            payload, processor, backbone, model = _load_trained(checkpoint, device); arm = f"depth{depth}"
            calibration_predictions, calibration_seconds, _ = _predict_thermal(calibration, processor, backbone, model, device, depth)
            sweep = evaluate_confidence_sweep(_group(_ground_truth(calibration)), _group(calibration_predictions), [row["image_id"] for row in calibration], THRESHOLDS, 0.5, (0.425,))
            chosen = sweep["matched_false_positive_budgets"]["0.425"]
            if chosen is None: raise RuntimeError(f"no thermal calibration threshold for {arm}")
            threshold = float(chosen["confidence_threshold"])
            predictions, elapsed, peak = _predict_thermal(evaluation_records, processor, backbone, model, device, depth)
            metrics = thermal_metrics(evaluation_records, predictions, threshold)
            benchmark = _benchmark("thermal", payload, processor, backbone, model, device, evaluation_records[0])
            (args.output_dir / f"{arm}_calibration_sweep.json").write_text(json.dumps(sweep, indent=2) + "\n")
            (args.output_dir / f"{arm}_val1172_predictions.json").write_text(json.dumps([{"image_id": row.image_id, "bbox_xyxy": row.box, "score": row.confidence} for row in predictions]) + "\n")
            results[arm] = {"checkpoint": str(checkpoint.resolve()), "threshold": threshold, "metrics": metrics,
                            "calibration_seconds": calibration_seconds, "evaluation_seconds": elapsed,
                            "seconds_per_image": elapsed / len(evaluation_records), "peak_mps_driver_bytes": peak,
                            "benchmark": benchmark, "trainable_parameters": payload["trainable_parameters"],
                            "backbone_parameters": payload["backbone_parameters"], "training": payload["history"],
                            "quality_nms": "not evaluated: predictor was trained on the established model's fused-feature distribution"}
    (args.output_dir / "summary.json").write_text(json.dumps({"dataset": args.dataset, "results": results}, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def _forest_maps_from_saved(path: Path, samples):
    raw = json.loads(path.read_text()); pred_by = defaultdict(list)
    for row in raw:
        x, y, w, h = row["bbox"]
        pred_by[int(row["image_id"])].append(EvaluationPrediction(int(row["image_id"]), [x, y, x + w, y + h], float(row["score"])))
    gt_by = {int(sample.image_id): annotations_to_eval_ground_truth(int(sample.image_id), sample.annotations) for sample in samples}
    return gt_by, dict(pred_by)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__); sub = root.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", choices=("forest", "thermal"), required=True)
    common.add_argument("--device", choices=("mps", "cpu"), default="mps")
    common.add_argument("--root", type=Path, default=FOREST_ROOT)
    common.add_argument("--thermal-prepared", type=Path, default=THERMAL_PREPARED)
    train_p = sub.add_parser("train", parents=[common]); train_p.add_argument("--depth", type=int, choices=(9, 12), required=True)
    train_p.add_argument("--train-manifest", type=Path, default=FOREST_TRAIN); train_p.add_argument("--output-dir", type=Path, required=True)
    train_p.add_argument("--epochs", type=int, default=2); train_p.add_argument("--seed", type=int, default=20261105)
    train_p.add_argument("--max-optimizer-steps", type=int); train_p.add_argument("--resume", action="store_true"); train_p.set_defaults(func=train)
    eval_p = sub.add_parser("evaluate", parents=[common]); eval_p.add_argument("--depth12-checkpoint", type=Path, required=True)
    eval_p.add_argument("--depth9-checkpoint", type=Path, required=True); eval_p.add_argument("--output-dir", type=Path, required=True)
    eval_p.add_argument("--calibration-manifest", type=Path, default=FOREST_CALIBRATION); eval_p.add_argument("--val-manifest", type=Path, default=FOREST_VAL)
    eval_p.add_argument("--holdout-manifest", type=Path, default=FOREST_HOLDOUT); eval_p.set_defaults(func=evaluate)
    return root


if __name__ == "__main__":
    arguments = parser().parse_args(); arguments.func(arguments)
