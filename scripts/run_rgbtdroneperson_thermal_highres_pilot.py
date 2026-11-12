#!/usr/bin/env python3
"""Train/evaluate bounded stride-8 thermal detail FCOS arms."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.detection import box_iou  # noqa: E402
from forestpersons.dinov3_detector import (  # noqa: E402
    MODEL_ID,
    DINOv3MVRFCOSHead,
    build_fcos_targets,
    decode_fcos_predictions,
    image_to_tensor,
    resize_to_patch_grid,
)
from forestpersons.evaluation import (  # noqa: E402
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from forestpersons.mvr_postprocessing import decode_raw_candidate_arrays  # noqa: E402
from forestpersons.thermal_highres import (  # noqa: E402
    ThermalHighResolutionFCOS,
    clone_common_initialization,
    load_compatible_fcos_predictors,
)
from forestpersons.tiny_object_tiling import object_size_bin, select_scored_candidates  # noqa: E402
from scripts.run_rgbtdroneperson_fusion_pilot import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    _filter_ignore,
    _ground_truth,
    _group,
    _info_from_dict,
    _loss,
    _records_for_role,
    state_digest,
)
from scripts.run_rgbtdroneperson_thermal_tiling_pilot import (  # noqa: E402
    _greedy_matches,
    _load_baseline_predictions,
    _metrics,
)


ARMS = ("cnn_only", "cnn_mvr")
DEFAULT_PREPARED = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "full_mvr_fusion_pilot_20261104/prepared"
)
DEFAULT_BASELINE_TRAINING = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "full_mvr_fusion_pilot_20261104/training"
)
DEFAULT_BASELINE_EVAL = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "full_mvr_fusion_pilot_20261104/evaluation"
)
DEFAULT_OUTPUT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "thermal_highres_stride8_pilot_20261104"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_inputs(
    record: dict[str, Any], processor: Any, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    with Image.open(record["thermal_path"]) as opened:
        thermal = opened.convert("L").convert("RGB")
    resized, info = resize_to_patch_grid(thermal, short_side=672)
    image = image_to_tensor(resized, processor, device)
    payload = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
    cached_info = _info_from_dict(payload["preprocess"])
    if info != cached_info:
        raise ValueError(f"Image/cache preprocessing mismatch for {record['uid']}")
    return image, payload["thermal"].float().to(device), info


def _ignore_grid(boxes: list[dict[str, Any]], info: Any, stride: int = 8) -> torch.Tensor:
    height, width = info.resized_height // stride, info.resized_width // stride
    yy, xx = torch.meshgrid(
        (torch.arange(height) + 0.5) * stride,
        (torch.arange(width) + 0.5) * stride,
        indexing="ij",
    )
    mask = torch.zeros((height, width), dtype=torch.bool)
    for item in boxes:
        x1, y1, x2, y2 = item["box"]
        mask |= (
            (xx >= x1 * info.scale_x) & (xx <= x2 * info.scale_x)
            & (yy >= y1 * info.scale_y) & (yy <= y2 * info.scale_y)
        )
    return mask


def _initial_models(manifest: dict[str, Any]) -> tuple[dict[str, ThermalHighResolutionFCOS], dict[str, Any]]:
    torch.manual_seed(20261104)
    source_payload = torch.load(manifest["mvr_checkpoint"], map_location="cpu", weights_only=False)
    source = DINOv3MVRFCOSHead()
    source.load_state_dict(source_payload["model_state"], strict=True)
    common = ThermalHighResolutionFCOS(use_mvr_context=False)
    load_report = load_compatible_fcos_predictors(common, source.fcos)
    models = {
        "cnn_only": clone_common_initialization(common, use_mvr_context=False),
        "cnn_mvr": clone_common_initialization(common, use_mvr_context=True),
    }
    return models, load_report


def _forward_loss(
    model: ThermalHighResolutionFCOS, record: dict[str, Any], processor: Any,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, int]]:
    image, context, info = _load_inputs(record, processor, device)
    outputs = model(image, context if model.use_mvr_context else None)
    targets = build_fcos_targets(
        record["human_boxes"], info, stride=8,
        grid_height=outputs[0].shape[0], grid_width=outputs[0].shape[1],
    )
    classification, boxes, centerness, positive, stats = targets
    ignored = _ignore_grid(record["ignore_boxes"], info)
    valid = (~ignored) | positive
    tensors = tuple(value.to(device) for value in (classification, boxes, centerness, positive))
    loss, parts = _loss(outputs, tensors, valid.to(device))
    return loss, parts, stats


def smoke(args: argparse.Namespace) -> None:
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    manifest = json.loads((args.prepared_dir / "manifest.json").read_text())
    records = _records_for_role(manifest, "pilot_train")[:2]
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    models, load_report = _initial_models(manifest)
    rows = []
    for arm, model in models.items():
        model.to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        positives = 0
        for record in records:
            loss, _, stats = _forward_loss(model, record, processor, device)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {arm} smoke loss")
            (loss / len(records)).backward()
            losses.append(float(loss.detach().cpu()))
            positives += stats["positive_cells"]
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Nonfinite {arm} smoke gradients")
        optimizer.step()
        rows.append({
            "arm": arm, "losses": losses, "positive_cells": positives,
            "gradient_norm": float(norm.detach().cpu()),
            "parameters": sum(p.numel() for p in model.parameters()),
            "parameters_with_gradient": sum(p.numel() for p in model.parameters() if p.grad is not None),
        })
    payload = {
        "device": str(device), "records": [row["uid"] for row in records],
        "compatible_fcos_loading": load_report, "arms": rows,
        "mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
    }
    (args.output_dir / "smoke.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def _predict(
    model: ThermalHighResolutionFCOS, records: list[dict[str, Any]], processor: Any,
    device: torch.device, *, collect_diagnostics: bool,
) -> tuple[list[EvaluationPrediction], float, list[dict[str, Any]]]:
    predictions: list[EvaluationPrediction] = []
    diagnostics: list[dict[str, Any]] = []
    model.eval()
    started = time.perf_counter()
    with torch.inference_mode():
        for record in records:
            image, context, info = _load_inputs(record, processor, device)
            outputs = model(image, context if model.use_mvr_context else None)
            decoded = decode_fcos_predictions(
                *outputs, info, conf_threshold=0.001, nms_threshold=0.5,
                topk=300, stride=8,
            )[:100]
            predictions.extend(
                EvaluationPrediction(record["image_id"], row["box"], row["confidence"])
                for row in decoded
            )
            if collect_diagnostics:
                raw = decode_raw_candidate_arrays(*outputs, info, stride=8)
                boxes, scores = select_scored_candidates(raw, score_floor=0.001, topk=300)
                for item in record["human_boxes"]:
                    best = max((box_iou(item["box"], box.tolist()) for box in boxes), default=0.0)
                    diagnostics.append({
                        "image_id": record["image_id"], "annotation_id": item["annotation_id"],
                        "size_bin": object_size_bin(item["box"]), "pre_nms_best_iou": best,
                    })
    if device.type == "mps":
        torch.mps.synchronize()
    return _filter_ignore(predictions, records), time.perf_counter() - started, diagnostics


def train(args: argparse.Namespace) -> None:
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    manifest = json.loads((args.prepared_dir / "manifest.json").read_text())
    train_records = _records_for_role(manifest, "pilot_train")
    calibration = _records_for_role(manifest, "calibration")
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    initial_models, load_report = _initial_models(manifest)
    initial_digest = state_digest(initial_models["cnn_only"].state_dict())
    summaries = []
    for arm in ARMS:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        model = copy.deepcopy(initial_models[arm]).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        history = []
        started = time.perf_counter()
        optimizer_steps = 0
        for epoch in range(args.epochs):
            order = list(range(len(train_records)))
            random.Random(args.seed + epoch).shuffle(order)
            digest = hashlib.sha256(",".join(train_records[i]["uid"] for i in order).encode()).hexdigest()
            optimizer.zero_grad(set_to_none=True)
            totals: dict[str, float] = defaultdict(float)
            positives = 0
            fallbacks = 0
            for position, index in enumerate(order, start=1):
                loss, parts, stats = _forward_loss(model, train_records[index], processor, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss in {arm}")
                (loss / args.gradient_accumulation).backward()
                for name, value in parts.items():
                    totals[name] += float(value.detach().cpu())
                positives += stats["positive_cells"]
                fallbacks += stats["center_fallbacks"]
                if position % args.gradient_accumulation == 0 or position == len(order):
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    if not torch.isfinite(norm):
                        raise FloatingPointError(f"Nonfinite gradients in {arm}")
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1
            row = {
                "epoch": epoch + 1, "order_sha256": digest,
                "optimizer_steps": optimizer_steps, "positive_cells": positives,
                "center_fallbacks": fallbacks,
                **{name: value / len(order) for name, value in totals.items()},
            }
            history.append(row)
            print(f"{arm} epoch {epoch + 1}/{args.epochs} loss={row['total']:.5f}", flush=True)
        arm_dir = args.output_dir / arm
        arm_dir.mkdir()
        checkpoint = arm_dir / "head.pt"
        torch.save({
            "arm": arm, "model_state": model.state_dict(), "history": history,
            "seed": args.seed, "epochs": args.epochs, "stride": 8,
            "architecture": "ThermalHighResolutionFCOS",
            "use_mvr_context": model.use_mvr_context,
        }, checkpoint)
        calibration_predictions, calibration_seconds, _ = _predict(
            model, calibration, processor, device, collect_diagnostics=False
        )
        sweep = evaluate_confidence_sweep(
            _group(_ground_truth(calibration)), _group(calibration_predictions),
            [row["image_id"] for row in calibration],
            confidence_thresholds=DEFAULT_THRESHOLDS, iou_threshold=0.5,
            fp_budgets=(args.fp_budget,),
        )
        operating = sweep["matched_false_positive_budgets"].get(str(args.fp_budget))
        if operating is None:
            operating = min(sweep["rows"], key=lambda row: row["false_positives_per_image"])
        summary = {
            "arm": arm, "checkpoint": str(checkpoint.resolve()), "history": history,
            "train_seconds": time.perf_counter() - started,
            "calibration_seconds": calibration_seconds,
            "calibration_threshold": operating["confidence_threshold"],
            "calibration_metrics": operating, "optimizer_steps": optimizer_steps,
            "parameters": sum(p.numel() for p in model.parameters()),
            "mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
        }
        (arm_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (arm_dir / "calibration_sweep.json").write_text(json.dumps(sweep, indent=2) + "\n")
        summaries.append(summary)
    payload = {
        "protocol": "matched train400 x 2 epochs; calibration100 only",
        "prepared_manifest": str((args.prepared_dir / "manifest.json").resolve()),
        "baseline_reuse": str((args.baseline_training / "thermal" / "fcos_head.pt").resolve()),
        "common_initial_state_sha256": initial_digest,
        "compatible_fcos_loading": load_report,
        "arms": summaries,
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def _post_nms_coverage(records: list[dict[str, Any]], predictions: list[EvaluationPrediction]) -> dict[str, float]:
    grouped = _group(predictions)
    values = []
    for record in records:
        for item in record["human_boxes"]:
            values.append(max((box_iou(item["box"], row.box) for row in grouped.get(record["image_id"], [])), default=0.0))
    return {
        "iou50": sum(value >= 0.5 for value in values) / len(values),
        "iou75": sum(value >= 0.75 for value in values) / len(values),
    }


def evaluate(args: argparse.Namespace) -> None:
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    manifest = json.loads((args.prepared_dir / "manifest.json").read_text())
    records = _records_for_role(manifest, "evaluation_filtered")
    training = json.loads((args.training_dir / "training_summary.json").read_text())
    evaluation_seed = int(torch.load(
        args.training_dir / "cnn_only" / "head.pt",
        map_location="cpu", weights_only=False,
    )["seed"])
    thresholds = {row["arm"]: float(row["calibration_threshold"]) for row in training["arms"]}
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    results: dict[str, Any] = {}
    all_predictions: dict[str, list[EvaluationPrediction]] = {}
    for arm in ARMS:
        payload = torch.load(args.training_dir / arm / "head.pt", map_location="cpu", weights_only=False)
        model = ThermalHighResolutionFCOS(use_mvr_context=payload["use_mvr_context"]).to(device)
        model.load_state_dict(payload["model_state"], strict=True)
        predictions, elapsed, diagnostics = _predict(
            model, records, processor, device, collect_diagnostics=True
        )
        metrics = _metrics(records, predictions, thresholds[arm])
        metrics.update({
            "pre_nms_iou50": sum(row["pre_nms_best_iou"] >= 0.5 for row in diagnostics) / len(diagnostics),
            "pre_nms_iou75": sum(row["pre_nms_best_iou"] >= 0.75 for row in diagnostics) / len(diagnostics),
            "post_nms_coverage": _post_nms_coverage(records, predictions),
            "seconds": elapsed, "seconds_per_image": elapsed / len(records),
            "fp_budget_satisfied": metrics["fp_per_image"] <= args.fp_budget,
        })
        results[arm] = metrics
        all_predictions[arm] = predictions
        (args.output_dir / f"{arm}_predictions.json").write_text(json.dumps([
            {"image_id": row.image_id, "bbox_xyxy": row.box, "score": row.confidence}
            for row in predictions
        ]) + "\n")
        with (args.output_dir / f"{arm}_pre_nms.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0])); writer.writeheader(); writer.writerows(diagnostics)

    baseline_summary = json.loads((args.baseline_training / "matched_training_summary.json").read_text())
    baseline_threshold = next(float(row["calibration_threshold"]) for row in baseline_summary["arms"] if row["arm"] == "thermal")
    baseline_predictions = _load_baseline_predictions(
        args.baseline_eval / "evaluation_filtered_thermal_predictions.json"
    )
    baseline = _metrics(records, baseline_predictions, baseline_threshold)
    baseline.update({
        "post_nms_coverage": _post_nms_coverage(records, baseline_predictions),
        "pre_nms_iou50": 0.11777338716605103,
        "pre_nms_iou75": 0.005583712739455373,
        "pre_nms_source": "verified prior tiny-object tiling diagnostic on identical records/top300",
        "fp_budget_satisfied": baseline["fp_per_image"] <= args.fp_budget,
    })
    results = {"stride16_full_mvr": baseline, **results}
    payload = {
        "protocol": {
            "training": f"matched train400, two epochs, seed {evaluation_seed}; existing exactly matched stride16 control reused",
            "calibration": "train-derived calibration100 only",
            "evaluation": "near-duplicate-filtered val1172; not verified scene-disjoint",
            "stride8_detail": "genuine thermal image CNN; MVR interpolation used only for context alignment",
        },
        "metrics": results,
        "peak_mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED)
    common.add_argument("--device", choices=("mps", "cpu"), default="mps")
    smoke_parser = sub.add_parser("smoke", parents=[common])
    smoke_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "smoke")
    smoke_parser.set_defaults(func=smoke)
    train_parser = sub.add_parser("train", parents=[common])
    train_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "training")
    train_parser.add_argument("--baseline-training", type=Path, default=DEFAULT_BASELINE_TRAINING)
    train_parser.add_argument("--epochs", type=int, default=2)
    train_parser.add_argument("--gradient-accumulation", type=int, default=4)
    train_parser.add_argument("--seed", type=int, default=20261104)
    train_parser.add_argument("--fp-budget", type=float, default=0.425)
    train_parser.set_defaults(func=train)
    eval_parser = sub.add_parser("evaluate", parents=[common])
    eval_parser.add_argument("--training-dir", type=Path, default=DEFAULT_OUTPUT / "training")
    eval_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "evaluation")
    eval_parser.add_argument("--baseline-training", type=Path, default=DEFAULT_BASELINE_TRAINING)
    eval_parser.add_argument("--baseline-eval", type=Path, default=DEFAULT_BASELINE_EVAL)
    eval_parser.add_argument("--fp-budget", type=float, default=0.425)
    eval_parser.set_defaults(func=evaluate)
    return root


def main() -> None:
    args = parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
