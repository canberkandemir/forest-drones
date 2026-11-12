#!/usr/bin/env python3
"""Prepared calibration200/holdout1200 hybrid ANN2SNN benchmark.

Only the six ReLU sites in the trained Full-MVR readout are converted. The
frozen DINOv3 encoder, FCOS GroupNorm/GELU towers, classification, centerness,
analog box regression, decoding, and NMS remain ANN operations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from forestpersons import ForestPersonsDataset
from forestpersons.detection import greedy_match
from forestpersons.dinov3_ann2snn import (
    MVR_SPIKE_SITES,
    SpikingMVRReadout,
    aggregate_spike_activity,
)
from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    decode_fcos_predictions,
    load_dinov3,
)
from forestpersons.dinov3_lora import extract_lora_multilayer_patch_features
from forestpersons.evaluation import (
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from scripts.evaluate_dinov3_mvr_fcos import FP_BUDGETS, THRESHOLDS
from scripts.train_dinov3_lora_mvr_fcos import MVR_LAYERS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_samples(root: Path, manifest_path: Path) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    samples = []
    for item in read_json(manifest_path)["images"]:
        image_id = int(item["image_id"])
        sample = by_id[image_id]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={image_id}")
        if not sample.image_path.is_file():
            raise FileNotFoundError(sample.image_path)
        samples.append(sample)
    return samples


def checkpoint_state(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    if "model_state" in checkpoint:
        return checkpoint["model_state"]
    if "head_state" in checkpoint:
        return checkpoint["head_state"]
    raise ValueError("Checkpoint has neither model_state nor head_state")


def load_reference_head(path: Path, device: torch.device) -> tuple[DINOv3MVRFCOSHead, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    arm = checkpoint.get("arm")
    if arm not in ("mvr", "frozen"):
        raise ValueError(f"Expected frozen Full-MVR checkpoint, found arm={arm!r}")
    model = DINOv3MVRFCOSHead().to(device)
    model.load_state_dict(checkpoint_state(checkpoint), strict=True)
    model.eval()
    return model, checkpoint


class ActivationSampler:
    """Deterministic bounded sampler for per-site positive ANN activations."""

    def __init__(self, maximum_per_image: int = 8192) -> None:
        self.maximum_per_image = maximum_per_image
        self.values: dict[str, list[np.ndarray]] = defaultdict(list)

    def observe(self, name: str, output: torch.Tensor) -> None:
        values = output.detach().float().reshape(-1)
        values = values[torch.isfinite(values) & (values > 0)]
        if values.numel() > self.maximum_per_image:
            indices = torch.linspace(
                0, values.numel() - 1, self.maximum_per_image,
                device=values.device,
            ).long()
            values = values[indices]
        self.values[name].append(values.cpu().numpy())

    def thresholds(self, percentile: float) -> dict[str, float]:
        output = {}
        for name in MVR_SPIKE_SITES:
            chunks = self.values.get(name, [])
            if not chunks:
                raise ValueError(f"No positive calibration activations for {name}")
            value = float(np.percentile(np.concatenate(chunks), percentile))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid threshold for {name}: {value}")
            output[name] = value
        return output


def register_calibration_hooks(
    readout: nn.Module, sampler: ActivationSampler,
) -> tuple[list[Any], dict[str, str]]:
    relus = [(name, module) for name, module in readout.named_modules() if isinstance(module, nn.ReLU)]
    if len(relus) != len(MVR_SPIKE_SITES):
        raise ValueError(
            f"Expected {len(MVR_SPIKE_SITES)} convertible ReLUs, found {len(relus)}; "
            "conversion contract changed"
        )
    hooks = []
    mapping = {}
    for site, (module_name, module) in zip(MVR_SPIKE_SITES, relus):
        mapping[site] = module_name
        hooks.append(module.register_forward_hook(
            lambda _module, _inputs, output, site=site: sampler.observe(site, output)
        ))
    return hooks, mapping


class ConvertedReadoutAdapter(nn.Module):
    """Expose SpikingMVRReadout as the tensor-only readout expected by FCOS."""

    def __init__(self, readout: nn.Module, thresholds: dict[str, float], timesteps: int) -> None:
        super().__init__()
        self.converted = SpikingMVRReadout(readout, thresholds, timesteps=timesteps)
        self.last_activity: dict[str, float] = {}

    def reset(self) -> None:
        self.last_activity = {}
        reset = getattr(self.converted, "reset", None)
        if callable(reset):
            reset()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        self.reset()
        output, activity = self.converted(features)
        # SpikingMVRReadout exposes exact spike counts and neuron-step counts.
        # Aggregate them here rather than assuming the raw mapping already has
        # a synthetic ``overall`` entry or coercing SpikeSiteStats to float.
        self.last_activity = aggregate_spike_activity([activity])
        return output


def extract_features(
    sample: Any,
    processor: Any,
    backbone: nn.Module,
    device: torch.device,
    short_side: int,
) -> tuple[torch.Tensor, Any]:
    with Image.open(sample.image_path) as opened:
        image = opened.convert("RGB")
    return extract_lora_multilayer_patch_features(
        image, processor, backbone, device,
        short_side=short_side, layer_indices=MVR_LAYERS,
    )


def calibrate_conversion(
    samples: list[Any],
    model: DINOv3MVRFCOSHead,
    processor: Any,
    backbone: nn.Module,
    device: torch.device,
    short_side: int,
    percentile: float,
) -> tuple[dict[str, float], dict[str, str], float]:
    sampler = ActivationSampler()
    hooks, mapping = register_calibration_hooks(model.readout, sampler)
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for index, sample in enumerate(samples, 1):
                features, _ = extract_features(sample, processor, backbone, device, short_side)
                model(features)
                if index % 25 == 0 or index == len(samples):
                    print(f"conversion calibration: {index}/{len(samples)}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    if device.type == "mps":
        torch.mps.synchronize()
    return sampler.thresholds(percentile), mapping, time.perf_counter() - started


def evaluate_split(
    samples: list[Any],
    model: DINOv3MVRFCOSHead,
    processor: Any,
    backbone: nn.Module,
    device: torch.device,
    short_side: int,
    thresholds: dict[str, float],
    timesteps: tuple[int, ...],
) -> tuple[dict[str, dict[int, list[EvaluationPrediction]]], dict[str, Any]]:
    original_readout = model.readout
    converted = {
        f"snn_t{timestep}": ConvertedReadoutAdapter(original_readout, thresholds, timestep).to(device).eval()
        for timestep in timesteps
    }
    modes = ("ann",) + tuple(converted)
    predictions = {mode: {int(sample.image_id): [] for sample in samples} for mode in modes}
    timing = {mode: 0.0 for mode in modes}
    backbone_seconds = 0.0
    activity_sums: dict[str, dict[str, float]] = {
        mode: defaultdict(float) for mode in converted
    }
    peak_mps = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else 0
    try:
        with torch.inference_mode():
            for index, sample in enumerate(samples, 1):
                backbone_started = time.perf_counter()
                features, info = extract_features(sample, processor, backbone, device, short_side)
                if device.type == "mps":
                    torch.mps.synchronize()
                backbone_seconds += time.perf_counter() - backbone_started
                image_id = int(sample.image_id)
                for mode in modes:
                    model.readout = original_readout if mode == "ann" else converted[mode]
                    started = time.perf_counter()
                    logits, raw_box, centerness = model(features)
                    decoded = decode_fcos_predictions(
                        logits.detach().cpu(), raw_box.detach().cpu(), centerness.detach().cpu(), info,
                        conf_threshold=0.001, nms_threshold=0.50, topk=300,
                    )
                    if device.type == "mps":
                        torch.mps.synchronize()
                    timing[mode] += time.perf_counter() - started
                    predictions[mode][image_id] = [
                        EvaluationPrediction(
                            image_id=image_id,
                            box=[float(value) for value in item["box"]],
                            confidence=float(item["confidence"]),
                        )
                        for item in decoded
                    ]
                    if mode != "ann":
                        for name, value in converted[mode].last_activity.items():
                            activity_sums[mode][name] += value
                if device.type == "mps":
                    peak_mps = max(peak_mps, int(torch.mps.driver_allocated_memory()))
                if index % 25 == 0 or index == len(samples):
                    print(f"evaluation: {index}/{len(samples)}", flush=True)
    finally:
        model.readout = original_readout
    return predictions, {
        "head_seconds": timing,
        "head_seconds_per_image": {mode: timing[mode] / len(samples) for mode in modes},
        "backbone_seconds": backbone_seconds,
        "backbone_seconds_per_image": backbone_seconds / len(samples),
        "end_to_end_seconds_per_image": {
            mode: (backbone_seconds + timing[mode]) / len(samples) for mode in modes
        },
        "mean_spike_activity": {
            mode: {name: total / len(samples) for name, total in values.items()}
            for mode, values in activity_sums.items()
        },
        "peak_mps_driver_bytes": peak_mps,
    }


def ground_truth(samples: list[Any]) -> tuple[list[int], dict[int, list[Any]]]:
    image_ids = [int(sample.image_id) for sample in samples]
    by_image = {
        int(sample.image_id): annotations_to_eval_ground_truth(sample.image_id, sample.annotations)
        for sample in samples
    }
    return image_ids, by_image


def ranked_metrics(
    image_ids: list[int],
    gt: dict[int, list[Any]],
    predictions: dict[int, list[EvaluationPrediction]],
) -> tuple[dict[str, float], dict[str, Any]]:
    flat_gt = [item for image_id in image_ids for item in gt[image_id]]
    flat_predictions = [item for image_id in image_ids for item in predictions[image_id]]
    coco = evaluate_coco_style(flat_gt, flat_predictions, image_ids)
    sweep = evaluate_confidence_sweep(
        gt, predictions, image_ids, THRESHOLDS,
        iou_threshold=0.50, fp_budgets=FP_BUDGETS,
    )
    return {
        "AP": float(coco["AP"]), "AP50": float(coco["AP50"]),
        "AP75": float(coco["AP75"]),
        "AR100": float(coco["AR_by_max_dets"]["100"]),
    }, sweep


def metric_row(
    mode: str, split: str, budget: float, metric: dict[str, Any],
    coco: dict[str, float], locked: bool, timing: dict[str, Any],
) -> dict[str, Any]:
    visibility = metric["by_visibility"]
    timestep = 0 if mode == "ann" else int(mode.removeprefix("snn_t"))
    return {
        "mode": mode, "split": split, "timesteps": timestep,
        "fp_budget": budget, "threshold": metric["confidence_threshold"],
        "threshold_locked_from_calibration": locked,
        **coco,
        "recall": metric["overall"]["recall"],
        "precision": metric["overall"]["precision"],
        "R20": visibility.get("20", {}).get("recall", 0.0),
        "R40": visibility.get("40", {}).get("recall", 0.0),
        "R70": visibility.get("70", {}).get("recall", 0.0),
        "R100": visibility.get("100", {}).get("recall", 0.0),
        "TP": metric["overall"]["true_positives"],
        "FP": metric["overall"]["false_positives"],
        "FN": metric["overall"]["false_negatives"],
        "false_positives_per_image": metric["false_positives_per_image"],
        "fp_budget_satisfied": metric["false_positives_per_image"] <= budget,
        "head_seconds_per_image": timing["head_seconds_per_image"][mode],
        "end_to_end_seconds_per_image": timing["end_to_end_seconds_per_image"][mode],
        "mean_spike_activity": (
            None if mode == "ann" else timing["mean_spike_activity"][mode].get("overall")
        ),
    }


def save_predictions(
    path: Path, predictions: dict[int, list[EvaluationPrediction]], image_ids: list[int],
) -> None:
    flat = [item for image_id in image_ids for item in predictions[image_id]]
    path.write_text(json.dumps(predictions_to_coco_results(flat)) + "\n", encoding="utf-8")


def matched_annotation_ids(
    image_ids: list[int],
    gt: dict[int, list[Any]],
    predictions: dict[int, list[EvaluationPrediction]],
    threshold: float,
) -> set[int]:
    matched: set[int] = set()
    for image_id in image_ids:
        ground_truth = [
            {"box": item.box, "annotation_id": int(item.annotation_id)}
            for item in gt[image_id]
        ]
        image_predictions = [
            {"box": item.box, "confidence": item.confidence}
            for item in predictions[image_id] if item.confidence >= threshold
        ]
        matches, _, _ = greedy_match(ground_truth, image_predictions, 0.50)
        matched.update(
            int(ground_truth[item["gt_index"]]["annotation_id"])
            for item in matches
        )
    return matched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--timesteps", type=int, nargs="+", default=(1, 2, 4))
    parser.add_argument("--calibration-percentile", type=float, default=99.9)
    args = parser.parse_args()
    timesteps = tuple(dict.fromkeys(args.timesteps))
    if any(value <= 0 for value in timesteps):
        raise ValueError("Timesteps must be positive")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    processor, backbone = load_dinov3(device)
    model, checkpoint = load_reference_head(args.checkpoint, device)
    calibration_samples = collect_samples(args.root, args.calibration_manifest)
    holdout_samples = collect_samples(args.root, args.holdout_manifest)

    thresholds, relu_mapping, calibration_seconds = calibrate_conversion(
        calibration_samples, model, processor, backbone, device,
        args.short_side, args.calibration_percentile,
    )
    calibration_predictions, calibration_timing = evaluate_split(
        calibration_samples, model, processor, backbone, device,
        args.short_side, thresholds, timesteps,
    )
    calibration_ids, calibration_gt = ground_truth(calibration_samples)
    calibration_results: dict[str, dict[str, Any]] = {}
    calibration_rows = []
    for mode, predictions in calibration_predictions.items():
        coco, sweep = ranked_metrics(calibration_ids, calibration_gt, predictions)
        calibration_results[mode] = {"coco": coco, "sweep": sweep}
        save_predictions(args.output_dir / f"calibration_{mode}_predictions_coco.json", predictions, calibration_ids)
        for budget in FP_BUDGETS:
            metric = sweep["matched_false_positive_budgets"][str(budget)]
            if metric is not None:
                calibration_rows.append(metric_row(
                    mode, "calibration200", budget, metric, coco, False, calibration_timing
                ))
    write_csv(args.output_dir / "calibration_metrics.csv", calibration_rows)

    holdout_predictions, holdout_timing = evaluate_split(
        holdout_samples, model, processor, backbone, device,
        args.short_side, thresholds, timesteps,
    )
    holdout_ids, holdout_gt = ground_truth(holdout_samples)
    holdout_rows = []
    locked_thresholds: dict[str, float] = {}
    for mode, predictions in holdout_predictions.items():
        coco, _ = ranked_metrics(holdout_ids, holdout_gt, predictions)
        save_predictions(args.output_dir / f"holdout_{mode}_predictions_coco.json", predictions, holdout_ids)
        for budget in FP_BUDGETS:
            selected = calibration_results[mode]["sweep"]["matched_false_positive_budgets"][str(budget)]
            threshold = float(selected["confidence_threshold"])
            if budget == 0.425:
                locked_thresholds[mode] = threshold
            metric = evaluate_custom_metrics(holdout_gt, predictions, holdout_ids, threshold, 0.50)
            holdout_rows.append(metric_row(
                mode, "holdout1200", budget, metric, coco, True, holdout_timing
            ))
    write_csv(args.output_dir / "holdout_locked_metrics.csv", holdout_rows)

    ann_matches = matched_annotation_ids(
        holdout_ids, holdout_gt, holdout_predictions["ann"], locked_thresholds["ann"]
    )
    paired_rows = []
    paired_counts = {}
    for mode in (name for name in holdout_predictions if name != "ann"):
        snn_matches = matched_annotation_ids(
            holdout_ids, holdout_gt, holdout_predictions[mode], locked_thresholds[mode]
        )
        counts: dict[str, int] = defaultdict(int)
        for image_id in holdout_ids:
            for item in holdout_gt[image_id]:
                annotation_id = int(item.annotation_id)
                ann_hit = annotation_id in ann_matches
                snn_hit = annotation_id in snn_matches
                outcome = (
                    "both" if ann_hit and snn_hit else
                    "ann_only" if ann_hit else
                    "snn_only" if snn_hit else "neither"
                )
                counts[outcome] += 1
                paired_rows.append({
                    "mode": mode, "image_id": image_id,
                    "annotation_id": annotation_id,
                    "visibility": item.visibility_level,
                    "outcome": outcome,
                })
        paired_counts[mode] = dict(counts)
    write_csv(args.output_dir / "paired_per_gt.csv", paired_rows)

    summary = {
        "status": "prepared V2 hybrid ANN2SNN benchmark output",
        "conversion_scope": "six Full-MVR ReLU sites only",
        "analog_components": [
            "DINOv3 encoder", "FCOS GroupNorm/GELU towers", "classification",
            "centerness", "box regression and decoding", "NMS",
        ],
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_arm": checkpoint.get("arm"),
        "short_side": args.short_side,
        "mvr_layers": list(MVR_LAYERS),
        "timesteps": list(timesteps),
        "conversion_calibration": {
            "manifest": str(args.calibration_manifest.resolve()),
            "percentile": args.calibration_percentile,
            "thresholds": thresholds,
            "relu_mapping": relu_mapping,
            "seconds": calibration_seconds,
        },
        "protocol": {
            "IoU": 0.50, "NMS_IoU": 0.50, "candidate_floor": 0.001,
            "max_detections": 300, "fp_budgets": list(FP_BUDGETS),
            "operating_threshold_selection": "calibration200 only",
            "holdout_tuning": False,
        },
        "calibration_rows": calibration_rows,
        "holdout_locked_rows": holdout_rows,
        "calibration_timing": calibration_timing,
        "holdout_timing": holdout_timing,
        "paired_counts_at_0.425_budget": paired_counts,
        "model_size_bytes": args.checkpoint.stat().st_size,
        "limitations": [
            "This is partial hybrid conversion, not full DINOv3/FCOS conversion.",
            "Spike activity does not establish energy consumption.",
            "Dense PyTorch MPS simulation does not skip zero-spike operations.",
            "holdout1200 has been inspected by prior experiments and is not a fresh final test.",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "calibration_images": len(calibration_samples),
        "holdout_images": len(holdout_samples),
        "timesteps": list(timesteps),
    }, indent=2))


if __name__ == "__main__":
    main()
