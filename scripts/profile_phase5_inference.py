#!/usr/bin/env python3
"""Stage-level and true end-to-end MPS profiling for established LogXY detectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torchvision
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.dinov3_detector import (  # noqa: E402
    DINOv3MVRFCOSHead,
    decode_fcos_predictions,
    image_to_tensor,
    load_dinov3,
    resize_to_patch_grid,
)
from forestpersons.mvr_postprocessing import (  # noqa: E402
    PostprocessConfig,
    decode_raw_candidate_arrays,
    postprocess_candidates,
)
from forestpersons.thermal_highres import ThermalHighResolutionFCOS  # noqa: E402
from forestpersons.thermal_quality import (  # noqa: E402
    ThermalProposalQualityPredictor,
    combine_quality_score,
    quality_features,
    quality_nms,
)
from scripts.evaluate_dinov3_mvr_tood_pilot import DEFAULT_VAL600, load_samples  # noqa: E402
from scripts.run_rgbtdroneperson_fusion_pilot import _records_for_role  # noqa: E402
from scripts.train_dinov3_mvr_roi_refiner import DEFAULT_ROOT, load_frozen_detector  # noqa: E402


DATA_ROOT = Path("/Users/canberk/Desktop/LogXY")
FOREST_CHECKPOINT = DATA_ROOT / "outputs/dinov3_mvr/frozen_vs_lora/train5000_frozen_mvr_cont_e2_seed20261012/final.pt"
FOREST_REFERENCE = DATA_ROOT / "outputs/dinov3_mvr/frozen_vs_lora/evaluation_val600_seed20261012/frozen_predictions_coco.json"
THERMAL_BASE = DATA_ROOT / "outputs/rgbtdroneperson/thermal_highres_stride8_full_train_20261105"
THERMAL_CHECKPOINT = THERMAL_BASE / "training/head.pt"
THERMAL_REFERENCE = THERMAL_BASE / "evaluation_epoch2/predictions.json"
QUALITY_DIR = DATA_ROOT / "outputs/rgbtdroneperson/thermal_quality_ranking_pilot_20261105"
QUALITY_REFERENCE = QUALITY_DIR / "quality_nms_predictions.json"
THERMAL_POSTPROCESS = PostprocessConfig(
    "canonical", topk=300, nms_iou=0.5, max_detections=300, candidate_floor=0.001,
)


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize an empty timing series")
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values), "mean_ms": float(array.mean() * 1000),
        "median_ms": float(np.median(array) * 1000),
        "p90_ms": float(np.percentile(array, 90) * 1000),
        "p95_ms": float(np.percentile(array, 95) * 1000),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _system_info(device: torch.device) -> dict[str, Any]:
    return {
        "platform": platform.platform(), "macos": platform.mac_ver()[0],
        "machine": platform.machine(), "processor": platform.processor(),
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "device": str(device),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "default_dtype": str(torch.get_default_dtype()),
    }


def _count_parameters(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _tokens(outputs: Any, info: Any, final_source: str) -> torch.Tensor:
    count = info.grid_height * info.grid_width
    layers = []
    for layer in (3, 6, 9):
        patches = outputs.hidden_states[layer][0, -count:].reshape(
            info.grid_height, info.grid_width, -1,
        )
        layers.append(F.normalize(patches.float(), dim=-1))
    if final_source == "hidden12":
        final = outputs.hidden_states[12][0, -count:].reshape(
            info.grid_height, info.grid_width, -1,
        )
    elif final_source == "last_hidden_state":
        final = outputs.last_hidden_state[0, -count:].reshape(
            info.grid_height, info.grid_width, -1,
        )
    else:
        raise ValueError(f"unknown final token source: {final_source}")
    layers.append(F.normalize(final.float(), dim=-1))
    return torch.stack(layers)


def _prediction_delta(
    produced: list[dict[str, Any]], reference: list[dict[str, Any]],
) -> dict[str, Any]:
    count = min(len(produced), len(reference))
    if count == 0:
        return {"produced": len(produced), "reference": len(reference), "compared": 0}
    box_delta = max(
        abs(float(a) - float(b))
        for produced_row, reference_row in zip(produced[:count], reference[:count])
        for a, b in zip(produced_row["box"], reference_row["box"])
    )
    score_delta = max(
        abs(float(a["confidence"]) - float(b["confidence"]))
        for a, b in zip(produced[:count], reference[:count])
    )
    return {
        "produced": len(produced), "reference": len(reference), "compared": count,
        "max_box_abs_delta": box_delta, "max_score_abs_delta": score_delta,
        "matches_with_tolerance_1e-4": (
            len(produced) == len(reference) and box_delta <= 1e-4 and score_delta <= 1e-4
        ),
    }


def _prediction_set_delta(
    produced: list[dict[str, Any]], reference: list[dict[str, Any]],
) -> dict[str, Any]:
    """Order-invariant output comparison for tied/near-tied NMS candidates."""
    if not produced or not reference:
        return {"produced": len(produced), "reference": len(reference), "compared": 0}
    boxes_a = np.asarray([row["box"] for row in produced], dtype=np.float64)
    boxes_b = np.asarray([row["box"] for row in reference], dtype=np.float64)
    scores_a = np.asarray([row["confidence"] for row in produced], dtype=np.float64)
    scores_b = np.asarray([row["confidence"] for row in reference], dtype=np.float64)
    box_cost = np.abs(boxes_a[:, None] - boxes_b[None, :]).max(axis=2)
    score_cost = np.abs(scores_a[:, None] - scores_b[None, :])
    rows, columns = linear_sum_assignment(box_cost + score_cost)
    box_delta = float(box_cost[rows, columns].max())
    score_delta = float(score_cost[rows, columns].max())
    return {
        "produced": len(produced), "reference": len(reference), "compared": len(rows),
        "max_box_abs_delta": box_delta, "max_score_abs_delta": score_delta,
        "same_count": len(produced) == len(reference),
        "matches_with_tolerance_1e-2": (
            len(produced) == len(reference) and box_delta <= 1e-2 and score_delta <= 1e-4
        ),
    }


def _track_memory(device: torch.device, memory: dict[str, int], stage: str) -> None:
    if device.type == "mps":
        memory[stage] = max(memory.get(stage, 0), int(torch.mps.driver_allocated_memory()))


def _time_stage(
    device: torch.device, memory: dict[str, int], stage: str,
    function: Callable[[], Any],
) -> tuple[Any, float]:
    start = time.perf_counter(); result = function(); synchronize(device)
    elapsed = time.perf_counter() - start; _track_memory(device, memory, stage)
    return result, elapsed


def _forest_reference(image_id: int) -> list[dict[str, Any]]:
    rows = [row for row in json.loads(FOREST_REFERENCE.read_text()) if int(row["image_id"]) == image_id]
    return [
        {
            "box": [float(row["bbox"][0]), float(row["bbox"][1]),
                    float(row["bbox"][0] + row["bbox"][2]),
                    float(row["bbox"][1] + row["bbox"][3])],
            "confidence": float(row["score"]),
        }
        for row in rows
    ]


def _thermal_reference(path: Path, image_id: int) -> list[dict[str, Any]]:
    rows = [row for row in json.loads(path.read_text()) if int(row["image_id"]) == image_id]
    return [
        {"box": [float(value) for value in row["bbox_xyxy"]], "confidence": float(row["score"])}
        for row in rows
    ]


def _forest_forward(
    image_path: Path, processor: Any, backbone: torch.nn.Module,
    detector: DINOv3MVRFCOSHead, device: torch.device,
    *, staged: bool, memory: dict[str, int], timings: dict[str, list[float]],
) -> tuple[list[dict[str, Any]], tuple[int, int], tuple[int, int]]:
    total_start = time.perf_counter()
    if staged:
        image, elapsed = _time_stage(device, memory, "image_decode", lambda: Image.open(image_path).convert("RGB"))
        timings["image_decode"].append(elapsed)
        def preprocess() -> tuple[torch.Tensor, Any]:
            resized, info = resize_to_patch_grid(image, 672)
            return image_to_tensor(resized, processor, device), info
        (tensor, info), elapsed = _time_stage(device, memory, "preprocess", preprocess)
        timings["preprocess"].append(elapsed)
        outputs, elapsed = _time_stage(
            device, memory, "dinov3_backbone",
            lambda: backbone(pixel_values=tensor, output_hidden_states=True),
        ); timings["dinov3_backbone"].append(elapsed)
        layers, elapsed = _time_stage(
            device, memory, "token_extraction", lambda: _tokens(outputs, info, "hidden12")
        )
        timings["token_extraction"].append(elapsed)
        features, elapsed = _time_stage(device, memory, "full_mvr", lambda: detector.readout(layers))
        timings["full_mvr"].append(elapsed)
        head_outputs, elapsed = _time_stage(device, memory, "fcos_head", lambda: detector.fcos(features))
        timings["fcos_head"].append(elapsed)
        predictions, elapsed = _time_stage(
            device, memory, "decode_nms",
            lambda: decode_fcos_predictions(*head_outputs, info, 0.001, 0.5, 300),
        ); timings["decode_nms"].append(elapsed)
        timings["synchronized_stage_total"].append(time.perf_counter() - total_start)
    else:
        with Image.open(image_path) as opened: image = opened.convert("RGB")
        resized, info = resize_to_patch_grid(image, 672)
        tensor = image_to_tensor(resized, processor, device)
        outputs = backbone(pixel_values=tensor, output_hidden_states=True)
        layers = _tokens(outputs, info, "hidden12")
        features = detector.readout(layers)
        predictions = decode_fcos_predictions(*detector.fcos(features), info, 0.001, 0.5, 300)
        synchronize(device); timings["end_to_end"].append(time.perf_counter() - total_start)
    return predictions, image.size, (info.resized_width, info.resized_height)


def profile_forest(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    samples = load_samples(DEFAULT_ROOT, DEFAULT_VAL600)
    warmup = samples[:args.warmup]
    measured = samples[args.warmup:args.warmup + args.images]
    checkpoint = torch.load(FOREST_CHECKPOINT, map_location="cpu", weights_only=False)
    processor, backbone, detector = load_frozen_detector(FOREST_CHECKPOINT, device)
    memory: dict[str, int] = {}; _track_memory(device, memory, "model_loaded")
    timing_names = (
        "image_decode", "preprocess", "dinov3_backbone", "token_extraction",
        "full_mvr", "fcos_head", "decode_nms", "synchronized_stage_total", "end_to_end",
    )
    timings = {name: [] for name in timing_names}
    with torch.inference_mode():
        for sample in warmup:
            scratch = {name: [] for name in timing_names}
            _forest_forward(sample.image_path, processor, backbone, detector, device,
                            staged=True, memory=memory, timings=scratch)
            _forest_forward(sample.image_path, processor, backbone, detector, device,
                            staged=False, memory=memory, timings=scratch)
        first_staged = first_direct = None; original_sizes = []; resized_sizes = []
        for _ in range(args.repeats):
            for sample in measured:
                staged, original, resized = _forest_forward(
                    sample.image_path, processor, backbone, detector, device,
                    staged=True, memory=memory, timings=timings,
                )
                direct, _, _ = _forest_forward(
                    sample.image_path, processor, backbone, detector, device,
                    staged=False, memory=memory, timings=timings,
                )
                if first_staged is None: first_staged, first_direct = staged, direct
                original_sizes.append(original); resized_sizes.append(resized)
    reference = _forest_reference(int(measured[0].image_id))
    return {
        "model": "ForestPersons Frozen DINOv3 ViT-S/16 + Full-MVR + FCOS",
        "checkpoint": str(FOREST_CHECKPOINT), "checkpoint_sha256": _sha256(FOREST_CHECKPOINT),
        "checkpoint_training_epoch": checkpoint["completed_epoch"],
        "source_images": "first deterministic val600 images after warmup",
        "images": args.images, "repeats": args.repeats, "warmup": args.warmup,
        "measurements": args.images * args.repeats,
        "parameters": {
            "dinov3_backbone": _count_parameters(backbone),
            "full_mvr_and_fcos": _count_parameters(detector),
            "total": _count_parameters(backbone) + _count_parameters(detector),
        },
        "input": {
            "short_side": 672, "original_sizes": sorted(set(original_sizes)),
            "resized_sizes": sorted(set(resized_sizes)), "dtype": "float32",
        },
        "timings": {name: summarize(values) for name, values in timings.items()},
        "fps_from_median_e2e": 1.0 / statistics.median(timings["end_to_end"]),
        "synchronization_overhead_median_ms": (
            statistics.median(timings["synchronized_stage_total"])
            - statistics.median(timings["end_to_end"])
        ) * 1000,
        "memory": {"stage_max_driver_bytes": memory, "peak_driver_bytes": max(memory.values())},
        "correctness": {
            "instrumented_vs_direct": _prediction_delta(first_staged, first_direct),
            "direct_vs_saved_reference": _prediction_delta(first_direct, reference),
            "direct_vs_saved_reference_order_invariant": _prediction_set_delta(first_direct, reference),
            "reference_image_id": int(measured[0].image_id),
        },
    }


def _load_thermal_models(manifest: dict[str, Any], device: torch.device) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    processor, backbone = load_dinov3(device)
    mvr_payload = torch.load(manifest["mvr_checkpoint"], map_location="cpu", weights_only=False)
    full = DINOv3MVRFCOSHead(); full.load_state_dict(mvr_payload["model_state"], strict=True)
    readout = full.readout.to(device).eval()
    detector_payload = torch.load(THERMAL_CHECKPOINT, map_location="cpu", weights_only=False)
    detector = ThermalHighResolutionFCOS(use_mvr_context=True).to(device).eval()
    detector.load_state_dict(detector_payload["model_state"], strict=True)
    quality_payload = torch.load(QUALITY_DIR / "quality_predictor.pt", map_location="cpu", weights_only=False)
    quality = ThermalProposalQualityPredictor(input_dim=len(quality_payload["mean"])).to(device).eval()
    quality.load_state_dict(quality_payload["model_state"], strict=True)
    for module in (backbone, readout, detector, quality):
        for parameter in module.parameters(): parameter.requires_grad_(False)
    return processor, backbone, readout, detector, quality, quality_payload["mean"], quality_payload["std"]


def _quality_postprocess(
    fused: torch.Tensor, outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    info: Any, quality: ThermalProposalQualityPredictor,
    mean: torch.Tensor, std: torch.Tensor, device: torch.device,
) -> list[dict[str, Any]]:
    raw = decode_raw_candidate_arrays(*outputs, info, stride=8)
    post = postprocess_candidates(
        raw["boxes"], raw["class_scores"], raw["centerness_scores"], THERMAL_POSTPROCESS,
    )
    top = np.asarray(post["topk_indices"], dtype=np.int64)
    features = quality_features(fused, raw, top, info.original_width, info.original_height)
    predicted_quality = torch.sigmoid(quality(((features.cpu() - mean) / std).to(device)))
    scores = combine_quality_score(features[:, -5], predicted_quality).detach().cpu()
    keep = quality_nms(
        torch.from_numpy(raw["boxes"][top]), scores, nms_iou=0.5, max_detections=100,
    ).numpy()
    return [
        {"box": [float(value) for value in raw["boxes"][top[index]]], "confidence": float(scores[index])}
        for index in keep
    ]


def _thermal_pipeline(
    record: dict[str, Any], processor: Any, backbone: torch.nn.Module,
    readout: torch.nn.Module, detector: ThermalHighResolutionFCOS,
    quality: ThermalProposalQualityPredictor, mean: torch.Tensor, std: torch.Tensor,
    device: torch.device, *, staged: bool, quality_mode: bool,
    memory: dict[str, int], timings: dict[str, list[float]],
) -> tuple[list[dict[str, Any]], tuple[int, int], tuple[int, int]]:
    total_start = time.perf_counter()
    if staged:
        def load_image() -> Image.Image:
            with Image.open(record["thermal_path"]) as opened:
                return opened.convert("L").convert("RGB")
        image, elapsed = _time_stage(device, memory, "image_decode", load_image)
        timings["image_decode"].append(elapsed)
        def preprocess() -> tuple[torch.Tensor, Any]:
            resized, info = resize_to_patch_grid(image, 672)
            return image_to_tensor(resized, processor, device), info
        (tensor, info), elapsed = _time_stage(device, memory, "preprocess", preprocess)
        timings["preprocess"].append(elapsed)
        outputs, elapsed = _time_stage(
            device, memory, "dinov3_backbone",
            lambda: backbone(pixel_values=tensor, output_hidden_states=True),
        ); timings["dinov3_backbone"].append(elapsed)
        layers, elapsed = _time_stage(
            device, memory, "token_extraction", lambda: _tokens(outputs, info, "last_hidden_state")
        )
        timings["token_extraction"].append(elapsed)
        context, elapsed = _time_stage(device, memory, "full_mvr", lambda: readout(layers))
        timings["full_mvr"].append(elapsed)
        detail, elapsed = _time_stage(device, memory, "stride8_cnn", lambda: detector.detail(tensor))
        timings["stride8_cnn"].append(elapsed)
        def aggregate() -> torch.Tensor:
            projected = detector.context_projection(context.permute(2, 0, 1).unsqueeze(0))
            projected = F.interpolate(projected, size=detail.shape[-2:], mode="bilinear", align_corners=False)
            return detector.fusion(torch.cat((detail, projected), dim=1))
        fused, elapsed = _time_stage(device, memory, "feature_aggregation", aggregate)
        timings["feature_aggregation"].append(elapsed)
        head_outputs, elapsed = _time_stage(
            device, memory, "fcos_head",
            lambda: detector.fcos(fused.squeeze(0).permute(1, 2, 0)),
        ); timings["fcos_head"].append(elapsed)
        if quality_mode:
            predictions, elapsed = _time_stage(
                device, memory, "quality_decode_nms",
                lambda: _quality_postprocess(fused, head_outputs, info, quality, mean, std, device),
            ); timings["quality_decode_nms"].append(elapsed)
        else:
            predictions, elapsed = _time_stage(
                device, memory, "decode_nms",
                lambda: decode_fcos_predictions(*head_outputs, info, 0.001, 0.5, 300, stride=8)[:100],
            ); timings["decode_nms"].append(elapsed)
        timings["synchronized_stage_total"].append(time.perf_counter() - total_start)
    else:
        with Image.open(record["thermal_path"]) as opened: image = opened.convert("L").convert("RGB")
        resized, info = resize_to_patch_grid(image, 672); tensor = image_to_tensor(resized, processor, device)
        layers = _tokens(
            backbone(pixel_values=tensor, output_hidden_states=True), info, "last_hidden_state"
        )
        context = readout(layers); detail = detector.detail(tensor)
        projected = detector.context_projection(context.permute(2, 0, 1).unsqueeze(0))
        projected = F.interpolate(projected, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        fused = detector.fusion(torch.cat((detail, projected), dim=1))
        head_outputs = detector.fcos(fused.squeeze(0).permute(1, 2, 0))
        predictions = (
            _quality_postprocess(fused, head_outputs, info, quality, mean, std, device)
            if quality_mode else
            decode_fcos_predictions(*head_outputs, info, 0.001, 0.5, 300, stride=8)[:100]
        )
        synchronize(device)
        timings["quality_end_to_end" if quality_mode else "end_to_end"].append(
            time.perf_counter() - total_start
        )
    return predictions, image.size, (info.resized_width, info.resized_height)


def profile_thermal(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    manifest = json.loads((THERMAL_BASE / "prepared/manifest.json").read_text())
    records = _records_for_role(manifest, "evaluation_filtered")
    warmup = records[:args.warmup]; measured = records[args.warmup:args.warmup + args.images]
    processor, backbone, readout, detector, quality, mean, std = _load_thermal_models(manifest, device)
    memory: dict[str, int] = {}; _track_memory(device, memory, "model_loaded")
    names = (
        "image_decode", "preprocess", "dinov3_backbone", "token_extraction", "full_mvr",
        "stride8_cnn", "feature_aggregation", "fcos_head", "decode_nms",
        "quality_decode_nms", "synchronized_stage_total", "end_to_end", "quality_end_to_end",
    )
    timings = {name: [] for name in names}
    with torch.inference_mode():
        for record in warmup:
            for quality_mode in (False, True):
                scratch = {name: [] for name in names}
                _thermal_pipeline(
                    record, processor, backbone, readout, detector, quality, mean, std, device,
                    staged=True, quality_mode=quality_mode, memory=memory, timings=scratch,
                )
                _thermal_pipeline(
                    record, processor, backbone, readout, detector, quality, mean, std, device,
                    staged=False, quality_mode=quality_mode, memory=memory, timings=scratch,
                )
        first_original = first_quality = first_direct_original = first_direct_quality = None
        original_sizes = []; resized_sizes = []
        for _ in range(args.repeats):
            for record in measured:
                original, original_size, resized_size = _thermal_pipeline(
                    record, processor, backbone, readout, detector, quality, mean, std, device,
                    staged=True, quality_mode=False, memory=memory, timings=timings,
                )
                quality_rows, _, _ = _thermal_pipeline(
                    record, processor, backbone, readout, detector, quality, mean, std, device,
                    staged=True, quality_mode=True, memory=memory, timings=timings,
                )
                direct_original, _, _ = _thermal_pipeline(
                    record, processor, backbone, readout, detector, quality, mean, std, device,
                    staged=False, quality_mode=False, memory=memory, timings=timings,
                )
                direct_quality, _, _ = _thermal_pipeline(
                    record, processor, backbone, readout, detector, quality, mean, std, device,
                    staged=False, quality_mode=True, memory=memory, timings=timings,
                )
                if first_original is None:
                    first_original, first_quality = original, quality_rows
                    first_direct_original, first_direct_quality = direct_original, direct_quality
                original_sizes.append(original_size); resized_sizes.append(resized_size)
    reference_original = _thermal_reference(THERMAL_REFERENCE, int(measured[0]["image_id"]))
    reference_quality = _thermal_reference(QUALITY_REFERENCE, int(measured[0]["image_id"]))
    base_stages = ("image_decode", "preprocess", "dinov3_backbone", "token_extraction", "full_mvr",
                   "stride8_cnn", "feature_aggregation", "fcos_head")
    # Staged common components were measured twice per record (original and quality).
    return {
        "model": "RGBTDronePerson thermal stride-8 CNN + Frozen DINOv3 Full-MVR + FCOS",
        "checkpoint": str(THERMAL_CHECKPOINT), "checkpoint_sha256": _sha256(THERMAL_CHECKPOINT),
        "quality_checkpoint": str(QUALITY_DIR / "quality_predictor.pt"),
        "quality_checkpoint_sha256": _sha256(QUALITY_DIR / "quality_predictor.pt"),
        "source_images": "first deterministic near-duplicate-filtered val1172 images after warmup",
        "images": args.images, "repeats": args.repeats, "warmup": args.warmup,
        "measurements_per_mode": args.images * args.repeats,
        "parameters": {
            "dinov3_backbone": _count_parameters(backbone),
            "full_mvr_readout": _count_parameters(readout),
            "stride8_fusion_fcos": _count_parameters(detector),
            "quality_predictor_optional": _count_parameters(quality),
            "base_total": _count_parameters(backbone) + _count_parameters(readout) + _count_parameters(detector),
            "quality_total": _count_parameters(backbone) + _count_parameters(readout) + _count_parameters(detector) + _count_parameters(quality),
        },
        "input": {
            "short_side": 672, "original_sizes": sorted(set(original_sizes)),
            "resized_sizes": sorted(set(resized_sizes)), "modality": "thermal converted L->RGB",
            "dtype": "float32",
        },
        "timings": {name: summarize(values) for name, values in timings.items() if values},
        "base_stage_names": base_stages,
        "fps_from_median_e2e": 1.0 / statistics.median(timings["end_to_end"]),
        "quality_fps_from_median_e2e": 1.0 / statistics.median(timings["quality_end_to_end"]),
        "quality_e2e_overhead_median_ms": (
            statistics.median(timings["quality_end_to_end"])
            - statistics.median(timings["end_to_end"])
        ) * 1000,
        "memory": {"stage_max_driver_bytes": memory, "peak_driver_bytes": max(memory.values())},
        "correctness": {
            "original_instrumented_vs_direct": _prediction_delta(first_original, first_direct_original),
            "quality_instrumented_vs_direct": _prediction_delta(first_quality, first_direct_quality),
            "original_direct_vs_saved_reference": _prediction_delta(first_direct_original, reference_original),
            "quality_direct_vs_saved_reference": _prediction_delta(first_direct_quality, reference_quality),
            "original_direct_vs_saved_reference_order_invariant": _prediction_set_delta(first_direct_original, reference_original),
            "quality_direct_vs_saved_reference_order_invariant": _prediction_set_delta(first_direct_quality, reference_quality),
            "reference_image_id": int(measured[0]["image_id"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("forest", "thermal"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--images", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    result = profile_forest(args, device) if args.model == "forest" else profile_thermal(args, device)
    result["system"] = _system_info(device)
    result["timing_protocol"] = {
        "warmup_before_measurement": True,
        "mps_synchronize_after_each_instrumented_stage": True,
        "end_to_end_has_only_final_mps_synchronize": True,
        "precision": "FP32 only; no autocast or quantization",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
