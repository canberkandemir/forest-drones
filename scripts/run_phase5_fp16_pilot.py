#!/usr/bin/env python3
"""Bounded FP16 MPS inference, profiling, and accuracy evaluation."""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.dinov3_detector import (  # noqa: E402
    decode_fcos_predictions,
    image_to_tensor,
    resize_to_patch_grid,
)
from forestpersons.evaluation import (  # noqa: E402
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_custom_metrics,
)
from scripts.evaluate_dinov3_mvr_fcos import collect_samples  # noqa: E402
from scripts.evaluate_dinov3_mvr_tood_pilot import DEFAULT_VAL600  # noqa: E402
from scripts.profile_phase5_inference import (  # noqa: E402
    DATA_ROOT,
    DEFAULT_ROOT,
    FOREST_CHECKPOINT,
    FOREST_REFERENCE,
    QUALITY_DIR,
    QUALITY_REFERENCE,
    THERMAL_BASE,
    THERMAL_REFERENCE,
    _count_parameters,
    _forest_reference,
    _load_thermal_models,
    _prediction_set_delta,
    _sha256,
    _thermal_reference,
    _tokens,
    _quality_postprocess,
    load_frozen_detector,
    summarize,
    synchronize,
)
from scripts.run_rgbtdroneperson_fusion_pilot import (  # noqa: E402
    _ground_truth,
    _group,
    _records_for_role,
)
from scripts.run_rgbtdroneperson_thermal_tiling_pilot import _metrics as thermal_metrics  # noqa: E402


DEFAULT_OUTPUT = DATA_ROOT / "outputs/phase5/fp16_inference_pilot_20261105"
FOREST_THRESHOLD = 0.59
THERMAL_THRESHOLD = 0.655
QUALITY_THRESHOLD = 0.625


def autocast_mps(device: torch.device):
    if device.type != "mps":
        return contextlib.nullcontext()
    return torch.autocast(device_type="mps", dtype=torch.float16)


def _sync_time(device: torch.device, function: Callable[[], Any]) -> tuple[Any, float]:
    started = time.perf_counter(); result = function(); synchronize(device)
    return result, time.perf_counter() - started


def _mps_bytes(device: torch.device) -> int | None:
    return int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None


def _validate_predictions(
    predictions: list[dict[str, Any]], width: int, height: int,
) -> dict[str, Any]:
    finite = valid = True
    for row in predictions:
        box = np.asarray(row["box"], dtype=np.float64); score = float(row["confidence"])
        finite &= bool(np.isfinite(box).all() and np.isfinite(score))
        valid &= bool(
            len(box) == 4 and box[2] > box[0] and box[3] > box[1]
            and box[0] >= 0 and box[1] >= 0
            and box[2] <= width - 1 + 1e-4 and box[3] <= height - 1 + 1e-4
            and 0 <= score <= 1
        )
    return {
        "count": len(predictions),
        "nonempty": bool(predictions),
        "finite": finite,
        "valid_boxes_scores": valid,
    }


def _forest_components(
    image_path: Path, processor: Any, backbone: torch.nn.Module,
    detector: torch.nn.Module, device: torch.device,
    *, profile: bool,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any]]:
    timings: dict[str, float] = {}; total_started = time.perf_counter()
    started = time.perf_counter()
    with Image.open(image_path) as opened: image = opened.convert("RGB")
    timings["image_decode"] = time.perf_counter() - started
    started = time.perf_counter(); resized, info = resize_to_patch_grid(image, 672)
    tensor = image_to_tensor(resized, processor, device); synchronize(device)
    timings["preprocess"] = time.perf_counter() - started
    def backbone_forward():
        with autocast_mps(device):
            return backbone(pixel_values=tensor, output_hidden_states=True)
    outputs, timings["dinov3_backbone"] = _sync_time(device, backbone_forward)
    layers, timings["token_extraction_fp32"] = _sync_time(
        device, lambda: _tokens(outputs, info, "hidden12"),
    )
    def readout_forward():
        with autocast_mps(device): return detector.readout(layers)
    features, timings["full_mvr"] = _sync_time(device, readout_forward)
    def head_forward():
        with autocast_mps(device): return detector.fcos(features)
    head_outputs, timings["fcos_head"] = _sync_time(device, head_forward)
    fp32_outputs, timings["fp32_boundary_cast"] = _sync_time(
        device, lambda: tuple(value.float() for value in head_outputs),
    )
    predictions, timings["decode_nms_fp32"] = _sync_time(
        device, lambda: decode_fcos_predictions(*fp32_outputs, info, 0.001, 0.5, 300),
    )
    timings["synchronized_total"] = time.perf_counter() - total_started
    diagnostics = {
        "input_dtype": str(tensor.dtype),
        "backbone_output_dtype": str(outputs.last_hidden_state.dtype),
        "mvr_output_dtype": str(features.dtype),
        "head_output_dtypes": [str(value.dtype) for value in head_outputs],
        "decode_input_dtypes": [str(value.dtype) for value in fp32_outputs],
        "backbone_output_finite": bool(torch.isfinite(outputs.last_hidden_state).all().item()),
        "mvr_output_finite": bool(torch.isfinite(features).all().item()),
        "head_outputs_finite": [bool(torch.isfinite(value).all().item()) for value in head_outputs],
        "original_size": image.size,
        "resized_size": (info.resized_width, info.resized_height),
    }
    return predictions, timings if profile else {}, diagnostics


def _forest_e2e(
    image_path: Path, processor: Any, backbone: torch.nn.Module,
    detector: torch.nn.Module, device: torch.device,
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    with Image.open(image_path) as opened: image = opened.convert("RGB")
    resized, info = resize_to_patch_grid(image, 672); tensor = image_to_tensor(resized, processor, device)
    with autocast_mps(device):
        outputs = backbone(pixel_values=tensor, output_hidden_states=True)
    layers = _tokens(outputs, info, "hidden12")
    with autocast_mps(device):
        features = detector.readout(layers); head_outputs = detector.fcos(features)
    predictions = decode_fcos_predictions(
        *(value.float() for value in head_outputs), info, 0.001, 0.5, 300,
    )
    synchronize(device)
    return predictions, time.perf_counter() - started


def _thermal_components(
    record: dict[str, Any], processor: Any, backbone: torch.nn.Module,
    readout: torch.nn.Module, detector: torch.nn.Module, quality: torch.nn.Module,
    mean: torch.Tensor, std: torch.Tensor, device: torch.device,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float], dict[str, Any]]:
    timings = {}; total_started = time.perf_counter()
    started = time.perf_counter()
    with Image.open(record["thermal_path"]) as opened: image = opened.convert("L").convert("RGB")
    timings["image_decode"] = time.perf_counter() - started
    started = time.perf_counter(); resized, info = resize_to_patch_grid(image, 672)
    tensor = image_to_tensor(resized, processor, device); synchronize(device)
    timings["preprocess"] = time.perf_counter() - started
    def backbone_forward():
        with autocast_mps(device): return backbone(pixel_values=tensor, output_hidden_states=True)
    outputs, timings["dinov3_backbone"] = _sync_time(device, backbone_forward)
    layers, timings["token_extraction_fp32"] = _sync_time(
        device, lambda: _tokens(outputs, info, "last_hidden_state"),
    )
    def readout_forward():
        with autocast_mps(device): return readout(layers)
    context, timings["full_mvr"] = _sync_time(device, readout_forward)
    def detail_forward():
        with autocast_mps(device): return detector.detail(tensor)
    detail, timings["stride8_cnn"] = _sync_time(device, detail_forward)
    def aggregate_forward():
        with autocast_mps(device):
            projected = detector.context_projection(context.permute(2, 0, 1).unsqueeze(0))
            projected = F.interpolate(projected, size=detail.shape[-2:], mode="bilinear", align_corners=False)
            return detector.fusion(torch.cat((detail, projected), dim=1))
    fused, timings["feature_aggregation"] = _sync_time(device, aggregate_forward)
    def head_forward():
        with autocast_mps(device): return detector.fcos(fused.squeeze(0).permute(1, 2, 0))
    head_outputs, timings["fcos_head"] = _sync_time(device, head_forward)
    fp32_outputs, timings["fp32_boundary_cast"] = _sync_time(
        device, lambda: tuple(value.float() for value in head_outputs),
    )
    original, timings["decode_nms_fp32"] = _sync_time(
        device, lambda: decode_fcos_predictions(*fp32_outputs, info, 0.001, 0.5, 300, stride=8)[:100],
    )
    quality_rows, timings["quality_nms_fp32"] = _sync_time(
        device, lambda: _quality_postprocess(
            fused.float(), fp32_outputs, info, quality, mean, std, device,
        ),
    )
    timings["synchronized_total"] = time.perf_counter() - total_started
    diagnostics = {
        "input_dtype": str(tensor.dtype), "backbone_output_dtype": str(outputs.last_hidden_state.dtype),
        "mvr_output_dtype": str(context.dtype), "detail_dtype": str(detail.dtype),
        "fused_dtype": str(fused.dtype),
        "head_output_dtypes": [str(value.dtype) for value in head_outputs],
        "decode_input_dtypes": [str(value.dtype) for value in fp32_outputs],
        "backbone_output_finite": bool(torch.isfinite(outputs.last_hidden_state).all().item()),
        "mvr_output_finite": bool(torch.isfinite(context).all().item()),
        "detail_output_finite": bool(torch.isfinite(detail).all().item()),
        "fused_output_finite": bool(torch.isfinite(fused).all().item()),
        "head_outputs_finite": [bool(torch.isfinite(value).all().item()) for value in head_outputs],
        "original_size": image.size, "resized_size": (info.resized_width, info.resized_height),
    }
    return {"original": original, "quality_nms": quality_rows}, timings, diagnostics


def _thermal_e2e(
    record: dict[str, Any], processor: Any, backbone: torch.nn.Module,
    readout: torch.nn.Module, detector: torch.nn.Module, quality: torch.nn.Module,
    mean: torch.Tensor, std: torch.Tensor, device: torch.device, *, quality_mode: bool,
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    with Image.open(record["thermal_path"]) as opened: image = opened.convert("L").convert("RGB")
    resized, info = resize_to_patch_grid(image, 672); tensor = image_to_tensor(resized, processor, device)
    with autocast_mps(device): outputs = backbone(pixel_values=tensor, output_hidden_states=True)
    layers = _tokens(outputs, info, "last_hidden_state")
    with autocast_mps(device):
        context = readout(layers); detail = detector.detail(tensor)
        projected = detector.context_projection(context.permute(2, 0, 1).unsqueeze(0))
        projected = F.interpolate(projected, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        fused = detector.fusion(torch.cat((detail, projected), dim=1))
        head_outputs = detector.fcos(fused.squeeze(0).permute(1, 2, 0))
    fp32_outputs = tuple(value.float() for value in head_outputs)
    predictions = (
        _quality_postprocess(fused.float(), fp32_outputs, info, quality, mean, std, device)
        if quality_mode else
        decode_fcos_predictions(*fp32_outputs, info, 0.001, 0.5, 300, stride=8)[:100]
    )
    synchronize(device)
    return predictions, time.perf_counter() - started


def smoke(args: argparse.Namespace, device: torch.device) -> None:
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.model == "forest":
        samples = collect_samples(DEFAULT_ROOT, DEFAULT_VAL600)[:1]
        processor, backbone, detector = load_frozen_detector(FOREST_CHECKPOINT, device)
        with torch.inference_mode():
            predictions, timings, diagnostics = _forest_components(
                samples[0].image_path, processor, backbone, detector, device, profile=True,
            )
        original_width, original_height = diagnostics["original_size"]
        validation = _validate_predictions(predictions, original_width, original_height)
        reference = _forest_reference(int(samples[0].image_id))
        result = {"model": args.model, "validation": validation, "diagnostics": diagnostics,
                  "timings_ms": {k: v * 1000 for k, v in timings.items()},
                  "reference_delta": _prediction_set_delta(predictions, reference)}
    else:
        manifest = json.loads((THERMAL_BASE / "prepared/manifest.json").read_text())
        record = _records_for_role(manifest, "evaluation_filtered")[0]
        models = _load_thermal_models(manifest, device)
        with torch.inference_mode():
            predictions, timings, diagnostics = _thermal_components(record, *models, device)
        result = {"model": args.model, "diagnostics": diagnostics,
                  "timings_ms": {k: v * 1000 for k, v in timings.items()}, "arms": {}}
        for arm, rows in predictions.items():
            ref_path = THERMAL_REFERENCE if arm == "original" else QUALITY_REFERENCE
            result["arms"][arm] = {
                "validation": _validate_predictions(rows, record["width"], record["height"]),
                "reference_delta": _prediction_set_delta(
                    rows, _thermal_reference(ref_path, int(record["image_id"])),
                ),
            }
    if not all(
        item.get("validation", item)["nonempty"]
        and item.get("validation", item)["finite"]
        and item.get("validation", item)["valid_boxes_scores"]
        for item in (result.get("arms", {}).values() if "arms" in result else [result])
    ):
        raise FloatingPointError("FP16 smoke validation failed")
    result["peak_mps_driver_bytes"] = _mps_bytes(device)
    args.output.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2))


def benchmark(args: argparse.Namespace, device: torch.device) -> None:
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.model == "forest":
        samples = collect_samples(DEFAULT_ROOT, DEFAULT_VAL600)
        warmup = samples[:args.warmup]; measured = samples[args.warmup:args.warmup + args.images]
        processor, backbone, detector = load_frozen_detector(FOREST_CHECKPOINT, device)
        for sample in warmup:
            with torch.inference_mode(): _forest_e2e(sample.image_path, processor, backbone, detector, device)
        stages: dict[str, list[float]] = defaultdict(list); e2e = []; peak = _mps_bytes(device) or 0
        first = None; diagnostics = None
        with torch.inference_mode():
            for _ in range(args.repeats):
                for sample in measured:
                    predictions, timings, details = _forest_components(
                        sample.image_path, processor, backbone, detector, device, profile=True,
                    )
                    _, elapsed = _forest_e2e(sample.image_path, processor, backbone, detector, device)
                    for key, value in timings.items(): stages[key].append(value)
                    e2e.append(elapsed); peak = max(peak, _mps_bytes(device) or 0)
                    if first is None: first, diagnostics = predictions, details
        result = {
            "model": args.model, "images": args.images, "repeats": args.repeats,
            "warmup": args.warmup, "measurements": len(e2e),
            "timings": {key: summarize(value) for key, value in stages.items()},
            "end_to_end": summarize(e2e), "fps": 1 / statistics.median(e2e),
            "peak_mps_driver_bytes": peak, "parameters": _count_parameters(backbone) + _count_parameters(detector),
            "diagnostics": diagnostics,
            "reference_delta": _prediction_set_delta(first, _forest_reference(int(measured[0].image_id))),
        }
    else:
        manifest = json.loads((THERMAL_BASE / "prepared/manifest.json").read_text())
        records = _records_for_role(manifest, "evaluation_filtered")
        warmup = records[:args.warmup]; measured = records[args.warmup:args.warmup + args.images]
        models = _load_thermal_models(manifest, device)
        for record in warmup:
            with torch.inference_mode():
                _thermal_e2e(record, *models, device, quality_mode=False)
                _thermal_e2e(record, *models, device, quality_mode=True)
        stages: dict[str, list[float]] = defaultdict(list); e2e = {"original": [], "quality_nms": []}
        peak = _mps_bytes(device) or 0; first = None; diagnostics = None
        with torch.inference_mode():
            for _ in range(args.repeats):
                for record in measured:
                    predictions, timings, details = _thermal_components(record, *models, device)
                    for arm, quality_mode in (("original", False), ("quality_nms", True)):
                        _, elapsed = _thermal_e2e(record, *models, device, quality_mode=quality_mode)
                        e2e[arm].append(elapsed)
                    for key, value in timings.items(): stages[key].append(value)
                    peak = max(peak, _mps_bytes(device) or 0)
                    if first is None: first, diagnostics = predictions, details
        result = {
            "model": args.model, "images": args.images, "repeats": args.repeats,
            "warmup": args.warmup, "measurements_per_mode": len(e2e["original"]),
            "timings": {key: summarize(value) for key, value in stages.items()},
            "end_to_end": {arm: summarize(values) for arm, values in e2e.items()},
            "fps": {arm: 1 / statistics.median(values) for arm, values in e2e.items()},
            "peak_mps_driver_bytes": peak,
            "parameters": {
                "base": _count_parameters(models[1]) + _count_parameters(models[2]) + _count_parameters(models[3]),
                "quality": _count_parameters(models[1]) + _count_parameters(models[2]) + _count_parameters(models[3]) + _count_parameters(models[4]),
            },
            "diagnostics": diagnostics,
            "reference_delta": {
                "original": _prediction_set_delta(first["original"], _thermal_reference(THERMAL_REFERENCE, int(measured[0]["image_id"]))),
                "quality_nms": _prediction_set_delta(first["quality_nms"], _thermal_reference(QUALITY_REFERENCE, int(measured[0]["image_id"]))),
            },
        }
    result["precision"] = "MPS autocast FP16; FP32 token normalization, output cast, scores, decode and NMS"
    result["checkpoint_provenance"] = {
        "forest": str(FOREST_CHECKPOINT), "forest_sha256": _sha256(FOREST_CHECKPOINT),
        "thermal": str(THERMAL_BASE / "training/head.pt"),
        "thermal_sha256": _sha256(THERMAL_BASE / "training/head.pt"),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2))


def _forest_saved_predictions() -> list[EvaluationPrediction]:
    rows = json.loads(FOREST_REFERENCE.read_text())
    return [
        EvaluationPrediction(
            image_id=int(row["image_id"]),
            box=[float(row["bbox"][0]), float(row["bbox"][1]),
                 float(row["bbox"][0] + row["bbox"][2]),
                 float(row["bbox"][1] + row["bbox"][3])],
            confidence=float(row["score"]),
        ) for row in rows
    ]


def _forest_accuracy(samples: list[Any], predictions: list[EvaluationPrediction], threshold: float) -> dict[str, Any]:
    ground_truth = []
    for sample in samples:
        ground_truth.extend(
            annotations_to_eval_ground_truth(int(sample.image_id), sample.annotations)
        )
    ids = [int(sample.image_id) for sample in samples]
    coco = evaluate_coco_style(ground_truth, predictions, ids, max_dets=(1, 10, 100))
    custom = evaluate_custom_metrics(_group(ground_truth), _group(predictions), ids, threshold, 0.5)
    return {
        "images": len(ids), "gt": len(ground_truth), "threshold": threshold,
        "ap": coco["AP"], "ap50": coco["AP50"], "ap75": coco["AP75"],
        "ar100": coco["AR_by_max_dets"]["100"],
        "recall": custom["overall"]["recall"], "precision": custom["overall"]["precision"],
        "fp_per_image": custom["false_positives_per_image"],
        "r20": custom["by_visibility"]["20"]["recall"],
        "r40": custom["by_visibility"]["40"]["recall"],
        "r70": custom["by_visibility"]["70"]["recall"],
        "r100": custom["by_visibility"]["100"]["recall"],
    }


def evaluate(args: argparse.Namespace, device: torch.device) -> None:
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if args.model == "forest":
        samples = collect_samples(DEFAULT_ROOT, DEFAULT_VAL600)
        processor, backbone, detector = load_frozen_detector(FOREST_CHECKPOINT, device)
        fp16 = []
        with torch.inference_mode():
            for index, sample in enumerate(samples, start=1):
                rows, _ = _forest_e2e(sample.image_path, processor, backbone, detector, device)
                fp16.extend(EvaluationPrediction(int(sample.image_id), row["box"], row["confidence"]) for row in rows)
                if index % 100 == 0: print(f"forest fp16 {index}/{len(samples)}", flush=True)
        fp32 = _forest_saved_predictions()
        result = {
            "model": args.model, "threshold_source": "existing calibration-only conservative threshold",
            "threshold": FOREST_THRESHOLD,
            "fp32": _forest_accuracy(samples, fp32, FOREST_THRESHOLD),
            "fp16": _forest_accuracy(samples, fp16, FOREST_THRESHOLD),
            "prediction_count": {"fp32": len(fp32), "fp16": len(fp16)},
        }
        prediction_rows = fp16
    else:
        manifest = json.loads((THERMAL_BASE / "prepared/manifest.json").read_text())
        records = _records_for_role(manifest, "evaluation_filtered")
        models = _load_thermal_models(manifest, device)
        fp16 = {"original": [], "quality_nms": []}
        with torch.inference_mode():
            for index, record in enumerate(records, start=1):
                # One shared FP16 forward; both postprocessing modes are produced together.
                rows, _, _ = _thermal_components(record, *models, device)
                for arm in fp16:
                    fp16[arm].extend(
                        EvaluationPrediction(int(record["image_id"]), row["box"], row["confidence"])
                        for row in rows[arm]
                    )
                if index % 100 == 0: print(f"thermal fp16 {index}/{len(records)}", flush=True)
        result = {"model": args.model, "threshold_source": "existing calibration100 locked thresholds", "arms": {}}
        for arm, threshold, path in (
            ("original", THERMAL_THRESHOLD, THERMAL_REFERENCE),
            ("quality_nms", QUALITY_THRESHOLD, QUALITY_REFERENCE),
        ):
            fp32_rows = [
                EvaluationPrediction(int(row["image_id"]), [float(v) for v in row["bbox_xyxy"]], float(row["score"]))
                for row in json.loads(path.read_text())
            ]
            result["arms"][arm] = {
                "threshold": threshold,
                "fp32": thermal_metrics(records, fp32_rows, threshold),
                "fp16": thermal_metrics(records, fp16[arm], threshold),
                "prediction_count": {"fp32": len(fp32_rows), "fp16": len(fp16[arm])},
            }
            result["arms"][arm]["fp32"].pop("matched_annotation_ids", None)
            result["arms"][arm]["fp16"].pop("matched_annotation_ids", None)
        prediction_rows = fp16["quality_nms"]
    result["seconds"] = time.perf_counter() - started
    result["peak_mps_driver_bytes"] = _mps_bytes(device)
    result["precision"] = "MPS autocast FP16 model path; FP32 scores/box decode/NMS"
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    predictions_path = args.output.with_name(args.output.stem + "_predictions.json")
    predictions_path.write_text(json.dumps([
        {"image_id": row.image_id, "bbox_xyxy": row.box, "score": row.confidence}
        for row in prediction_rows
    ]) + "\n")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "benchmark", "evaluate"))
    parser.add_argument("--model", choices=("forest", "thermal"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--images", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    if device.type != "mps": raise RuntimeError("This pilot requires MPS; CPU fallback is not a matched FP16 test")
    {"smoke": smoke, "benchmark": benchmark, "evaluate": evaluate}[args.command](args, device)


if __name__ == "__main__":
    main()
