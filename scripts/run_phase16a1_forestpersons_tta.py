#!/usr/bin/env python3
"""Run calibration-locked ForestPersons multi-scale/flip TTA without training."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

from forestpersons import ForestPersonsDataset
from forestpersons.detection import evaluate_image_matches
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.tta import (
    TTAPrediction,
    clip_box,
    fuse_predictions,
    invert_horizontal_box,
    patch_grid_short_side,
    validate_split_isolation,
)
SCALES = (0.75, 1.0, 1.25)
MVR_LAYERS = (3, 6, 9, 12)
FLIPS = (False, True)
THRESHOLDS = (0.001, 0.005) + tuple(value / 200 for value in range(2, 201))
FP_BUDGET = 0.425
CONFIGURATIONS = {
    "A_baseline": ((1.0, False),),
    "B_scale075": ((0.75, False),),
    "C_scale125": ((1.25, False),),
    "D_scale100_flip": ((1.0, False), (1.0, True)),
    "E_multiscale": tuple((scale, False) for scale in SCALES),
    "F_multiscale_flip": tuple((scale, flip) for scale in SCALES for flip in FLIPS),
    "G_multiscale_wbf": tuple((scale, False) for scale in SCALES),
    "H_multiscale_soft_nms": tuple((scale, False) for scale in SCALES),
}
PARAMETERS = {
    "A_baseline": (("hard_nms", 0.50),),
    "B_scale075": (("hard_nms", 0.50),),
    "C_scale125": (("hard_nms", 0.50),),
    "D_scale100_flip": tuple(("hard_nms", value) for value in (0.45, 0.50, 0.55)),
    "E_multiscale": tuple(("hard_nms", value) for value in (0.45, 0.50, 0.55)),
    "F_multiscale_flip": tuple(("hard_nms", value) for value in (0.45, 0.50, 0.55)),
    "G_multiscale_wbf": tuple(("wbf", value) for value in (0.45, 0.55, 0.65)),
    "H_multiscale_soft_nms": tuple(("soft_nms", value) for value in (0.45, 0.50, 0.55)),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def augmentation_name(scale: float, flipped: bool) -> str:
    return f"scale{int(round(scale * 100)):03d}_{'flip' if flipped else 'original'}"


def collect_samples(root: Path, manifest: Path) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_file = {sample.file_name: sample for sample in dataset.samples}
    rows = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    samples = [by_file[str(row["file_name"])] for row in rows]
    if len(samples) != len({sample.file_name for sample in samples}):
        raise ValueError(f"Duplicate images in {manifest}")
    if not all(sample.image_path.is_file() for sample in samples):
        raise FileNotFoundError(f"Manifest {manifest} references missing images")
    return samples


def maps(samples: list[Any]) -> tuple[dict[int, list[EvaluationGroundTruth]], list[int]]:
    image_ids = [int(sample.image_id) for sample in samples]
    return {
        int(sample.image_id): annotations_to_eval_ground_truth(
            int(sample.image_id), sample.annotations
        )
        for sample in samples
    }, image_ids


def prediction_maps(
    rows: dict[int, list[TTAPrediction]], image_ids: list[int]
) -> tuple[list[EvaluationPrediction], dict[int, list[EvaluationPrediction]]]:
    by_image = {
        image_id: [
            EvaluationPrediction(image_id, list(item.box), item.score)
            for item in rows.get(image_id, [])
        ]
        for image_id in image_ids
    }
    return [item for image_id in image_ids for item in by_image[image_id]], by_image


def serialize_cache(cache: dict[str, dict[int, list[TTAPrediction]]]) -> dict[str, Any]:
    return {
        name: {
            str(image_id): [asdict(item) for item in rows]
            for image_id, rows in by_image.items()
        }
        for name, by_image in cache.items()
    }


def infer_dino(
    checkpoint_path: Path, samples: list[Any], device: torch.device,
) -> tuple[dict[str, dict[int, list[TTAPrediction]]], dict[str, Any]]:
    from forestpersons.dinov3_detector import decode_fcos_predictions
    from forestpersons.dinov3_lora import extract_lora_multilayer_patch_features
    from scripts.evaluate_dinov3_lora_mvr_fcos import load_arm

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    processor, backbone, head = load_arm(checkpoint, device)
    base_short = int(checkpoint["training_config"]["short_side"])
    cache: dict[str, dict[int, list[TTAPrediction]]] = {}
    timings: dict[str, float] = {}
    shapes: dict[str, set[tuple[int, int]]] = {}
    peak = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else 0
    with torch.inference_mode():
        for scale in SCALES:
            short_side = patch_grid_short_side(base_short, scale)
            for flipped in FLIPS:
                name = augmentation_name(scale, flipped)
                cache[name] = {}
                shapes[name] = set()
                elapsed = 0.0
                for index, sample in enumerate(samples, 1):
                    with Image.open(sample.image_path) as opened:
                        image = opened.convert("RGB")
                    if flipped:
                        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    started = time.perf_counter()
                    features, info = extract_lora_multilayer_patch_features(
                        image, processor, backbone, device, short_side=short_side,
                        layer_indices=MVR_LAYERS,
                        canonical_final_layer=bool(
                            checkpoint["training_config"].get("canonical_final_layer", False)
                        ),
                    )
                    logits, raw_box, center = head(features)
                    decoded = decode_fcos_predictions(
                        logits.detach().cpu(), raw_box.detach().cpu(), center.detach().cpu(), info,
                        conf_threshold=0.001, nms_threshold=0.50, topk=300,
                    )
                    if device.type == "mps":
                        torch.mps.synchronize()
                        peak = max(peak, int(torch.mps.driver_allocated_memory()))
                    elapsed += time.perf_counter() - started
                    shapes[name].add((info.resized_height, info.resized_width))
                    rows = []
                    for item in decoded:
                        box = item["box"]
                        if flipped:
                            box = invert_horizontal_box(box, info.original_width)
                        clipped = clip_box(box, info.original_width, info.original_height)
                        if clipped is not None:
                            rows.append(TTAPrediction(clipped, float(item["confidence"])))
                    cache[name][int(sample.image_id)] = rows
                    if index % 100 == 0 or index == len(samples):
                        print(f"{checkpoint['arm']} {name}: {index}/{len(samples)}", flush=True)
                timings[name] = elapsed / len(samples)
    metadata = {
        "model": checkpoint["arm"], "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256(checkpoint_path), "base_short_side": base_short,
        "target_short_sides": {str(scale): patch_grid_short_side(base_short, scale) for scale in SCALES},
        "actual_resized_shapes": {name: sorted(list(values)) for name, values in shapes.items()},
        "seconds_per_image": timings, "peak_mps_driver_bytes": peak,
    }
    return cache, metadata


def infer_yolo(
    checkpoint_path: Path, samples: list[Any], device_name: str,
) -> tuple[dict[str, dict[int, list[TTAPrediction]]], dict[str, Any]]:
    from ultralytics import YOLO, settings

    settings.update({"wandb": False})
    model = YOLO(str(checkpoint_path))
    cache: dict[str, dict[int, list[TTAPrediction]]] = {}
    timings: dict[str, float] = {}
    target_sizes = {scale: int(round(640 * scale / 32)) * 32 for scale in SCALES}
    peak = int(torch.mps.driver_allocated_memory()) if torch.backends.mps.is_available() else 0
    for scale in SCALES:
        for flipped in FLIPS:
            name = augmentation_name(scale, flipped)
            cache[name] = {}
            elapsed = 0.0
            for index, sample in enumerate(samples, 1):
                with Image.open(sample.image_path) as opened:
                    image = opened.convert("RGB")
                if flipped:
                    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                started = time.perf_counter()
                result = model.predict(
                    source=image, conf=0.001, iou=0.50, max_det=300,
                    imgsz=target_sizes[scale], device=device_name, verbose=False, save=False,
                )[0]
                if torch.backends.mps.is_available():
                    torch.mps.synchronize()
                    peak = max(peak, int(torch.mps.driver_allocated_memory()))
                elapsed += time.perf_counter() - started
                rows = []
                if result.boxes is not None:
                    for box, score, cls in zip(
                        result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(),
                        result.boxes.cls.cpu().tolist(),
                    ):
                        if int(cls) != 0:
                            continue
                        if flipped:
                            box = invert_horizontal_box(box, image.width)
                        clipped = clip_box(box, image.width, image.height)
                        if clipped is not None:
                            rows.append(TTAPrediction(clipped, float(score)))
                cache[name][int(sample.image_id)] = rows
                if index % 100 == 0 or index == len(samples):
                    print(f"yolo11s {name}: {index}/{len(samples)}", flush=True)
            timings[name] = elapsed / len(samples)
    return cache, {
        "model": "yolo11s", "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256(checkpoint_path),
        "target_imgsz": {str(scale): size for scale, size in target_sizes.items()},
        "seconds_per_image": timings, "peak_mps_driver_bytes": peak,
    }


def fuse_cache(
    cache: dict[str, dict[int, list[TTAPrediction]]], image_ids: list[int],
    sources: tuple[tuple[float, bool], ...], method: str, iou: float,
) -> tuple[dict[int, list[TTAPrediction]], float]:
    started = time.perf_counter()
    source_names = [augmentation_name(scale, flip) for scale, flip in sources]
    result = {
        image_id: fuse_predictions(
            [cache[name][image_id] for name in source_names], method, iou, 300
        )
        for image_id in image_ids
    }
    return result, (time.perf_counter() - started) / len(image_ids)


def choose_operating_point(
    gt: dict[int, list[EvaluationGroundTruth]], image_ids: list[int],
    rows: dict[int, list[TTAPrediction]],
) -> tuple[dict[str, Any], dict[str, Any], list[EvaluationPrediction]]:
    flat, by_image = prediction_maps(rows, image_ids)
    sweep = evaluate_confidence_sweep(
        gt, by_image, image_ids, THRESHOLDS, iou_threshold=0.50, fp_budgets=(FP_BUDGET,)
    )
    operating = sweep["matched_false_positive_budgets"][str(FP_BUDGET)]
    if operating is None:
        raise RuntimeError("No confidence threshold satisfies calibration FP budget")
    coco = evaluate_coco_style([item for image_id in image_ids for item in gt[image_id]], flat, image_ids)
    return operating, coco, flat


def matched_annotations(
    gt: dict[int, list[EvaluationGroundTruth]], rows: dict[int, list[EvaluationPrediction]],
    image_ids: list[int], threshold: float, iou: float = 0.50,
) -> set[tuple[int, int | str | None]]:
    matched: set[tuple[int, int | str | None]] = set()
    for image_id in image_ids:
        ground = [
            {"box": item.box, "visibility_level": item.visibility_level,
             "annotation_id": item.annotation_id}
            for item in gt[image_id]
        ]
        predictions = [
            {"box": item.box, "confidence": item.confidence}
            for item in rows[image_id] if item.confidence >= threshold
        ]
        matches, _, _, _, _ = evaluate_image_matches(ground, predictions, iou)
        for match in matches:
            matched.add((image_id, ground[match["gt_index"]]["annotation_id"]))
    return matched


def size_recall(
    gt: dict[int, list[EvaluationGroundTruth]], rows: dict[int, list[EvaluationPrediction]],
    image_ids: list[int], threshold: float,
) -> dict[str, Any]:
    stats = {name: {"ground_truth": 0, "matched": 0} for name in ("small", "medium", "large")}
    for image_id in image_ids:
        ground = gt[image_id]
        predictions = [
            {"box": item.box, "confidence": item.confidence}
            for item in rows[image_id] if item.confidence >= threshold
        ]
        raw_gt = [{"box": item.box, "visibility_level": item.visibility_level} for item in ground]
        matches, _, _, _, _ = evaluate_image_matches(raw_gt, predictions, 0.50)
        matched_indices = {item["gt_index"] for item in matches}
        for index, item in enumerate(ground):
            width, height = item.box[2] - item.box[0], item.box[3] - item.box[1]
            area = width * height
            name = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            stats[name]["ground_truth"] += 1
            stats[name]["matched"] += int(index in matched_indices)
    for row in stats.values():
        row["recall"] = row["matched"] / row["ground_truth"] if row["ground_truth"] else None
    return stats


def localization_coverage(
    gt: dict[int, list[EvaluationGroundTruth]], rows: dict[int, list[EvaluationPrediction]],
    image_ids: list[int], threshold: float, iou: float,
) -> int:
    return len(matched_annotations(gt, rows, image_ids, threshold, iou))


def run_model(
    label: str, infer: Callable[[list[Any]], tuple[dict[str, dict[int, list[TTAPrediction]]], dict[str, Any]]],
    calibration: list[Any], evaluation: list[Any], output_dir: Path, tracker: ExperimentTracker,
) -> dict[str, Any]:
    cal_gt, cal_ids = maps(calibration)
    eval_gt, eval_ids = maps(evaluation)
    cal_cache, cal_meta = infer(calibration)
    eval_cache, eval_meta = infer(evaluation)
    model_dir = output_dir / label
    model_dir.mkdir(parents=True)
    (model_dir / "calibration_augmentation_predictions.json").write_text(
        json.dumps(serialize_cache(cal_cache)) + "\n", encoding="utf-8"
    )
    (model_dir / "val600_augmentation_predictions.json").write_text(
        json.dumps(serialize_cache(eval_cache)) + "\n", encoding="utf-8"
    )
    selected: dict[str, Any] = {}
    cal_candidates: dict[str, list[dict[str, Any]]] = {}
    for config, sources in CONFIGURATIONS.items():
        candidates = []
        for method, iou in PARAMETERS[config]:
            fused, fusion_seconds = fuse_cache(cal_cache, cal_ids, sources, method, iou)
            operating, coco, _ = choose_operating_point(cal_gt, cal_ids, fused)
            candidates.append({
                "method": method, "iou": iou, "threshold": operating["confidence_threshold"],
                "recall": operating["overall"]["recall"],
                "R20": operating["by_visibility"].get("20", {}).get("recall", 0.0),
                "R40": operating["by_visibility"].get("40", {}).get("recall", 0.0),
                "precision": operating["overall"]["precision"],
                "fp_per_image": operating["false_positives_per_image"],
                "AP": coco["AP"], "AP75": coco["AP75"],
                "fusion_seconds_per_image": fusion_seconds,
            })
        cal_candidates[config] = candidates
        selected[config] = max(
            candidates,
            key=lambda row: (
                row["recall"], row["R20"] + row["R40"], row["AP75"],
                row["precision"], -row["fp_per_image"],
            ),
        )
    results = []
    eval_maps: dict[str, dict[int, list[EvaluationPrediction]]] = {}
    for config, sources in CONFIGURATIONS.items():
        choice = selected[config]
        fused, fusion_seconds = fuse_cache(
            eval_cache, eval_ids, sources, choice["method"], choice["iou"]
        )
        flat, by_image = prediction_maps(fused, eval_ids)
        eval_maps[config] = by_image
        coco = evaluate_coco_style(
            [item for image_id in eval_ids for item in eval_gt[image_id]], flat, eval_ids
        )
        locked = evaluate_custom_metrics(
            eval_gt, by_image, eval_ids, choice["threshold"], 0.50
        )
        source_names = [augmentation_name(scale, flip) for scale, flip in sources]
        latency = sum(eval_meta["seconds_per_image"][name] for name in source_names) + fusion_seconds
        results.append({
            "model": label, "configuration": config, "sources": source_names,
            "fusion_method": choice["method"], "fusion_iou": choice["iou"],
            "calibration_threshold": choice["threshold"],
            "calibration_fp_per_image": choice["fp_per_image"],
            "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"],
            "precision": locked["overall"]["precision"],
            "recall": locked["overall"]["recall"],
            "R20": locked["by_visibility"].get("20", {}).get("recall", 0.0),
            "R40": locked["by_visibility"].get("40", {}).get("recall", 0.0),
            "R70": locked["by_visibility"].get("70", {}).get("recall", 0.0),
            "R100": locked["by_visibility"].get("100", {}).get("recall", 0.0),
            "false_positives_per_image": locked["false_positives_per_image"],
            "true_positives": locked["overall"]["true_positives"],
            "false_positives": locked["overall"]["false_positives"],
            "false_negatives": locked["overall"]["false_negatives"],
            "iou75_gt_coverage": localization_coverage(
                eval_gt, by_image, eval_ids, choice["threshold"], 0.75
            ),
            "size_recall": size_recall(eval_gt, by_image, eval_ids, choice["threshold"]),
            "seconds_per_image": latency,
            "peak_mps_driver_bytes": eval_meta["peak_mps_driver_bytes"],
        })
        (model_dir / f"{config}_val600_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(flat)) + "\n", encoding="utf-8"
        )
    baseline = next(row for row in results if row["configuration"] == "A_baseline")
    baseline_matches = matched_annotations(
        eval_gt, eval_maps["A_baseline"], eval_ids, baseline["calibration_threshold"]
    )
    for row in results:
        matches = matched_annotations(
            eval_gt, eval_maps[row["configuration"]], eval_ids, row["calibration_threshold"]
        )
        row["recovered_vs_baseline"] = len(matches - baseline_matches)
        row["lost_vs_baseline"] = len(baseline_matches - matches)
        tracker.log({f"val600/{row['configuration']}": row})
    summary = {
        "model": label, "calibration_images": len(calibration),
        "evaluation_images": len(evaluation), "fp_budget": FP_BUDGET,
        "calibration_candidates": cal_candidates, "selected": selected,
        "results": results, "calibration_inference": cal_meta,
        "evaluation_inference": eval_meta,
        "wandb_run_id": tracker.run_id, "wandb_url": tracker.run_url,
    }
    (model_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    tracker.update_summary({"best_AP75": max(row["AP75"] for row in results)})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--frozen-checkpoint", type=Path, required=True)
    parser.add_argument("--lora-checkpoint", type=Path, required=True)
    parser.add_argument("--yolo-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("frozen", "lora", "yolo11s"),
                        default=("frozen", "lora", "yolo11s"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16A.1 actual inference requires online W&B")
    calibration = collect_samples(args.root, args.calibration_manifest)
    evaluation = collect_samples(args.root, args.evaluation_manifest)
    validate_split_isolation(
        [item.file_name for item in calibration], [item.file_name for item in evaluation]
    )
    args.output_dir.mkdir(parents=True)
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    base_tracking = wandb_config_from_args(args)
    checkpoints = {
        "frozen": args.frozen_checkpoint,
        "lora": args.lora_checkpoint,
        "yolo11s": args.yolo_checkpoint,
    }
    summaries = []
    for label in args.models:
        tracker = ExperimentTracker.start(
            WandbConfig(
                mode="online", project=base_tracking.project, entity=base_tracking.entity,
                run_name=f"phase16a1_{label}_multiscale_tta",
                group=base_tracking.group or "phase16a1_forestpersons_multiscale_tta",
                tags=(*base_tracking.tags, "phase16a1", "tta", label),
                directory=base_tracking.directory,
            ),
            config={
                "phase": "16A.1", "model": label,
                "checkpoint": str(checkpoints[label].resolve()),
                "calibration_manifest": str(args.calibration_manifest.resolve()),
                "evaluation_manifest": str(args.evaluation_manifest.resolve()),
                "scales": list(SCALES), "horizontal_flip": True,
                "configurations": {key: list(value) for key, value in CONFIGURATIONS.items()},
                "fp_budget": FP_BUDGET, "threshold_selection": "calibration200 only",
            },
            job_type="evaluation",
        )
        try:
            if label == "yolo11s":
                infer = lambda samples, p=checkpoints[label]: infer_yolo(p, samples, args.device)
            else:
                infer = lambda samples, p=checkpoints[label]: infer_dino(p, samples, device)
            summaries.append(
                run_model(label, infer, calibration, evaluation, args.output_dir, tracker)
            )
        finally:
            tracker.finish()
    protocol = {
        "calibration_manifest": str(args.calibration_manifest.resolve()),
        "calibration_manifest_sha256": sha256(args.calibration_manifest),
        "evaluation_manifest": str(args.evaluation_manifest.resolve()),
        "evaluation_manifest_sha256": sha256(args.evaluation_manifest),
        "models": list(args.models), "scales": list(SCALES),
        "configurations": {key: list(value) for key, value in CONFIGURATIONS.items()},
        "parameter_grid": {key: list(value) for key, value in PARAMETERS.items()},
        "fp_budget": FP_BUDGET,
        "selection": "maximize calibration recall, then R20+R40, AP75, precision, lower FP",
        "summaries": [str((args.output_dir / item["model"] / "summary.json").resolve()) for item in summaries],
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "models": list(args.models)}, indent=2))


if __name__ == "__main__":
    main()
