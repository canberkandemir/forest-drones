#!/usr/bin/env python3
"""Calibration-locked evaluation of matched frozen-MVR FCOS and DETR heads."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forestpersons import ForestPersonsDataset
from forestpersons.dinov3_detector import DINOv3MVRFCOSHead, cache_path_for_file, decode_fcos_predictions, load_feature_cache, load_mvr_feature_cache
from forestpersons.dinov3_mvr_detr import MVRDETRHead, decode_detr_predictions
from forestpersons.evaluation import EvaluationPrediction, annotations_to_eval_ground_truth, box_iou, evaluate_coco_style, evaluate_confidence_sweep, evaluate_custom_metrics


THRESHOLDS = (0.0, 0.001, 0.002, 0.005) + tuple(value / 100 for value in range(1, 101))


def collect(root: Path, manifest: Path) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    result = []
    for item in json.loads(manifest.read_text(encoding="utf-8"))["images"]:
        sample = by_id[int(item["image_id"])]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={item['image_id']}")
        result.append(sample)
    return result


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arm = checkpoint.get("arm")
    if arm == "detr":
        model: torch.nn.Module = MVRDETRHead()
    elif arm == "fcos":
        model = DINOv3MVRFCOSHead()
    else:
        raise ValueError(f"Unsupported pilot checkpoint arm: {arm}")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), checkpoint


def infer(
    checkpoint_path: Path,
    samples: list[Any],
    final_cache: Path,
    mvr_cache: Path,
    device: torch.device,
) -> tuple[dict[int, list[Any]], dict[int, list[EvaluationPrediction]], float, dict[str, Any]]:
    model, checkpoint = load_model(checkpoint_path, device)
    ground_truth: dict[int, list[Any]] = {}
    predictions: dict[int, list[EvaluationPrediction]] = {}
    elapsed = 0.0
    with torch.inference_mode():
        for sample in samples:
            final, info = load_feature_cache(cache_path_for_file(final_cache, sample.file_name))
            intermediate, mvr_info, layers = load_mvr_feature_cache(cache_path_for_file(mvr_cache, sample.file_name))
            if info != mvr_info or layers != (3, 6, 9):
                raise ValueError(f"MVR cache mismatch for {sample.file_name}")
            features = torch.cat((intermediate, final.unsqueeze(0)), dim=0).to(device)
            started = time.perf_counter()
            output = model(features)
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed += time.perf_counter() - started
            if checkpoint["arm"] == "detr":
                decoded = decode_detr_predictions(output, info, confidence_threshold=0.0)
            else:
                decoded = decode_fcos_predictions(*[value.detach().cpu() for value in output], info, conf_threshold=0.001, nms_threshold=0.50, topk=300)
            image_id = int(sample.image_id)
            ground_truth[image_id] = annotations_to_eval_ground_truth(image_id, sample.annotations)
            predictions[image_id] = [EvaluationPrediction(image_id, item["box"], item["confidence"]) for item in decoded]
    return ground_truth, predictions, elapsed, checkpoint


def flatten(mapping: dict[int, list[Any]]) -> list[Any]:
    return [item for values in mapping.values() for item in values]


def coverage(ground_truth: dict[int, list[Any]], predictions: dict[int, list[EvaluationPrediction]]) -> dict[str, Any]:
    best = []
    by_visibility: dict[int, list[float]] = {}
    for image_id, targets in ground_truth.items():
        candidates = predictions.get(image_id, [])
        for target in targets:
            value = max((box_iou(target.box, candidate.box) for candidate in candidates), default=0.0)
            best.append(value)
            if target.visibility_level is not None:
                by_visibility.setdefault(int(target.visibility_level), []).append(value)
    return {
        "ground_truth": len(best),
        "iou_ge_050": sum(value >= 0.50 for value in best),
        "iou_ge_050_fraction": float(np.mean(np.asarray(best) >= 0.50)) if best else 0.0,
        "iou_ge_075": sum(value >= 0.75 for value in best),
        "iou_ge_075_fraction": float(np.mean(np.asarray(best) >= 0.75)) if best else 0.0,
        "mean_best_iou": float(np.mean(best)) if best else 0.0,
        "by_visibility": {
            str(key): {
                "count": len(values), "mean_best_iou": float(np.mean(values)),
                "iou_ge_075_fraction": float(np.mean(np.asarray(values) >= 0.75)),
            } for key, values in sorted(by_visibility.items())
        },
        "scope": "best IoU among postprocessed candidates before the locked confidence threshold",
    }


def matched_ids(ground_truth: dict[int, list[Any]], predictions: dict[int, list[EvaluationPrediction]], threshold: float) -> set[tuple[int, Any]]:
    result = set()
    for image_id, targets in ground_truth.items():
        candidates = sorted((item for item in predictions.get(image_id, []) if item.confidence >= threshold), key=lambda item: item.confidence, reverse=True)
        unmatched = set(range(len(targets)))
        for candidate in candidates:
            if not unmatched:
                break
            best = max(unmatched, key=lambda index: box_iou(targets[index].box, candidate.box))
            if box_iou(targets[best].box, candidate.box) >= 0.50:
                result.add((image_id, targets[best].annotation_id))
                unmatched.remove(best)
    return result


def save_predictions(path: Path, predictions: dict[int, list[EvaluationPrediction]]) -> None:
    rows = [{"image_id": image_id, "box": list(item.box), "confidence": item.confidence} for image_id, items in predictions.items() for item in items]
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--calibration-final-cache", type=Path, required=True)
    parser.add_argument("--calibration-mvr-cache", type=Path, required=True)
    parser.add_argument("--evaluation-final-cache", type=Path, required=True)
    parser.add_argument("--evaluation-mvr-cache", type=Path, required=True)
    parser.add_argument("--fcos-checkpoint", type=Path, required=True)
    parser.add_argument("--detr-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    calibration_samples = collect(args.root, args.calibration_manifest)
    evaluation_samples = collect(args.root, args.evaluation_manifest)
    result: dict[str, Any] = {"protocol": {"calibration_images": len(calibration_samples), "evaluation_images": len(evaluation_samples), "iou": 0.50, "fp_budget": 0.425, "threshold_selection": "calibration200 only", "detr_nms": False, "fcos_nms_iou": 0.50}}
    all_outputs = {}
    for name, checkpoint_path in (("fcos", args.fcos_checkpoint), ("detr", args.detr_checkpoint)):
        cal_gt, cal_predictions, cal_time, checkpoint = infer(checkpoint_path, calibration_samples, args.calibration_final_cache, args.calibration_mvr_cache, device)
        cal_ids = [int(sample.image_id) for sample in calibration_samples]
        sweep = evaluate_confidence_sweep(cal_gt, cal_predictions, cal_ids, THRESHOLDS, iou_threshold=0.50, fp_budgets=(0.425,))
        selected = sweep["matched_false_positive_budgets"]["0.425"]
        if selected is None:
            raise RuntimeError(f"No calibration operating point for {name}")
        threshold = float(selected["confidence_threshold"])
        eval_gt, eval_predictions, eval_time, _ = infer(checkpoint_path, evaluation_samples, args.evaluation_final_cache, args.evaluation_mvr_cache, device)
        eval_ids = [int(sample.image_id) for sample in evaluation_samples]
        locked = evaluate_custom_metrics(eval_gt, eval_predictions, eval_ids, threshold, iou_threshold=0.50)
        coco = evaluate_coco_style(flatten(eval_gt), flatten(eval_predictions), eval_ids)
        model_result = {
            "checkpoint": str(checkpoint_path.resolve()), "completed_epoch": checkpoint["completed_epoch"],
            "calibration_selected": selected, "locked_threshold": threshold,
            "evaluation_locked": locked, "coco": coco, "candidate_coverage": coverage(eval_gt, eval_predictions),
            "latency_seconds_per_image": eval_time / len(evaluation_samples),
            "calibration_latency_seconds_per_image": cal_time / len(calibration_samples),
            "training_history": checkpoint.get("history", []),
            "training_runtime_seconds": checkpoint.get("runtime_seconds"),
            "peak_mps_driver_bytes": checkpoint.get("peak_mps_driver_bytes"),
        }
        result[name] = model_result
        all_outputs[name] = (eval_gt, eval_predictions, threshold)
        save_predictions(args.output_dir / f"{name}_val600_predictions.json", eval_predictions)
        (args.output_dir / f"{name}_calibration_sweep.json").write_text(json.dumps(sweep, indent=2) + "\n", encoding="utf-8")

    fcos_ids = matched_ids(*all_outputs["fcos"])
    detr_ids = matched_ids(*all_outputs["detr"])
    result["paired"] = {
        "both": len(fcos_ids & detr_ids), "fcos_only": len(fcos_ids - detr_ids),
        "detr_only": len(detr_ids - fcos_ids), "neither": len(flatten(all_outputs["fcos"][0])) - len(fcos_ids | detr_ids),
    }
    (args.output_dir / "comparison_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("model", "AP", "AP50", "AP75", "AR100", "recall", "R20", "R40", "precision", "fp_per_image", "iou75_coverage", "threshold", "latency_seconds_per_image"))
        writer.writeheader()
        for name in ("fcos", "detr"):
            item, locked = result[name], result[name]["evaluation_locked"]
            writer.writerow({
                "model": name, "AP": item["coco"]["AP"], "AP50": item["coco"]["AP50"], "AP75": item["coco"]["AP75"],
                "AR100": item["coco"]["AR_by_max_dets"]["100"], "recall": locked["overall"]["recall"],
                "R20": locked["by_visibility"].get("20", {}).get("recall"), "R40": locked["by_visibility"].get("40", {}).get("recall"),
                "precision": locked["overall"]["precision"], "fp_per_image": locked["false_positives_per_image"],
                "iou75_coverage": item["candidate_coverage"]["iou_ge_075_fraction"], "threshold": item["locked_threshold"],
                "latency_seconds_per_image": item["latency_seconds_per_image"],
            })
    print(json.dumps({name: {"AP": result[name]["coco"]["AP"], "AP75": result[name]["coco"]["AP75"], "recall": result[name]["evaluation_locked"]["overall"]["recall"], "fp_per_image": result[name]["evaluation_locked"]["false_positives_per_image"]} for name in ("fcos", "detr")}, indent=2))


if __name__ == "__main__":
    main()
