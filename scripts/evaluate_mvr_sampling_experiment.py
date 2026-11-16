#!/usr/bin/env python3
"""Calibration-locked comparison of frozen Full-MVR sampling experiments."""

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
from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    DINOv3NNUNetMVRFCOSHead,
    DINOv3UNetMVRFCOSHead,
    cache_path_for_file,
    decode_fcos_predictions,
    load_feature_cache,
    load_mvr_feature_cache,
)
from forestpersons.dinov3_dfl import (
    DINOv3MVRDFLFCOSHead,
    decode_dfl_fcos_predictions,
    decode_dfl_raw_candidate_arrays,
)
from forestpersons.mvr_postprocessing import decode_raw_candidate_arrays
from forestpersons.evaluation import (
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)


THRESHOLDS = (0.001, 0.005) + tuple(value / 100 for value in range(1, 101))
FP_BUDGETS = (0.15, 0.25, 0.35, 0.425)


def collect(root: Path, manifest: Path, dataset_split: str = "val") -> list[Any]:
    dataset = ForestPersonsDataset(root, split=dataset_split)
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    samples = []
    for item in json.loads(manifest.read_text(encoding="utf-8"))["images"]:
        sample = by_id[int(item["image_id"])]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={item['image_id']}")
        samples.append(sample)
    return samples


def parse_models(values: list[str]) -> dict[str, Path]:
    models = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or name in models:
            raise ValueError("Each --model must be a unique NAME=CHECKPOINT")
        models[name] = Path(path)
    if "baseline" not in models:
        raise ValueError("A model named baseline is required for paired comparisons")
    return models


def run_model(
    checkpoint_path: Path,
    samples: list[Any],
    final_cache_root: Path,
    mvr_cache_root: Path,
    device: torch.device,
) -> tuple[
    dict[int, list[Any]],
    dict[int, list[EvaluationPrediction]],
    float,
    dict[str, Any],
    dict[str, Any],
]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arm = checkpoint.get("arm")
    if arm not in {"mvr", "unet", "nnunet"}:
        raise ValueError(f"Not a Full-MVR/decoder checkpoint: {checkpoint_path}")
    tower_mode = checkpoint.get("tower_mode", "shared")
    regression_mode = checkpoint.get("regression_mode", "smooth_l1_log")
    if arm == "unet":
        reg_max = None
        model = DINOv3UNetMVRFCOSHead().to(device)
        stride = 8
    elif arm == "nnunet":
        reg_max = None
        model = DINOv3NNUNetMVRFCOSHead().to(device)
        stride = 8
    elif regression_mode == "dfl":
        reg_max = int(checkpoint.get("reg_max", 32))
        model = DINOv3MVRDFLFCOSHead(reg_max=reg_max).to(device)
        stride = 16
    else:
        reg_max = None
        model = DINOv3MVRFCOSHead(tower_mode=tower_mode).to(device)
        stride = 16
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    gt = {}
    predictions = {}
    elapsed = 0.0
    raw_best_gt_ious: list[float] = []
    top300_best_gt_ious: list[float] = []
    top300_scores: list[float] = []
    top300_ious: list[float] = []
    distance_entropies: list[float] = []
    with torch.inference_mode():
        for sample in samples:
            final, info = load_feature_cache(cache_path_for_file(final_cache_root, sample.file_name))
            intermediate, mvr_info, layers = load_mvr_feature_cache(
                cache_path_for_file(mvr_cache_root, sample.file_name)
            )
            if info != mvr_info or layers != (3, 6, 9):
                raise ValueError(f"MVR cache mismatch for {sample.file_name}")
            features = torch.cat((intermediate, final.unsqueeze(0)), dim=0).to(device)
            started = time.perf_counter()
            logits, raw_box, centerness = model(features)
            if regression_mode == "dfl":
                raw = decode_dfl_raw_candidate_arrays(
                    logits.detach().cpu(), raw_box.detach().cpu(), centerness.detach().cpu(),
                    info, reg_max=reg_max,
                )
                decoded = decode_dfl_fcos_predictions(
                    logits.detach().cpu(), raw_box.detach().cpu(), centerness.detach().cpu(),
                    info, reg_max=reg_max, conf_threshold=0.001,
                    nms_threshold=0.50, topk=300,
                )
            else:
                raw = decode_raw_candidate_arrays(
                    logits.detach().cpu(), raw_box.detach().cpu(), centerness.detach().cpu(), info,
                    stride=stride,
                )
                decoded = decode_fcos_predictions(
                    logits.detach().cpu(), raw_box.detach().cpu(), centerness.detach().cpu(), info,
                    conf_threshold=0.001, nms_threshold=0.50, topk=300, stride=stride,
                )
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed += time.perf_counter() - started
            image_id = int(sample.image_id)
            gt[image_id] = annotations_to_eval_ground_truth(image_id, sample.annotations)
            raw_diagnostics = raw_candidate_diagnostics(raw, gt[image_id], topk=300)
            raw_best_gt_ious.extend(raw_diagnostics["best_gt_ious"])
            top300_best_gt_ious.extend(raw_diagnostics["topk_best_gt_ious"])
            top300_scores.extend(raw_diagnostics["topk_scores"])
            top300_ious.extend(raw_diagnostics["topk_ious"])
            if "distance_entropy" in raw:
                distance_entropies.extend(raw["distance_entropy"].astype(float).tolist())
            predictions[image_id] = [
                EvaluationPrediction(image_id, item["box"], float(item["confidence"]))
                for item in decoded
            ]
    correlation = spearman(top300_scores, top300_ious)
    raw_geometry = {
        "ground_truth": len(raw_best_gt_ious),
        "best_raw_iou_mean": float(np.mean(raw_best_gt_ious)) if raw_best_gt_ious else 0.0,
        "best_raw_iou_ge_050": sum(value >= 0.50 for value in raw_best_gt_ious),
        "best_raw_iou_ge_075": sum(value >= 0.75 for value in raw_best_gt_ious),
        "top300_pre_nms_iou_ge_050": sum(value >= 0.50 for value in top300_best_gt_ious),
        "top300_pre_nms_iou_ge_075": sum(value >= 0.75 for value in top300_best_gt_ious),
        "pre_nms_top300_score_iou_spearman": correlation,
        "candidate_scope": "all decoded grid boxes for coverage; canonical-score top-300 before NMS for correlation",
    }
    if regression_mode == "dfl":
        raw_geometry["mean_distance_entropy"] = float(
            np.mean(distance_entropies)
        ) if distance_entropies else 0.0
        raw_geometry["reg_max"] = reg_max
    return gt, predictions, elapsed, checkpoint, raw_geometry


def _candidate_iou_matrix(boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(boxes), len(gt_boxes)), dtype=np.float32)
    left_top = np.maximum(boxes[:, None, :2], gt_boxes[None, :, :2])
    right_bottom = np.minimum(boxes[:, None, 2:], gt_boxes[None, :, 2:])
    size = np.clip(right_bottom - left_top, 0.0, None)
    intersection = size[..., 0] * size[..., 1]
    box_area = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1], 0.0, None
    )
    gt_area = np.clip(gt_boxes[:, 2] - gt_boxes[:, 0], 0.0, None) * np.clip(
        gt_boxes[:, 3] - gt_boxes[:, 1], 0.0, None
    )
    union = np.maximum(box_area[:, None] + gt_area[None, :] - intersection, 1e-12)
    return intersection / union


def raw_candidate_diagnostics(
    raw: dict[str, np.ndarray], annotations: list[Any], topk: int,
) -> dict[str, list[float]]:
    boxes = np.asarray(raw["boxes"], dtype=np.float32)
    gt_boxes = np.asarray([item.box for item in annotations], dtype=np.float32).reshape(-1, 4)
    ious = _candidate_iou_matrix(boxes, gt_boxes)
    best_gt = ious.max(axis=0) if ious.shape[0] else np.zeros(len(gt_boxes), dtype=np.float32)
    candidate_ious = ious.max(axis=1) if ious.shape[1] else np.zeros(len(boxes), dtype=np.float32)
    scores = np.sqrt(
        np.clip(raw["class_scores"] * raw["centerness_scores"], 0.0, 1.0)
    )
    count = min(topk, len(scores))
    order = np.argsort(-scores, kind="stable")[:count]
    topk_best_gt = (
        ious[order].max(axis=0)
        if len(order) and ious.shape[1]
        else np.zeros(len(gt_boxes), dtype=np.float32)
    )
    return {
        "best_gt_ious": best_gt.astype(float).tolist(),
        "topk_best_gt_ious": topk_best_gt.astype(float).tolist(),
        "topk_scores": scores[order].astype(float).tolist(),
        "topk_ious": candidate_ious[order].astype(float).tolist(),
    }


def spearman(first: list[float], second: list[float]) -> float:
    if len(first) <= 1:
        return 0.0
    first_ranks = _ranks(np.asarray(first))
    second_ranks = _ranks(np.asarray(second))
    if np.std(first_ranks) == 0 or np.std(second_ranks) == 0:
        return 0.0
    return float(np.corrcoef(first_ranks, second_ranks)[0, 1])


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def localization_diagnostics(
    gt: dict[int, list[Any]], predictions: dict[int, list[EvaluationPrediction]]
) -> dict[str, Any]:
    best_ious = []
    scores = []
    prediction_ious = []
    for image_id, annotations in gt.items():
        image_predictions = predictions[image_id]
        for annotation in annotations:
            best_ious.append(
                max((box_iou(annotation.box, prediction.box) for prediction in image_predictions), default=0.0)
            )
        for prediction in image_predictions:
            scores.append(float(prediction.confidence))
            prediction_ious.append(
                max((box_iou(prediction.box, annotation.box) for annotation in annotations), default=0.0)
            )
    correlation = 0.0
    if len(scores) > 1:
        score_ranks = _ranks(np.asarray(scores))
        iou_ranks = _ranks(np.asarray(prediction_ious))
        if np.std(score_ranks) > 0 and np.std(iou_ranks) > 0:
            correlation = float(np.corrcoef(score_ranks, iou_ranks)[0, 1])
    return {
        "ground_truth": len(best_ious),
        "best_candidate_iou_mean": float(np.mean(best_ious)) if best_ious else 0.0,
        "best_candidate_iou_ge_050": sum(value >= 0.50 for value in best_ious),
        "best_candidate_iou_ge_075": sum(value >= 0.75 for value in best_ious),
        "score_best_gt_iou_spearman": correlation,
        "candidate_scope": "saved post-threshold, post-top-300, post-NMS predictions",
    }


def flattened(mapping: dict[int, list[Any]], image_ids: list[int]) -> list[Any]:
    return [item for image_id in image_ids for item in mapping[image_id]]


def box_iou(first: list[float], second: list[float]) -> float:
    left = max(first[0], second[0]); top = max(first[1], second[1])
    right = min(first[2], second[2]); bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / (a + b - intersection) if a + b - intersection > 0 else 0.0


def detected_annotations(
    gt: dict[int, list[Any]], predictions: dict[int, list[EvaluationPrediction]], threshold: float,
) -> set[tuple[int, int]]:
    detected = set()
    for image_id, annotations in gt.items():
        unmatched = set(range(len(annotations)))
        ranked = sorted(
            (item for item in predictions[image_id] if item.confidence >= threshold),
            key=lambda item: item.confidence,
            reverse=True,
        )
        for prediction in ranked:
            best = max(unmatched, key=lambda index: box_iou(prediction.box, annotations[index].box), default=None)
            if best is not None and box_iou(prediction.box, annotations[best].box) >= 0.50:
                unmatched.remove(best)
                detected.add((image_id, int(annotations[best].annotation_id)))
    return detected


def recall_by_pose(
    gt: dict[int, list[Any]],
    predictions: dict[int, list[EvaluationPrediction]],
    threshold: float,
) -> dict[str, dict[str, float | int]]:
    counts: dict[str, dict[str, int]] = {}
    for image_id, annotations in gt.items():
        for annotation in annotations:
            pose = str(annotation.pose or "unknown")
            counts.setdefault(pose, {"ground_truth": 0, "true_positives": 0})
            counts[pose]["ground_truth"] += 1
        unmatched = set(range(len(annotations)))
        ranked = sorted(
            (item for item in predictions[image_id] if item.confidence >= threshold),
            key=lambda item: item.confidence,
            reverse=True,
        )
        for prediction in ranked:
            best = max(
                unmatched,
                key=lambda index: box_iou(prediction.box, annotations[index].box),
                default=None,
            )
            if best is not None and box_iou(prediction.box, annotations[best].box) >= 0.50:
                pose = str(annotations[best].pose or "unknown")
                counts[pose]["true_positives"] += 1
                unmatched.remove(best)
    return {
        pose: {
            **values,
            "recall": values["true_positives"] / values["ground_truth"]
            if values["ground_truth"] else 0.0,
        }
        for pose, values in sorted(counts.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--calibration-dataset-split", default="val")
    parser.add_argument("--target-dataset-split", default="val")
    parser.add_argument("--calibration-name", default="calibration200")
    parser.add_argument("--calibration-final-cache", type=Path, required=True)
    parser.add_argument("--calibration-mvr-cache", type=Path, required=True)
    parser.add_argument("--holdout-final-cache", type=Path, required=True)
    parser.add_argument("--holdout-mvr-cache", type=Path, required=True)
    parser.add_argument(
        "--target-name",
        default="holdout1200",
        help="Output label for the locked evaluation split (for example val600)",
    )
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    models = parse_models(args.model)
    calibration = collect(
        args.root, args.calibration_manifest, args.calibration_dataset_split
    )
    holdout = collect(args.root, args.holdout_manifest, args.target_dataset_split)
    if {int(item.image_id) for item in calibration} & {int(item.image_id) for item in holdout}:
        raise ValueError("Calibration and holdout image IDs overlap")
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    summary: dict[str, Any] = {"models": {}, "paired_at_0.425": {}}
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "mvr_sampling_evaluation",
            "calibration_split": args.calibration_name,
            "target_split": args.target_name,
            "calibration_manifest": str(args.calibration_manifest.resolve()),
            "target_manifest": str(args.holdout_manifest.resolve()),
            "models": {name: str(path.resolve()) for name, path in models.items()},
            "fp_budgets": list(FP_BUDGETS),
            "matching_iou": 0.50,
            "device": str(device),
        },
        job_type="evaluation",
    )
    locked_sets = {}
    csv_rows = []
    for name, checkpoint_path in models.items():
        model_result = {}
        locked_thresholds = {}
        holdout_gt = holdout_predictions = None
        for split_name, samples, final_cache, mvr_cache in (
            (args.calibration_name, calibration, args.calibration_final_cache, args.calibration_mvr_cache),
            (args.target_name, holdout, args.holdout_final_cache, args.holdout_mvr_cache),
        ):
            gt, predictions, seconds, checkpoint, raw_geometry = run_model(
                checkpoint_path, samples, final_cache, mvr_cache, device
            )
            image_ids = [int(item.image_id) for item in samples]
            coco = evaluate_coco_style(flattened(gt, image_ids), flattened(predictions, image_ids), image_ids)
            if split_name == args.calibration_name:
                sweep = evaluate_confidence_sweep(gt, predictions, image_ids, THRESHOLDS, 0.50, FP_BUDGETS)
                locked_thresholds = {
                    str(budget): sweep["matched_false_positive_budgets"][str(budget)]["confidence_threshold"]
                    for budget in FP_BUDGETS
                }
                metrics = sweep["matched_false_positive_budgets"]
            else:
                metrics = {
                    str(budget): evaluate_custom_metrics(
                        gt, predictions, image_ids, locked_thresholds[str(budget)], 0.50
                    )
                    for budget in FP_BUDGETS
                }
                holdout_gt, holdout_predictions = gt, predictions
            model_result[split_name] = {
                "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
                "AR100": coco["AR_by_max_dets"]["100"], "locked_metrics": metrics,
                "localization": localization_diagnostics(gt, predictions),
                "raw_geometry_and_ranking": raw_geometry,
                "seconds": seconds, "seconds_per_image": seconds / len(samples),
            }
            if split_name == args.target_name:
                model_result[split_name]["recall_by_pose_at_0.425"] = recall_by_pose(
                    gt,
                    predictions,
                    float(locked_thresholds["0.425"]),
                )
            prediction_rows = predictions_to_coco_results(flattened(predictions, image_ids))
            (args.output_dir / f"{name}_{split_name}_predictions_coco.json").write_text(
                json.dumps(prediction_rows) + "\n", encoding="utf-8"
            )
        model_result["checkpoint"] = str(checkpoint_path.resolve())
        model_result["tower_mode"] = checkpoint.get("tower_mode", "shared")
        model_result["parameter_counts"] = checkpoint.get("parameter_counts")
        model_result["training_runtime_seconds"] = checkpoint.get("runtime_seconds")
        model_result["sampling"] = checkpoint.get("sampling", {"strategy": "legacy_uniform"})
        summary["models"][name] = model_result
        threshold = locked_thresholds["0.425"]
        locked_sets[name] = detected_annotations(holdout_gt, holdout_predictions, threshold)
        for budget in FP_BUDGETS:
            metric = model_result[args.target_name]["locked_metrics"][str(budget)]
            csv_rows.append({
                "model": name, "budget": budget,
                "threshold": metric["confidence_threshold"],
                "recall": metric["overall"]["recall"],
                "precision": metric["overall"]["precision"],
                "R20": metric["by_visibility"].get("20", {}).get("recall", 0.0),
                "R40": metric["by_visibility"].get("40", {}).get("recall", 0.0),
                "R70": metric["by_visibility"].get("70", {}).get("recall", 0.0),
                "R100": metric["by_visibility"].get("100", {}).get("recall", 0.0),
                "FP_per_image": metric["false_positives_per_image"],
                "AP": model_result[args.target_name]["AP"],
                "AP50": model_result[args.target_name]["AP50"],
                "AP75": model_result[args.target_name]["AP75"],
                "AR100": model_result[args.target_name]["AR100"],
            })
    baseline = locked_sets["baseline"]
    for name, detections in locked_sets.items():
        if name != "baseline":
            summary["paired_at_0.425"][name] = {
                "new_model_only": len(detections - baseline),
                "baseline_only": len(baseline - detections),
                "both": len(baseline & detections),
            }
    calibration_candidates = {}
    for name, result in summary["models"].items():
        metric = result[args.calibration_name]["locked_metrics"]["0.425"]
        calibration_candidates[name] = {
            "threshold": metric["confidence_threshold"],
            "recall": metric["overall"]["recall"],
            "R20": metric["by_visibility"].get("20", {}).get("recall", 0.0),
            "R40": metric["by_visibility"].get("40", {}).get("recall", 0.0),
            "FP_per_image": metric["false_positives_per_image"],
            "AP": result[args.calibration_name]["AP"],
        }
    preferred = max(
        calibration_candidates,
        key=lambda name: (
            calibration_candidates[name]["R20"],
            calibration_candidates[name]["R40"],
            calibration_candidates[name]["recall"],
            calibration_candidates[name]["AP"],
        ),
    )
    summary["calibration_selection"] = {
        "preferred_model": preferred,
        "rule": (
            f"Among {args.calibration_name} operating points satisfying FP/image <=0.425, "
            "maximize R20, then R40, overall recall, and AP; never use holdout metrics."
        ),
        "candidates": calibration_candidates,
    }
    summary["protocol"] = {
        "threshold_selection": f"{args.calibration_name} only; applied unchanged to {args.target_name}",
        "IoU": 0.50, "NMS_IoU": 0.50, "candidate_floor": 0.001, "topk": 300,
        "holdout_limitation": (
            f"{args.target_name} has been examined by previous experiments and is not a fresh final test"
        ),
    }
    summary["protocol"]["target_name"] = args.target_name
    summary["protocol"]["threshold_selection"] = (
        f"{args.calibration_name} only; applied unchanged to {args.target_name}"
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    metrics_name = (
        "holdout_locked_metrics.csv"
        if args.target_name == "holdout1200"
        else f"{args.target_name}_locked_metrics.csv"
    )
    with (args.output_dir / metrics_name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader(); writer.writerows(csv_rows)
    tracker.log({"evaluation": summary}, step=0)
    tracker.update_summary({"evaluation": summary})
    tracker.finish()


if __name__ == "__main__":
    main()
