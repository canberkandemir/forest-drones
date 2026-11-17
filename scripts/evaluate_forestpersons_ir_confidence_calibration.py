#!/usr/bin/env python3
"""Fit Phase 7 thermal confidence methods on sequence056 and evaluate val600."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from forestpersons.detection import greedy_match
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.mvr_postprocessing import PostprocessConfig, postprocess_candidate_scores
from forestpersons.thermal_confidence import (
    CalibrationModel,
    RawCandidateStore,
    apply_calibration,
    apply_monotonic_mapping,
    assert_split_isolation,
    candidate_examples,
    fit_calibrators,
    pairwise_iou_numpy,
    reliability_metrics,
    spearman_correlation,
    split_calibration_images,
)
from forestpersons.thermal_generalization import evaluate_per_sequence, macro_operating_summary
from scripts.evaluate_forestpersons_ir_zero_shot import THRESHOLDS, pose_metrics


METHODS = (
    "baseline_historical",
    "baseline_recalibrated",
    "monotonic_platt",
    "class_temperature",
    "factorized_platt",
)
FORBIDDEN_SEQUENCES = {"055", "076", "084"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sequence_name(file_name: str) -> str:
    return Path(file_name).parts[0].split("_", 1)[0]


def load_split(
    root: Path, split: str,
) -> tuple[list[dict[str, Any]], dict[int, list[EvaluationGroundTruth]], dict[int, list[list[float]]]]:
    data = json.loads((root / "annotations" / f"{split}.json").read_text(encoding="utf-8"))
    ground_truth: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    boxes: dict[int, list[list[float]]] = defaultdict(list)
    for row in data["annotations"]:
        x, y, width, height = map(float, row["bbox"])
        box = [x, y, x + width, y + height]
        image_id = int(row["image_id"])
        boxes[image_id].append(box)
        ground_truth[image_id].append(EvaluationGroundTruth(
            image_id=image_id,
            annotation_id=int(row["id"]),
            box=box,
            visibility_level=int(row["visibility_level"]),
            pose=str(row["pose"]),
        ))
    return data["images"], ground_truth, boxes


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_canonical_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
    output: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        x, y, width, height = map(float, row["bbox"])
        image_id = int(row["image_id"])
        output[image_id].append(EvaluationPrediction(
            image_id, [x, y, x + width, y + height], float(row["score"]),
        ))
    return dict(output)


def subset_predictions(
    predictions: dict[int, list[EvaluationPrediction]], image_ids: list[int],
) -> dict[int, list[EvaluationPrediction]]:
    return {image_id: list(predictions.get(image_id, [])) for image_id in image_ids}


def monotonic_predictions(
    predictions: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
    model: CalibrationModel,
) -> dict[int, list[EvaluationPrediction]]:
    output: dict[int, list[EvaluationPrediction]] = {}
    for image_id in image_ids:
        rows = predictions.get(image_id, [])
        mapped = apply_monotonic_mapping(
            np.asarray([row.confidence for row in rows], dtype=np.float64), model,
        )
        output[image_id] = [
            EvaluationPrediction(image_id, row.box, float(score))
            for row, score in zip(rows, mapped)
        ]
    return output


def build_predictions(
    store: RawCandidateStore,
    image_ids: list[int],
    method: str,
    calibrator: CalibrationModel | None,
) -> tuple[dict[int, list[EvaluationPrediction]], dict[int, dict[str, np.ndarray]], float]:
    predictions: dict[int, list[EvaluationPrediction]] = {}
    stages: dict[int, dict[str, np.ndarray]] = {}
    elapsed = 0.0
    config = PostprocessConfig(name=method)
    for image_id in image_ids:
        candidate = store.image(image_id)
        started = time.perf_counter()
        scores = apply_calibration(
            method, candidate["class_scores"], candidate["centerness_scores"], calibrator
        )
        output = postprocess_candidate_scores(candidate["boxes"], scores, config)
        elapsed += time.perf_counter() - started
        predictions[image_id] = [
            EvaluationPrediction(image_id, box.tolist(), float(score))
            for box, score in zip(output["boxes"], output["scores"])
        ]
        stages[image_id] = {
            "scores": scores,
            "topk_indices": np.asarray(output["topk_indices"], dtype=np.int64),
            "retained_indices": np.asarray(output["indices"], dtype=np.int64),
        }
    return predictions, stages, elapsed / max(len(image_ids), 1)


def select_threshold(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
) -> tuple[float, dict[str, Any]]:
    sweep = evaluate_confidence_sweep(
        ground_truth, predictions, image_ids, THRESHOLDS, 0.50, (0.425,),
    )
    selected = sweep["matched_false_positive_budgets"]["0.425"]
    if selected is None:
        raise RuntimeError("No threshold satisfies FP/image <=0.425")
    return float(selected["confidence_threshold"]), selected


def localization_diagnostics(
    store: RawCandidateStore,
    image_ids: list[int],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    stages: dict[int, dict[str, np.ndarray]],
) -> dict[str, Any]:
    raw_050 = raw_075 = top_050 = top_075 = post_050 = post_075 = 0
    lost_nms_050 = lost_nms_075 = 0
    ranking_scores: list[float] = []
    ranking_ious: list[float] = []
    center_errors: list[float] = []
    width_log_errors: list[float] = []
    height_log_errors: list[float] = []
    by_visibility: dict[str, dict[str, int]] = defaultdict(
        lambda: {"ground_truth": 0, "post_iou50": 0, "post_iou75": 0}
    )
    for image_id in image_ids:
        candidates = store.image(image_id)
        gt_rows = ground_truth[image_id]
        gt_boxes = np.asarray([row.box for row in gt_rows], dtype=np.float64).reshape(-1, 4)
        overlap = pairwise_iou_numpy(candidates["boxes"], gt_boxes)
        top = stages[image_id]["topk_indices"]
        retained = stages[image_id]["retained_indices"]
        if len(top):
            best_top_per_candidate = overlap[top].max(axis=1) if overlap.shape[1] else np.zeros(len(top))
            ranking_scores.extend(stages[image_id]["scores"][top].tolist())
            ranking_ious.extend(best_top_per_candidate.tolist())
        for gt_index, gt in enumerate(gt_rows):
            raw_best = float(overlap[:, gt_index].max()) if len(overlap) else 0.0
            top_best = float(overlap[top, gt_index].max()) if len(top) else 0.0
            post_best = float(overlap[retained, gt_index].max()) if len(retained) else 0.0
            raw_050 += raw_best >= 0.50; raw_075 += raw_best >= 0.75
            top_050 += top_best >= 0.50; top_075 += top_best >= 0.75
            post_050 += post_best >= 0.50; post_075 += post_best >= 0.75
            lost_nms_050 += top_best >= 0.50 and post_best < 0.50
            lost_nms_075 += top_best >= 0.75 and post_best < 0.75
            visibility = str(gt.visibility_level)
            by_visibility[visibility]["ground_truth"] += 1
            by_visibility[visibility]["post_iou50"] += post_best >= 0.50
            by_visibility[visibility]["post_iou75"] += post_best >= 0.75
            if len(retained) and post_best >= 0.50:
                local = int(np.argmax(overlap[retained, gt_index]))
                box = candidates["boxes"][retained[local]].astype(np.float64)
                target = gt_boxes[gt_index]
                box_center = (box[:2] + box[2:]) / 2.0
                target_center = (target[:2] + target[2:]) / 2.0
                center_errors.append(float(np.linalg.norm(box_center - target_center)))
                box_size = np.maximum(box[2:] - box[:2], 1e-6)
                target_size = np.maximum(target[2:] - target[:2], 1e-6)
                width_log_errors.append(float(abs(np.log(box_size[0] / target_size[0]))))
                height_log_errors.append(float(abs(np.log(box_size[1] / target_size[1]))))
    gt_count = sum(len(ground_truth[image_id]) for image_id in image_ids)
    return {
        "ground_truth": gt_count,
        "raw_iou50": int(raw_050), "raw_iou75": int(raw_075),
        "top300_iou50": int(top_050), "top300_iou75": int(top_075),
        "post_nms_iou50": int(post_050), "post_nms_iou75": int(post_075),
        "nms_lost_iou50": int(lost_nms_050), "nms_lost_iou75": int(lost_nms_075),
        "top300_score_iou_spearman": spearman_correlation(
            np.asarray(ranking_scores), np.asarray(ranking_ious)
        ),
        "median_center_error_px": float(np.median(center_errors)) if center_errors else None,
        "median_abs_log_width_error": float(np.median(width_log_errors)) if width_log_errors else None,
        "median_abs_log_height_error": float(np.median(height_log_errors)) if height_log_errors else None,
        "by_visibility": dict(sorted(by_visibility.items())),
    }


def operating_diagnostics(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
    threshold: float,
) -> dict[str, Any]:
    tp_scores: list[float] = []
    fp_scores: list[float] = []
    fp_areas: list[float] = []
    duplicate_like = 0
    below_threshold_recoverable = 0
    for image_id in image_ids:
        gts = [{"box": row.box} for row in ground_truth[image_id]]
        kept = sorted(
            [row for row in predictions[image_id] if row.confidence >= threshold],
            key=lambda row: row.confidence, reverse=True,
        )
        pred_rows = [{"box": row.box, "confidence": row.confidence} for row in kept]
        matches, matched_gt, matched_pred = greedy_match(gts, pred_rows, 0.50)
        del matched_gt
        for match in matches:
            tp_scores.append(float(kept[match["prediction_index"]].confidence))
        for index, row in enumerate(kept):
            if index in matched_pred:
                continue
            fp_scores.append(float(row.confidence))
            width = max(0.0, row.box[2] - row.box[0]); height = max(0.0, row.box[3] - row.box[1])
            fp_areas.append(width * height)
            if gts:
                overlap = pairwise_iou_numpy(
                    np.asarray([row.box], dtype=np.float64),
                    np.asarray([gt["box"] for gt in gts], dtype=np.float64),
                )
                duplicate_like += float(overlap.max()) >= 0.50
        unmatched_gt = set(range(len(gts))) - {int(item["gt_index"]) for item in matches}
        all_boxes = np.asarray([row.box for row in predictions[image_id]], dtype=np.float64).reshape(-1, 4)
        for gt_index in unmatched_gt:
            if len(all_boxes):
                overlap = pairwise_iou_numpy(all_boxes, np.asarray([gts[gt_index]["box"]]))[:, 0]
                valid = np.flatnonzero(overlap >= 0.50)
                if len(valid) and max(predictions[image_id][int(i)].confidence for i in valid) < threshold:
                    below_threshold_recoverable += 1
    describe = lambda values: {
        "count": len(values),
        "median": float(np.median(values)) if values else None,
        "q25": float(np.quantile(values, 0.25)) if values else None,
        "q75": float(np.quantile(values, 0.75)) if values else None,
    }
    return {
        "true_positive_scores": describe(tp_scores),
        "false_positive_scores": describe(fp_scores),
        "false_positive_areas": describe(fp_areas),
        "duplicate_like_false_positives": int(duplicate_like),
        "missed_with_iou_valid_candidate_below_threshold": int(below_threshold_recoverable),
    }


def image_statistics(root: Path, images: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for row in images:
        with Image.open(root / "images" / row["file_name"]) as opened:
            array = np.asarray(opened.convert("L"), dtype=np.float32)
        grouped[sequence_name(str(row["file_name"]))].append((
            float(array.mean()), float(array.std()),
            float(np.quantile(array, 0.95) - np.quantile(array, 0.05)),
        ))
    return {
        sequence: {
            "images": len(values),
            "mean_intensity": float(np.mean([row[0] for row in values])),
            "mean_std": float(np.mean([row[1] for row in values])),
            "mean_p95_minus_p05": float(np.mean([row[2] for row in values])),
        }
        for sequence, values in sorted(grouped.items())
    }


def plot_reliability(path: Path, rows: dict[str, dict[str, Any]]) -> None:
    figure, axis = plt.subplots(figsize=(6.4, 5.0))
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="ideal")
    for method, metrics in rows.items():
        bins = [row for row in metrics["bins"] if row["count"]]
        axis.plot(
            [row["mean_confidence"] for row in bins],
            [row["positive_fraction"] for row in bins], marker="o", label=method,
        )
    axis.set(xlabel="Mean candidate confidence", ylabel="IoU>=0.50 candidate fraction",
             xlim=(0, 1), ylim=(0, 1), title="Thermal candidate reliability on val600")
    axis.legend(fontsize=7)
    figure.tight_layout(); figure.savefig(path, dpi=160); plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--historical-threshold", type=float, required=True)
    parser.add_argument("--protocol-id", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--seed", type=int, default=20261117)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    calibration_images, calibration_gt, calibration_boxes = load_split(args.dataset_root, "calibration")
    val_images, val_gt, val_boxes = load_split(args.dataset_root, "val")
    sequences = {sequence_name(str(row["file_name"])) for row in calibration_images + val_images}
    if sequences & FORBIDDEN_SEQUENCES:
        raise ValueError(f"Forbidden locked-test sequence requested: {sorted(sequences & FORBIDDEN_SEQUENCES)}")
    fit_ids, tune_ids = split_calibration_images(calibration_images)
    val_ids = [int(row["id"]) for row in val_images]
    assert_split_isolation(fit_ids, tune_ids, val_ids)
    calibration_store = RawCandidateStore(args.raw_dir / "calibration_raw_candidates.npz")
    val_store = RawCandidateStore(args.raw_dir / "val_raw_candidates.npz")
    calibration_canonical = load_canonical_predictions(
        args.raw_dir / "calibration_predictions_coco.json"
    )
    val_canonical = load_canonical_predictions(args.raw_dir / "val_predictions_coco.json")
    if set(calibration_store.lookup) != set(fit_ids) | set(tune_ids):
        raise ValueError("Calibration raw-candidate image IDs do not match calibration100")
    if set(val_store.lookup) != set(val_ids):
        raise ValueError("Validation raw-candidate image IDs do not match val600")
    args.output_dir.mkdir(parents=True)
    tracker = ExperimentTracker.start(wandb_config_from_args(args), config={
        "experiment": "phase7_thermal_confidence_localization",
        "model_label": args.model_label,
        "checkpoint_sha256": digest(args.checkpoint),
        "raw_calibration_sha256": digest(args.raw_dir / "calibration_raw_candidates.npz"),
        "raw_validation_sha256": digest(args.raw_dir / "val_raw_candidates.npz"),
        "canonical_calibration_sha256": digest(args.raw_dir / "calibration_predictions_coco.json"),
        "canonical_validation_sha256": digest(args.raw_dir / "val_predictions_coco.json"),
        "protocol_id": args.protocol_id,
        "protocol_sha256": args.protocol_sha256,
        "fit_split": "sequence056 chronological first50",
        "threshold_split": "sequence056 chronological last50",
        "evaluation_split": "sequences052/073/077 val600; exploratory development only",
        "methods": list(METHODS),
        "candidate_labels": "baseline pre-NMS top300 candidate max IoU>=0.50",
        "seed": args.seed,
        "nms_iou": 0.50,
        "candidate_floor": 0.001,
        "topk": 300,
        "fp_per_image_budget": 0.425,
    }, job_type="evaluation")
    fit_started = time.perf_counter()
    fit_examples = candidate_examples(calibration_store, fit_ids, calibration_boxes)
    calibrators = fit_calibrators(fit_examples)
    fit_seconds = time.perf_counter() - fit_started
    thresholds: dict[str, float] = {"baseline_historical": args.historical_threshold}
    tune_selection: dict[str, Any] = {}
    results: dict[str, Any] = {}
    reliability: dict[str, Any] = {}
    val_examples = candidate_examples(val_store, val_ids, val_boxes)
    for method in METHODS:
        calibrator = calibrators.get(method)
        if method != "baseline_historical":
            if method == "baseline_recalibrated":
                tune_predictions = subset_predictions(calibration_canonical, tune_ids)
            elif method == "monotonic_platt":
                assert calibrator is not None
                tune_predictions = monotonic_predictions(
                    calibration_canonical, tune_ids, calibrator
                )
            else:
                tune_predictions, _, _ = build_predictions(
                    calibration_store, tune_ids, method, calibrator
                )
            threshold, selected = select_threshold(calibration_gt, tune_predictions, tune_ids)
            thresholds[method] = threshold; tune_selection[method] = selected
        raw_val_predictions, stages, post_seconds = build_predictions(
            val_store, val_ids, method, calibrator
        )
        if method in {"baseline_historical", "baseline_recalibrated"}:
            val_predictions = subset_predictions(val_canonical, val_ids)
        elif method == "monotonic_platt":
            assert calibrator is not None
            val_predictions = monotonic_predictions(val_canonical, val_ids, calibrator)
        else:
            val_predictions = raw_val_predictions
        flat_gt = [row for image_id in val_ids for row in val_gt[image_id]]
        flat_predictions = [row for image_id in val_ids for row in val_predictions[image_id]]
        coco = evaluate_coco_style(flat_gt, flat_predictions, val_ids)
        operating = evaluate_custom_metrics(
            val_gt, val_predictions, val_ids, thresholds[method], 0.50,
        )
        diagnostic_sweep = evaluate_confidence_sweep(
            val_gt, val_predictions, val_ids, THRESHOLDS, 0.50, (0.425,),
        )
        per_sequence = evaluate_per_sequence(
            val_images, val_gt, val_predictions, thresholds[method], 0.50,
        )
        score_values = apply_calibration(
            method, val_examples["class_scores"], val_examples["centerness_scores"], calibrator
        )
        reliability[method] = reliability_metrics(score_values, val_examples["labels"])
        results[method] = {
            "calibrator": calibrator.parameters if calibrator else None,
            "threshold": thresholds[method],
            "threshold_source": (
                "historical calibration100 threshold"
                if method == "baseline_historical" else "sequence056 chronological tune50"
            ),
            "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"],
            "operating": operating,
            "development_only_matched_fp_diagnostic": diagnostic_sweep[
                "matched_false_positive_budgets"
            ]["0.425"],
            "development_only_confidence_curve": diagnostic_sweep["rows"],
            "pose": pose_metrics(val_gt, val_predictions, thresholds[method]),
            "per_sequence": per_sequence,
            "macro_sequence_operating": macro_operating_summary(per_sequence),
            "reliability": reliability[method],
            "localization": localization_diagnostics(val_store, val_ids, val_gt, stages),
            "confidence_audit": operating_diagnostics(
                val_gt, val_predictions, val_ids, thresholds[method]
            ),
            "postprocessing_seconds_per_image": post_seconds,
        }
    acquisition = image_statistics(args.dataset_root, calibration_images + val_images)
    plot_reliability(args.output_dir / "reliability_val600.png", reliability)
    summary = {
        "status": "completed_exploratory_development",
        "model_label": args.model_label,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest(args.checkpoint),
        "protocol_id": args.protocol_id,
        "protocol_sha256": args.protocol_sha256,
        "split_protocol": {
            "fit": {"sequence": "056", "images": len(fit_ids), "image_ids": fit_ids},
            "threshold": {"sequence": "056", "images": len(tune_ids), "image_ids": tune_ids},
            "evaluation": {"sequences": ["052", "073", "077"], "images": len(val_ids)},
            "locked_test_accessed": False,
            "claim": "exploratory development analysis; not independent generalization",
        },
        "fit_candidates": len(fit_examples["labels"]),
        "fit_positive_candidates": int(fit_examples["labels"].sum()),
        "fit_seconds": fit_seconds,
        "calibrators": {name: model.parameters for name, model in calibrators.items()},
        "tune_selection": tune_selection,
        "acquisition_statistics": acquisition,
        "results": results,
        "wandb_url": getattr(tracker._run, "url", None),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    rows = []
    for method, result in results.items():
        operating = result["operating"]; overall = operating["overall"]
        rows.append({
            "model": args.model_label, "method": method, "threshold": result["threshold"],
            "AP": result["AP"], "AP50": result["AP50"], "AP75": result["AP75"],
            "AR100": result["AR100"], "precision": overall["precision"],
            "recall": overall["recall"], "false_positives": overall["false_positives"],
            "false_negatives": overall["false_negatives"],
            "R20": operating["by_visibility"]["20"]["recall"],
            "R40": operating["by_visibility"]["40"]["recall"],
            "fp_per_image": operating["false_positives_per_image"],
            "matched_fp_recall": result["development_only_matched_fp_diagnostic"]["overall"]["recall"],
            "matched_fp_actual": result["development_only_matched_fp_diagnostic"]["false_positives_per_image"],
            "post_iou50": result["localization"]["post_nms_iou50"],
            "post_iou75": result["localization"]["post_nms_iou75"],
            "score_iou_spearman": result["localization"]["top300_score_iou_spearman"],
            "ece": result["reliability"]["ece"], "brier": result["reliability"]["brier"],
            "postprocess_ms_per_image": result["postprocessing_seconds_per_image"] * 1000.0,
        })
    write_csv(args.output_dir / "method_summary.csv", rows)
    tracker.log({"fit": {"seconds": fit_seconds, "candidates": len(fit_examples["labels"]),
                         "positive_candidates": int(fit_examples["labels"].sum())}}, step=0)
    tracker.update_summary({"calibration_parameters": summary["calibrators"], "results": results})
    print(json.dumps({"model": args.model_label, "rows": rows, "wandb_url": summary["wandb_url"]}, indent=2))
    tracker.finish()


if __name__ == "__main__":
    main()
