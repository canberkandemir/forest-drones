#!/usr/bin/env python3
"""Fit and evaluate one train-derived global thermal box geometry correction."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import nms
from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.dinov3_detector import MODEL_ID  # noqa: E402
from forestpersons.evaluation import EvaluationPrediction, evaluate_confidence_sweep  # noqa: E402
from forestpersons.mvr_postprocessing import candidate_scores  # noqa: E402
from forestpersons.thermal_box_correction import (  # noqa: E402
    bootstrap_scale_intervals,
    correct_boxes_centered,
    fit_robust_scale_factors,
)
from forestpersons.thermal_quality import (  # noqa: E402
    ThermalProposalQualityPredictor,
    combine_quality_score,
    quality_features,
)
from scripts.run_rgbtdroneperson_fusion_pilot import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    _filter_ignore,
    _ground_truth,
    _group,
    _records_for_role,
)
from scripts.run_rgbtdroneperson_thermal_quality_pilot import (  # noqa: E402
    BASE,
    POSTPROCESS,
    _iou_matrix,
    _load_detector,
    _numeric_group,
    _proposal_features,
    _sha256,
)
from scripts.run_rgbtdroneperson_thermal_tiling_pilot import _metrics  # noqa: E402


QUALITY_OUTPUT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "thermal_quality_ranking_pilot_20261105"
)
DEFAULT_OUTPUT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "thermal_geometry_correction_pilot_20261105"
)
ARMS = ("original", "quality_nms", "geometry_original", "geometry_quality_nms")


def _geometry_fit_records(
    train: list[dict[str, Any]], calibration: list[dict[str, Any]],
    quality_checkpoint: dict[str, Any], *, seed: int, count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    excluded_uids = set(quality_checkpoint["fit_uids"]) | set(quality_checkpoint["monitor_uids"])
    excluded_groups = {_numeric_group(row) for row in calibration}
    excluded_groups |= {
        _numeric_group(row) for row in train if row["uid"] in excluded_uids
    }
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in train:
        group = _numeric_group(record)
        if group not in excluded_groups:
            grouped[group].append(record)
    keys = sorted(grouped); random.Random(seed).shuffle(keys)
    selected: list[dict[str, Any]] = []; selected_groups = []
    for key in keys:
        selected.extend(grouped[key]); selected_groups.append(key)
        if len(selected) >= count:
            break
    selected = selected[:count]
    if len(selected) != count:
        raise RuntimeError(f"Only {len(selected)} independent geometry-fit images available")
    return selected, {
        "group_definition": "integer filename stem // 10",
        "excluded_quality_and_calibration_groups": len(excluded_groups),
        "selected_groups": selected_groups,
        "selected_count": len(selected),
        "excluded_uid_overlap": len({row["uid"] for row in selected} & excluded_uids),
        "excluded_group_overlap": len({_numeric_group(row) for row in selected} & excluded_groups),
    }


def _one_to_one_pairs(matrix_gt_pred: np.ndarray, minimum_iou: float) -> list[tuple[int, int, float]]:
    if matrix_gt_pred.size == 0:
        return []
    cost = np.where(matrix_gt_pred >= minimum_iou, -1000.0 - matrix_gt_pred, 1.0)
    rows, columns = linear_sum_assignment(cost)
    return [
        (int(row), int(column), float(matrix_gt_pred[row, column]))
        for row, column in zip(rows, columns)
        if matrix_gt_pred[row, column] >= minimum_iou
    ]


def _fit_factors(
    records: list[dict[str, Any]], detector: torch.nn.Module, processor: Any,
    device: torch.device, *, seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    predicted: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for position, record in enumerate(records, start=1):
        _, _, raw, top, _ = _proposal_features(record, detector, processor, device)
        gt = [item["box"] for item in record["human_boxes"]]
        matrix = _iou_matrix(raw["boxes"][top], gt).T
        for gt_index, pred_index, overlap in _one_to_one_pairs(matrix, 0.5):
            pred = raw["boxes"][top[pred_index]]
            target = np.asarray(gt[gt_index], dtype=np.float32)
            predicted.append(pred); targets.append(target)
            rows.append({
                "uid": record["uid"], "image_id": record["image_id"],
                "annotation_id": record["human_boxes"][gt_index]["annotation_id"],
                "match_iou": overlap,
                "pred_width": float(pred[2] - pred[0]), "pred_height": float(pred[3] - pred[1]),
                "gt_width": float(target[2] - target[0]), "gt_height": float(target[3] - target[1]),
            })
        if position % 100 == 0:
            print(f"geometry fit {position}/{len(records)}", flush=True)
    pred_array = np.asarray(predicted, dtype=np.float32)
    target_array = np.asarray(targets, dtype=np.float32)
    fit = fit_robust_scale_factors(pred_array, target_array)
    fit.update(bootstrap_scale_intervals(pred_array, target_array, seed=seed))
    fit.update({
        "images": len(records), "minimum_match_iou": 0.5,
        "matching": "maximum-cardinality then maximum-IoU Hungarian",
        "estimator": "median log(GT_dimension / predicted_dimension)",
        "fit_seconds": time.perf_counter() - started,
    })
    return fit, rows


def _load_quality_predictor(
    quality_dir: Path, device: torch.device,
) -> tuple[ThermalProposalQualityPredictor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    payload = torch.load(quality_dir / "quality_predictor.pt", map_location="cpu", weights_only=False)
    model = ThermalProposalQualityPredictor(input_dim=len(payload["mean"])).to(device).eval()
    model.load_state_dict(payload["model_state"], strict=True)
    for parameter in model.parameters(): parameter.requires_grad_(False)
    return model, payload["mean"], payload["std"], payload


def _coverage(boxes: np.ndarray, gt_boxes: list[list[float]], threshold: float) -> int:
    matrix = _iou_matrix(boxes, gt_boxes)
    if not gt_boxes or matrix.shape[0] == 0:
        return 0
    return int((matrix.max(axis=0) >= threshold).sum())


def _localization_row(gt: list[float], pred: np.ndarray) -> dict[str, float]:
    gx1, gy1, gx2, gy2 = map(float, gt); px1, py1, px2, py2 = map(float, pred)
    gw, gh = gx2 - gx1, gy2 - gy1; pw, ph = px2 - px1, py2 - py1
    return {
        "center_error_px": float(np.hypot((px1 + px2 - gx1 - gx2) / 2, (py1 + py2 - gy1 - gy2) / 2)),
        "width_ratio": pw / max(gw, 1e-9),
        "height_ratio": ph / max(gh, 1e-9),
        "area_ratio": pw * ph / max(gw * gh, 1e-9),
    }


def _predict_four_arms(
    records: list[dict[str, Any]], detector: torch.nn.Module,
    quality: ThermalProposalQualityPredictor, mean: torch.Tensor, std: torch.Tensor,
    processor: Any, device: torch.device, width_scale: float, height_scale: float,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    predictions = {arm: [] for arm in ARMS}
    coverage = {
        arm: {"raw_iou50": 0, "raw_iou75": 0, "top300_iou50": 0,
              "top300_iou75": 0, "post_iou50": 0, "post_iou75": 0}
        for arm in ARMS
    }
    localization: dict[str, list[dict[str, float]]] = {arm: [] for arm in ARMS}
    detector_seconds = 0.0; experiment_seconds = 0.0; gt_total = 0
    quality.eval()
    for position, record in enumerate(records, start=1):
        started = time.perf_counter()
        features, _, raw, top, _ = _proposal_features(record, detector, processor, device)
        if device.type == "mps": torch.mps.synchronize()
        detector_seconds += time.perf_counter() - started
        started = time.perf_counter()
        corrected_all = correct_boxes_centered(
            raw["boxes"], width_scale, height_scale, record["width"], record["height"],
        )
        base_all = candidate_scores(
            torch.from_numpy(raw["boxes"]), torch.from_numpy(raw["class_scores"]),
            torch.from_numpy(raw["centerness_scores"]), "sqrt_cls_center",
        ).numpy()
        with torch.inference_mode():
            predicted_quality = torch.sigmoid(quality(((features - mean) / std).to(device)))
            quality_scores = combine_quality_score(features[:, -5].to(device), predicted_quality).cpu().numpy()
        arm_data = {
            "original": (raw["boxes"], base_all[top]),
            "quality_nms": (raw["boxes"], quality_scores),
            "geometry_original": (corrected_all, base_all[top]),
            "geometry_quality_nms": (corrected_all, quality_scores),
        }
        gt_boxes = [item["box"] for item in record["human_boxes"]]
        gt_total += len(gt_boxes)
        for arm, (all_boxes, top_scores) in arm_data.items():
            top_boxes = all_boxes[top]
            keep = nms(torch.from_numpy(top_boxes), torch.from_numpy(top_scores), 0.5)[:100].numpy()
            final_indices = top[keep]; final_scores = top_scores[keep]
            final_boxes = all_boxes[final_indices]
            coverage[arm]["raw_iou50"] += _coverage(all_boxes, gt_boxes, 0.5)
            coverage[arm]["raw_iou75"] += _coverage(all_boxes, gt_boxes, 0.75)
            coverage[arm]["top300_iou50"] += _coverage(top_boxes, gt_boxes, 0.5)
            coverage[arm]["top300_iou75"] += _coverage(top_boxes, gt_boxes, 0.75)
            coverage[arm]["post_iou50"] += _coverage(final_boxes, gt_boxes, 0.5)
            coverage[arm]["post_iou75"] += _coverage(final_boxes, gt_boxes, 0.75)
            matrix = _iou_matrix(top_boxes, gt_boxes)
            if matrix.shape[0]:
                for gt_index, gt in enumerate(gt_boxes):
                    candidate_index = int(np.argmax(matrix[:, gt_index]))
                    if matrix[candidate_index, gt_index] >= 0.10:
                        localization[arm].append(_localization_row(gt, top_boxes[candidate_index]))
            predictions[arm].extend(
                EvaluationPrediction(
                    image_id=record["image_id"],
                    box=[float(value) for value in box], confidence=float(score),
                )
                for box, score in zip(final_boxes, final_scores)
            )
        if device.type == "mps": torch.mps.synchronize()
        experiment_seconds += time.perf_counter() - started
        if position % 100 == 0:
            print(f"geometry predict {position}/{len(records)}", flush=True)
    filtered = {arm: _filter_ignore(rows, records) for arm, rows in predictions.items()}
    summaries = {}
    for arm, rows in localization.items():
        summaries[arm] = {
            key: float(np.median([row[key] for row in rows])) if rows else None
            for key in ("center_error_px", "width_ratio", "height_ratio", "area_ratio")
        }
        summaries[arm]["matched_top300_iou10"] = len(rows)
    return filtered, {
        "gt": gt_total,
        "coverage": {
            arm: {key: value / gt_total for key, value in values.items()}
            for arm, values in coverage.items()
        },
        "localization": summaries,
        "detector_seconds": detector_seconds,
        "four_arm_geometry_quality_seconds": experiment_seconds,
        "detector_seconds_per_image": detector_seconds / len(records),
        "four_arm_geometry_quality_seconds_per_image": experiment_seconds / len(records),
    }


def _calibrate(
    records: list[dict[str, Any]], predictions: dict[str, list[EvaluationPrediction]], budget: float,
) -> tuple[dict[str, float], dict[str, Any]]:
    gt = _group(_ground_truth(records)); ids = [row["image_id"] for row in records]
    thresholds = {}; sweeps = {}
    for arm in ARMS:
        sweep = evaluate_confidence_sweep(
            gt, _group(predictions[arm]), ids, DEFAULT_THRESHOLDS,
            iou_threshold=0.5, fp_budgets=(budget,),
        )
        chosen = sweep["matched_false_positive_budgets"][str(budget)]
        if chosen is None: raise RuntimeError(f"No valid calibration threshold for {arm}")
        thresholds[arm] = float(chosen["confidence_threshold"]); sweeps[arm] = sweep
    return thresholds, sweeps


def _evaluate(
    records: list[dict[str, Any]], predictions: dict[str, list[EvaluationPrediction]],
    thresholds: dict[str, float], diagnostics: dict[str, Any], budget: float,
) -> dict[str, Any]:
    results = {}; matches = {}
    for arm in ARMS:
        metric = _metrics(records, predictions[arm], thresholds[arm])
        matches[arm] = set(metric.pop("matched_annotation_ids"))
        metric["coverage"] = diagnostics["coverage"][arm]
        metric["localization"] = diagnostics["localization"][arm]
        metric["fp_budget_satisfied"] = metric["fp_per_image"] <= budget
        results[arm] = metric
    control = matches["original"]
    for arm in ARMS[1:]:
        results[arm].update({
            "recovered_vs_original": len(matches[arm] - control),
            "lost_vs_original": len(control - matches[arm]),
            "net_tp_vs_original": len(matches[arm]) - len(control),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--quality-dir", type=Path, default=QUALITY_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--fit-images", type=int, default=400)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    args = parser.parse_args()
    if args.output_dir.exists(): raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    manifest_path = args.base / "prepared" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    train = _records_for_role(manifest, "full_train")
    calibration = _records_for_role(manifest, "calibration")
    evaluation = _records_for_role(manifest, "evaluation_filtered")
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    detector = _load_detector(args.base, device)
    quality, mean, std, quality_payload = _load_quality_predictor(args.quality_dir, device)
    fit_records, separation = _geometry_fit_records(
        train, calibration, quality_payload, seed=args.seed, count=args.fit_images,
    )
    if separation["excluded_uid_overlap"] or separation["excluded_group_overlap"]:
        raise RuntimeError("Geometry fit split overlaps excluded development groups")
    factors, fit_rows = _fit_factors(fit_records, detector, processor, device, seed=args.seed)
    (args.output_dir / "fit_manifest.json").write_text(json.dumps({
        "records": [row["uid"] for row in fit_records], "separation": separation,
    }, indent=2) + "\n")
    with (args.output_dir / "fit_matches.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fit_rows[0])); writer.writeheader(); writer.writerows(fit_rows)
    (args.output_dir / "factors.json").write_text(json.dumps(factors, indent=2) + "\n")
    calibration_predictions, calibration_diagnostics = _predict_four_arms(
        calibration, detector, quality, mean, std, processor, device,
        float(factors["width_scale"]), float(factors["height_scale"]),
    )
    thresholds, sweeps = _calibrate(calibration, calibration_predictions, args.fp_budget)
    evaluation_predictions, evaluation_diagnostics = _predict_four_arms(
        evaluation, detector, quality, mean, std, processor, device,
        float(factors["width_scale"]), float(factors["height_scale"]),
    )
    results = _evaluate(evaluation, evaluation_predictions, thresholds, evaluation_diagnostics, args.fp_budget)
    prior = json.loads((args.quality_dir / "results.json").read_text())["results"]
    for arm, prior_arm in (("original", "original"), ("quality_nms", "quality_nms")):
        if abs(results[arm]["ap"] - prior[prior_arm]["ap"]) > 1e-6:
            raise RuntimeError(f"Matched {arm} replay failed")
    for arm, rows in evaluation_predictions.items():
        (args.output_dir / f"{arm}_predictions.json").write_text(json.dumps([
            {"image_id": row.image_id, "bbox_xyxy": row.box, "score": row.confidence}
            for row in rows
        ]) + "\n")
    for arm, sweep in sweeps.items():
        (args.output_dir / f"calibration_{arm}_sweep.json").write_text(json.dumps(sweep, indent=2) + "\n")
    payload = {
        "status": "COMPLETED", "factors": factors, "separation": separation,
        "protocol": {
            "detector_checkpoint": str((args.base / "training" / "head.pt").resolve()),
            "detector_sha256": _sha256(args.base / "training" / "head.pt"),
            "quality_checkpoint": str((args.quality_dir / "quality_predictor.pt").resolve()),
            "quality_sha256": _sha256(args.quality_dir / "quality_predictor.pt"),
            "manifest": str(manifest_path.resolve()), "fit_images": len(fit_records),
            "calibration_images": len(calibration), "evaluation_images": len(evaluation),
            "candidate_floor": POSTPROCESS.candidate_floor, "topk": 300,
            "nms_iou": 0.5, "max_detections": 100, "fp_budget": args.fp_budget,
            "quality_geometry_compatibility": (
                "The fixed quality score is predicted from original proposal geometry. "
                "Geometry+quality therefore preserves the calibrated predictor but its "
                "IoU estimate is stale after coordinate correction."
            ),
        },
        "thresholds": thresholds,
        "calibration_diagnostics": calibration_diagnostics,
        "evaluation_diagnostics": evaluation_diagnostics,
        "results": results,
        "peak_mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
    }
    (args.output_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    rows = []
    for arm, metric in results.items():
        rows.append({
            "arm": arm, "threshold": thresholds[arm], "ap": metric["ap"],
            "ap50": metric["ap50"], "ap75": metric["ap75"], "ar100": metric["ar100"],
            "recall": metric["recall"], "tiny_recall": metric["size_recall"]["tiny_lt16"]["recall"],
            "small_recall": metric["size_recall"]["small_16_32"]["recall"],
            "fp_per_image": metric["fp_per_image"],
            "raw_iou75": metric["coverage"]["raw_iou75"],
            "post_iou75": metric["coverage"]["post_iou75"],
            "center_error": metric["localization"]["center_error_px"],
            "width_ratio": metric["localization"]["width_ratio"],
            "height_ratio": metric["localization"]["height_ratio"],
            "area_ratio": metric["localization"]["area_ratio"],
            "recovered": metric.get("recovered_vs_original", 0),
            "lost": metric.get("lost_vs_original", 0),
        })
    with (args.output_dir / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"factors": factors, "thresholds": thresholds, "results": results}, indent=2))


if __name__ == "__main__":
    main()
