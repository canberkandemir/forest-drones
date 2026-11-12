#!/usr/bin/env python3
"""Error decomposition for the full-scale RGBTDronePerson thermal detector."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.detection import box_iou  # noqa: E402
from forestpersons.dinov3_detector import MODEL_ID  # noqa: E402
from forestpersons.evaluation import EvaluationPrediction  # noqa: E402
from forestpersons.mvr_postprocessing import (  # noqa: E402
    PostprocessConfig,
    candidate_scores,
    decode_raw_candidate_arrays,
    postprocess_candidates,
)
from forestpersons.thermal_highres import ThermalHighResolutionFCOS  # noqa: E402
from forestpersons.tiny_object_tiling import object_size_bin  # noqa: E402
from scripts.run_rgbtdroneperson_fusion_pilot import _records_for_role  # noqa: E402
from scripts.run_rgbtdroneperson_thermal_highres_pilot import _load_inputs  # noqa: E402

BASE = Path("/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/thermal_highres_stride8_full_train_20261105")
DEFAULT_OUTPUT = Path("/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/thermal_highres_stride8_full_error_analysis_20261105")


def iou_matrix(gt_boxes: list[list[float]], candidate_boxes: np.ndarray) -> np.ndarray:
    if not gt_boxes or len(candidate_boxes) == 0:
        return np.zeros((len(gt_boxes), len(candidate_boxes)), dtype=np.float32)
    gt = np.asarray(gt_boxes, dtype=np.float32)
    candidates = np.asarray(candidate_boxes, dtype=np.float32)
    left_top = np.maximum(gt[:, None, :2], candidates[None, :, :2])
    right_bottom = np.minimum(gt[:, None, 2:], candidates[None, :, 2:])
    intersection_wh = np.maximum(0.0, right_bottom - left_top)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    gt_area = np.maximum(0.0, gt[:, 2] - gt[:, 0]) * np.maximum(0.0, gt[:, 3] - gt[:, 1])
    candidate_area = np.maximum(0.0, candidates[:, 2] - candidates[:, 0]) * np.maximum(0.0, candidates[:, 3] - candidates[:, 1])
    return intersection / np.maximum(gt_area[:, None] + candidate_area[None, :] - intersection, 1e-12)


def oracle_pairs(matrix: np.ndarray, threshold: float) -> list[tuple[int, int, float]]:
    """Maximum-cardinality, then maximum-IoU, one-to-one diagnostic matching."""
    if matrix.size == 0:
        return []
    # Valid edges cost below zero; invalid edges cost above zero. This makes
    # cardinality dominate IoU while preserving deterministic optimal pairing.
    cost = np.where(matrix >= threshold, -1000.0 - matrix, 1.0)
    rows, columns = linear_sum_assignment(cost)
    return [(int(row), int(column), float(matrix[row, column])) for row, column in zip(rows, columns) if matrix[row, column] >= threshold]


def summarize(values: list[float]) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "mean": float(array.mean()) if len(array) else None,
        "median": float(np.median(array)) if len(array) else None,
        "p10": float(np.percentile(array, 10)) if len(array) else None,
        "p90": float(np.percentile(array, 90)) if len(array) else None,
    }


def greedy_prediction_labels(gt_boxes: list[list[float]], predictions: list[dict[str, Any]], threshold: float = 0.5) -> tuple[list[bool], int]:
    used: set[int] = set()
    labels: list[bool] = []
    duplicates = 0
    for prediction in sorted(predictions, key=lambda row: row["score"], reverse=True):
        overlaps = [box_iou(prediction["box"], box) for box in gt_boxes]
        available = [(overlap, index) for index, overlap in enumerate(overlaps) if index not in used]
        if available and max(available)[0] >= threshold:
            used.add(max(available)[1]); labels.append(True)
        else:
            labels.append(False)
            if overlaps and max(overlaps) >= threshold:
                duplicates += 1
    return labels, duplicates


def localization_metrics(gt_box: list[float], prediction: np.ndarray) -> dict[str, float]:
    gx1, gy1, gx2, gy2 = map(float, gt_box); px1, py1, px2, py2 = map(float, prediction)
    gw, gh = gx2 - gx1, gy2 - gy1; pw, ph = px2 - px1, py2 - py1
    diagonal = max(math.hypot(gw, gh), 1e-6)
    return {
        "center_error_px": math.hypot((px1 + px2 - gx1 - gx2) / 2, (py1 + py2 - gy1 - gy2) / 2),
        "center_error_gt_diagonal": math.hypot((px1 + px2 - gx1 - gx2) / 2, (py1 + py2 - gy1 - gy2) / 2) / diagonal,
        "width_ratio": pw / max(gw, 1e-6),
        "height_ratio": ph / max(gh, 1e-6),
        "area_ratio": (pw * ph) / max(gw * gh, 1e-6),
    }


def draw_example(image_path: str, title: str, gt_boxes: list[list[float]], predictions: list[tuple[list[float], str, str]]) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    full = image.copy(); draw = ImageDraw.Draw(full)
    for box in gt_boxes:
        draw.rectangle(box, outline=(0, 255, 0), width=2)
    focus_boxes = []
    for box, label, color_name in predictions:
        color = {"red": (255, 0, 0), "yellow": (255, 230, 0), "cyan": (0, 255, 255)}[color_name]
        draw.rectangle(box, outline=color, width=2); draw.text((box[0], max(0, box[1] - 12)), label, fill=color)
        focus_boxes.append(box)
    focus = focus_boxes[0] if focus_boxes else (gt_boxes[0] if gt_boxes else [0, 0, 128, 128])
    cx, cy = (focus[0] + focus[2]) / 2, (focus[1] + focus[3]) / 2
    radius = 64
    crop_box = (max(0, int(cx - radius)), max(0, int(cy - radius)), min(image.width, int(cx + radius)), min(image.height, int(cy + radius)))
    crop = full.crop(crop_box).resize((512, 512), Image.Resampling.NEAREST)
    panel = Image.new("RGB", (1280, 548), "black"); panel.paste(full, (0, 36)); panel.paste(crop, (672, 36))
    ImageDraw.Draw(panel).text((8, 8), title + " | green=GT red/yellow/cyan=prediction", fill="white")
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)

    manifest = json.loads((args.base / "prepared" / "manifest.json").read_text())
    training = json.loads((args.base / "training" / "training_summary.json").read_text())
    prior_metrics = json.loads((args.base / "evaluation_epoch2" / "metrics.json").read_text())
    threshold = float(training["calibration_threshold"])
    records = _records_for_role(manifest, "evaluation_filtered")
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    checkpoint = torch.load(args.base / "training" / "head.pt", map_location="cpu", weights_only=False)
    model = ThermalHighResolutionFCOS(use_mvr_context=True).to(device).eval(); model.load_state_dict(checkpoint["model_state"], strict=True)

    saved_rows = json.loads((args.base / "evaluation_epoch2" / "predictions.json").read_text())
    saved_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in saved_rows:
        saved_by_image[int(row["image_id"])].append({"box": [float(value) for value in row["bbox_xyxy"]], "score": float(row["score"])})

    gt_rows: list[dict[str, Any]] = []
    stage_totals = defaultdict(int)
    stage_by_size: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    matched_scores: list[float] = []
    unmatched_scores: list[float] = []
    candidate_scores_all: list[float] = []
    candidate_best_ious: list[float] = []
    duplicate_operating = 0
    operating_matched_scores: list[float] = []
    operating_unmatched_scores: list[float] = []
    operating_fp_ious: list[float] = []
    examples: dict[str, tuple[str, str, list[list[float]], list[tuple[list[float], str, str]]]] = {}
    started = time.perf_counter()

    with torch.inference_mode():
        for image_index, record in enumerate(records, start=1):
            image, context, info = _load_inputs(record, processor, device)
            outputs = model(image, context)
            raw = decode_raw_candidate_arrays(*outputs, info, stride=8)
            score_tensor = candidate_scores(torch.from_numpy(raw["boxes"]), torch.from_numpy(raw["class_scores"]), torch.from_numpy(raw["centerness_scores"]), "sqrt_cls_center")
            scores = score_tensor.numpy()
            config = PostprocessConfig("canonical", topk=300, nms_iou=0.5, max_detections=300, candidate_floor=0.001)
            post = postprocess_candidates(raw["boxes"], raw["class_scores"], raw["centerness_scores"], config)
            top_indices = np.asarray(post["topk_indices"], dtype=np.int64)
            nms_indices = np.asarray(post["indices"], dtype=np.int64)
            top_boxes, top_scores = raw["boxes"][top_indices], scores[top_indices]
            nms_boxes, nms_scores = raw["boxes"][nms_indices], np.asarray(post["scores"], dtype=np.float32)
            top100_boxes, top100_scores = nms_boxes[:100], nms_scores[:100]
            operating_keep = top100_scores >= threshold
            operating_boxes, operating_scores = top100_boxes[operating_keep], top100_scores[operating_keep]
            gt_items = record["human_boxes"]; gt_boxes = [item["box"] for item in gt_items]
            matrices = {
                "raw": iou_matrix(gt_boxes, raw["boxes"]),
                "top300": iou_matrix(gt_boxes, top_boxes),
                "post_nms": iou_matrix(gt_boxes, nms_boxes),
                "top100": iou_matrix(gt_boxes, top100_boxes),
                "operating": iou_matrix(gt_boxes, operating_boxes),
            }
            oracles = {name: oracle_pairs(matrix, 0.5) for name, matrix in matrices.items() if name != "raw"}
            for name, pairs in oracles.items(): stage_totals[f"oracle_{name}_iou50"] += len(pairs)
            for name, matrix in matrices.items():
                if name == "raw": continue
                stage_totals[f"oracle_{name}_iou75"] += len(oracle_pairs(matrix, 0.75))

            saved_predictions = saved_by_image.get(record["image_id"], [])
            labels, duplicates = greedy_prediction_labels(gt_boxes, saved_predictions)
            duplicate_operating += sum(1 for row, label in zip(sorted(saved_predictions, key=lambda item: item["score"], reverse=True), labels) if not label and row["score"] >= threshold and max((box_iou(row["box"], box) for box in gt_boxes), default=0.0) >= 0.5)
            for prediction, label in zip(sorted(saved_predictions, key=lambda item: item["score"], reverse=True), labels):
                (matched_scores if label else unmatched_scores).append(prediction["score"])
                candidate_scores_all.append(prediction["score"])
                best_prediction_iou = max((box_iou(prediction["box"], box) for box in gt_boxes), default=0.0)
                candidate_best_ious.append(best_prediction_iou)
                if prediction["score"] >= threshold:
                    (operating_matched_scores if label else operating_unmatched_scores).append(prediction["score"])
                    if not label:
                        operating_fp_ious.append(best_prediction_iou)

            for gt_index, item in enumerate(gt_items):
                best = {}
                best_indices = {}
                for name, matrix in matrices.items():
                    if matrix.shape[1]:
                        index = int(np.argmax(matrix[gt_index])); best[name] = float(matrix[gt_index, index]); best_indices[name] = index
                    else:
                        best[name] = 0.0; best_indices[name] = -1
                if best["raw"] < 0.5: stage = "raw_localization_or_missing_proposal"
                elif best["top300"] < 0.5: stage = "ranking_top300_loss"
                elif best["post_nms"] < 0.5: stage = "nms_suppression"
                elif best["top100"] < 0.5: stage = "max100_ranking_loss"
                elif best["operating"] < 0.5: stage = "confidence_threshold_loss"
                else: stage = "candidate_survives_operating_pipeline"
                size = object_size_bin(item["box"]); stage_by_size[size][stage] += 1
                row = {"image_id": record["image_id"], "filename": record["filename"], "annotation_id": item["annotation_id"], "source_category": item["source_category"], "size_bin": size, "gt_width": item["box"][2] - item["box"][0], "gt_height": item["box"][3] - item["box"][1], "stage": stage, **{f"best_iou_{name}": value for name, value in best.items()}}
                if best_indices["top300"] >= 0:
                    candidate = top_boxes[best_indices["top300"]]
                    row.update(localization_metrics(item["box"], candidate)); row["best_top300_score"] = float(top_scores[best_indices["top300"]])
                gt_rows.append(row)

                used_example_paths = {value[0] for value in examples.values()}
                if size == "tiny_lt16" and stage == "raw_localization_or_missing_proposal" and "missed_tiny" not in examples and record["thermal_path"] not in used_example_paths:
                    examples["missed_tiny"] = (record["thermal_path"], "Missed tiny: no raw IoU50 box", gt_boxes, [])
                if 0.20 <= best["top300"] < 0.50 and "poor_localization" not in examples and record["thermal_path"] not in used_example_paths:
                    index = best_indices["top300"]; examples["poor_localization"] = (record["thermal_path"], f"Poor localization IoU={best['top300']:.2f}", gt_boxes, [(top_boxes[index].tolist(), f"score {top_scores[index]:.2f}", "yellow")])
                if stage == "nms_suppression" and "nms_loss" not in examples and record["thermal_path"] not in used_example_paths:
                    index = best_indices["top300"]; examples["nms_loss"] = (record["thermal_path"], f"Valid top300 box suppressed; IoU={best['top300']:.2f}", gt_boxes, [(top_boxes[index].tolist(), f"pre-NMS {top_scores[index]:.2f}", "cyan")])

            used_example_paths = {value[0] for value in examples.values()}
            if "correct" not in examples and record["thermal_path"] not in used_example_paths:
                for prediction in saved_predictions:
                    overlap = max((box_iou(prediction["box"], box) for box in gt_boxes), default=0.0)
                    if prediction["score"] >= threshold and overlap >= 0.5:
                        examples["correct"] = (record["thermal_path"], f"Correct operating detection IoU={overlap:.2f}", gt_boxes, [(prediction["box"], f"score {prediction['score']:.2f}", "cyan")]); break
            used_example_paths = {value[0] for value in examples.values()}
            if "high_confidence_fp" not in examples and record["thermal_path"] not in used_example_paths:
                for prediction in sorted(saved_predictions, key=lambda row: row["score"], reverse=True):
                    overlap = max((box_iou(prediction["box"], box) for box in gt_boxes), default=0.0)
                    if prediction["score"] >= threshold and overlap < 0.1:
                        examples["high_confidence_fp"] = (record["thermal_path"], f"High-confidence FP; max IoU={overlap:.2f}", gt_boxes, [(prediction["box"], f"score {prediction['score']:.2f}", "red")]); break
            if image_index % 100 == 0:
                print(f"analyzed {image_index}/{len(records)}", flush=True)

    gt_total = len(gt_rows)
    for row in gt_rows: stage_totals[row["stage"]] += 1
    localization_by_size = {}
    for size in ("tiny_lt16", "small_16_32", "larger_gt32"):
        rows = [row for row in gt_rows if row["size_bin"] == size]
        localization_by_size[size] = {
            "gt": len(rows),
            "raw_iou50_coverage": sum(row["best_iou_raw"] >= 0.5 for row in rows) / len(rows),
            "raw_iou75_coverage": sum(row["best_iou_raw"] >= 0.75 for row in rows) / len(rows),
            "top300_iou50_coverage": sum(row["best_iou_top300"] >= 0.5 for row in rows) / len(rows),
            "top300_iou75_coverage": sum(row["best_iou_top300"] >= 0.75 for row in rows) / len(rows),
            "best_top300_iou": summarize([row["best_iou_top300"] for row in rows]),
            "center_error_px": summarize([row["center_error_px"] for row in rows]),
            "width_ratio": summarize([row["width_ratio"] for row in rows]),
            "height_ratio": summarize([row["height_ratio"] for row in rows]),
            "area_ratio": summarize([row["area_ratio"] for row in rows]),
            "stage_counts": dict(stage_by_size[size]),
        }

    correlation = spearmanr(candidate_scores_all, candidate_best_ious)
    metrics = prior_metrics["metrics"]["evaluation_filtered"]
    summary = {
        "protocol": {"images": len(records), "gt": gt_total, "operating_threshold": threshold, "threshold_source": "preserved calibration100; no val tuning", "candidate_floor": 0.001, "pre_nms_topk": 300, "nms_iou": 0.5, "post_nms_max_detections": 100, "oracle_warning": "GT-informed one-to-one diagnostic upper bounds; non-deployable"},
        "operating_metrics": {key: metrics[key] for key in ("ap", "ap50", "ap75", "ar100", "recall", "precision", "tp", "fp", "fn", "fp_per_image")},
        "stage_oracle_counts": dict(stage_totals),
        "oracle_recall": {name: stage_totals[f"oracle_{name}_iou50"] / gt_total for name in ("top300", "post_nms", "top100", "operating")},
        "oracle_iou75_coverage": {name: stage_totals[f"oracle_{name}_iou75"] / gt_total for name in ("top300", "post_nms", "top100", "operating")},
        "localization_by_size": localization_by_size,
        "score_diagnostics": {"matched_scores_all_top100": summarize(matched_scores), "unmatched_scores_all_top100": summarize(unmatched_scores), "matched_scores_at_operating_threshold": summarize(operating_matched_scores), "unmatched_scores_at_operating_threshold": summarize(operating_unmatched_scores), "operating_false_positive_best_iou": summarize(operating_fp_ious), "operating_false_positive_types": {"background_iou_lt_0.10": sum(value < 0.10 for value in operating_fp_ious), "localization_0.10_to_0.50": sum(0.10 <= value < 0.50 for value in operating_fp_ious), "duplicate_iou_ge_0.50": duplicate_operating}, "score_iou_spearman": float(correlation.statistic), "score_iou_pvalue": float(correlation.pvalue), "duplicate_predictions_above_operating_threshold": duplicate_operating},
        "elapsed_seconds": time.perf_counter() - started,
        "peak_mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
    }
    summary["ceilings"] = {
        "raw_independent_iou50_coverage": sum(row["best_iou_raw"] >= 0.5 for row in gt_rows) / gt_total,
        "raw_independent_iou75_coverage": sum(row["best_iou_raw"] >= 0.75 for row in gt_rows) / gt_total,
        "top300_one_to_one_recall": summary["oracle_recall"]["top300"],
        "loss_to_nms": (stage_totals["oracle_top300_iou50"] - stage_totals["oracle_post_nms_iou50"]) / gt_total,
        "loss_to_max100": (stage_totals["oracle_post_nms_iou50"] - stage_totals["oracle_top100_iou50"]) / gt_total,
        "loss_to_threshold": (stage_totals["oracle_top100_iou50"] - stage_totals["oracle_operating_iou50"]) / gt_total,
        "remaining_matching_ranking_gap": summary["oracle_recall"]["operating"] - metrics["recall"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output_dir / "gt_diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(gt_rows[0])); writer.writeheader(); writer.writerows(gt_rows)
    ordered = [name for name in ("correct", "missed_tiny", "high_confidence_fp", "poor_localization", "nms_loss") if name in examples]
    gallery = Image.new("RGB", (1280, 548 * len(ordered)), "black")
    for index, name in enumerate(ordered):
        gallery.paste(draw_example(*examples[name]), (0, 548 * index))
    gallery.save(args.output_dir / "error_gallery.jpg", quality=92)
    print(json.dumps({"output": str(args.output_dir), "operating": summary["operating_metrics"], "ceilings": summary["ceilings"], "stages": {key: value for key, value in stage_totals.items() if not key.startswith("oracle_")}, "score": summary["score_diagnostics"], "elapsed_seconds": summary["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
