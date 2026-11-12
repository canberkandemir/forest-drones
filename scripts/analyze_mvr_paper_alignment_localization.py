#!/usr/bin/env python3
"""Offline localization audit for ForestPersons val600 saved predictions.

No model is loaded and no inference is performed. Inputs are saved post-NMS
COCO prediction files for YOLO11s, Frozen Full-MVR FCOS, and LoRA Full-MVR
FCOS. Consequently, NMS/top-k loss can be bounded only by the saved candidate
scope; it cannot be attributed from this analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from forestpersons.detection import box_iou, greedy_match
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_custom_metrics,
)
from scripts.analyze_dinov3_mvr_frozen_vs_lora import load_ground_truth, load_predictions


MODEL_ORDER = ("yolo11s", "frozen_mvr", "lora_mvr")
MODEL_LABELS = {
    "yolo11s": "YOLO11s",
    "frozen_mvr": "Frozen MVR-FCOS",
    "lora_mvr": "LoRA MVR-FCOS",
}
IOU_THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.50, 0.96, 0.05))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--yolo-predictions", type=Path, required=True)
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    parser.add_argument("--lora-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--yolo-threshold", type=float, default=0.05)
    parser.add_argument("--frozen-threshold", type=float, default=0.58)
    parser.add_argument("--lora-threshold", type=float, default=0.59)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def size_group(area: float) -> str:
    """Return standard COCO area group in original-image pixel coordinates."""

    if area < 32.0**2:
        return "small"
    if area < 96.0**2:
        return "medium"
    return "large"


def project_size_group(width: float, height: float) -> str:
    """Existing project bins based on the maximum original-image box side."""

    maximum_side = max(width, height)
    if maximum_side < 96.0:
        return "small_lt96"
    if maximum_side < 192.0:
        return "medium_96_192"
    return "large_ge192"


def box_geometry(gt_box: list[float], pred_box: list[float]) -> dict[str, float]:
    gx1, gy1, gx2, gy2 = gt_box
    px1, py1, px2, py2 = pred_box
    gw, gh = max(gx2 - gx1, 1e-9), max(gy2 - gy1, 1e-9)
    pw, ph = max(px2 - px1, 1e-9), max(py2 - py1, 1e-9)
    gcx, gcy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
    pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
    center_pixels = math.hypot(pcx - gcx, pcy - gcy)
    return {
        "center_error_pixels": center_pixels,
        "center_error_gt_diagonal": center_pixels / max(math.hypot(gw, gh), 1e-9),
        "width_ratio": pw / gw,
        "height_ratio": ph / gh,
        "area_ratio": (pw * ph) / (gw * gh),
        "abs_log_width_error": abs(math.log(pw / gw)),
        "abs_log_height_error": abs(math.log(ph / gh)),
    }


def best_candidate(gt: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    candidate = max(candidates, key=lambda row: box_iou(gt["box"], row["box"]))
    return {**candidate, "iou": float(box_iou(gt["box"], candidate["box"]))}


def rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks without a SciPy dependency."""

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


def spearman(values_a: list[float], values_b: list[float]) -> float:
    if len(values_a) < 2:
        return 0.0
    a, b = rankdata(np.asarray(values_a)), rankdata(np.asarray(values_b))
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def to_eval_inputs(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
) -> tuple[list[EvaluationGroundTruth], list[EvaluationPrediction]]:
    gt_rows = [
        EvaluationGroundTruth(
            image_id=image_id,
            annotation_id=gt["annotation_id"],
            box=gt["box"],
            visibility_level=gt["visibility_level"],
            pose=gt["pose"],
        )
        for image_id, rows in ground_truth.items()
        for gt in rows
    ]
    pred_rows = [
        EvaluationPrediction(image_id=image_id, box=pred["box"], confidence=pred["score"])
        for image_id, rows in predictions.items()
        for pred in rows
    ]
    return gt_rows, pred_rows


def localization_oracle(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    minimum_overlap: float = 0.10,
) -> dict[int, list[dict[str, Any]]]:
    """GT-assisted box-only oracle preserving every score and duplicate.

    Each saved prediction with at least ``minimum_overlap`` is snapped to its
    highest-IoU GT box. Scores, candidate count, ranking, and background boxes
    are unchanged. Duplicate predictions remain duplicates, so this is not a
    perfect ranking oracle. It is a non-deployable localization upper bound.
    """

    output: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for image_id, rows in predictions.items():
        gts = ground_truth.get(image_id, [])
        for prediction in rows:
            converted = dict(prediction)
            if gts:
                target = max(gts, key=lambda gt: box_iou(gt["box"], prediction["box"]))
                overlap = box_iou(target["box"], prediction["box"])
                if overlap >= minimum_overlap:
                    converted["box"] = list(target["box"])
            output[image_id].append(converted)
    return output


def per_gt_rows(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[str, dict[int, list[dict[str, Any]]]],
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    detected: dict[str, set[int]] = {}
    for model in MODEL_ORDER:
        found: set[int] = set()
        for image_id, gts in ground_truth.items():
            selected = [
                {"box": row["box"], "confidence": row["score"]}
                for row in predictions[model].get(image_id, [])
                if row["score"] >= thresholds[model]
            ]
            matches, _, _ = greedy_match(gts, selected, 0.50)
            found.update(int(gts[m["gt_index"]]["annotation_id"]) for m in matches)
        detected[model] = found

    rows: list[dict[str, Any]] = []
    for image_id, gts in ground_truth.items():
        for gt in gts:
            row: dict[str, Any] = {
                "image_id": image_id,
                "annotation_id": gt["annotation_id"],
                "visibility": gt["visibility_level"],
                "pose": gt["pose"],
                "gt_width": gt["width"],
                "gt_height": gt["height"],
                "gt_area": gt["area"],
                "coco_size": size_group(gt["area"]),
                "project_size": project_size_group(gt["width"], gt["height"]),
            }
            for model in MODEL_ORDER:
                candidate = best_candidate(gt, predictions[model].get(image_id, []))
                row[f"{model}_detected"] = int(gt["annotation_id"] in detected[model])
                if candidate is None:
                    for key in (
                        "best_iou", "best_score", "center_error_gt_diagonal", "width_ratio",
                        "height_ratio", "area_ratio", "abs_log_width_error", "abs_log_height_error",
                    ):
                        row[f"{model}_{key}"] = ""
                    continue
                row[f"{model}_best_iou"] = candidate["iou"]
                row[f"{model}_best_score"] = candidate["score"]
                for key, value in box_geometry(gt["box"], candidate["box"]).items():
                    row[f"{model}_{key}"] = value
            rows.append(row)
    return rows


def summarize_gt_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    groups: list[tuple[str, str, list[dict[str, Any]]]] = [("all", "all", rows)]
    for visibility in (20, 40, 70, 100):
        groups.append(("visibility", str(visibility), [r for r in rows if r["visibility"] == visibility]))
    for group in ("small", "medium", "large"):
        groups.append(("coco_size", group, [r for r in rows if r["coco_size"] == group]))
    for group in ("small_lt96", "medium_96_192", "large_ge192"):
        groups.append(("project_size", group, [r for r in rows if r["project_size"] == group]))
    for group_type, group_value, subset in groups:
        for model in MODEL_ORDER:
            ious = np.asarray([float(r[f"{model}_best_iou"]) for r in subset if r[f"{model}_best_iou"] != ""])
            centers = np.asarray([
                float(r[f"{model}_center_error_gt_diagonal"])
                for r in subset if r[f"{model}_center_error_gt_diagonal"] != ""
            ])
            width_errors = np.asarray([
                float(r[f"{model}_abs_log_width_error"])
                for r in subset if r[f"{model}_abs_log_width_error"] != ""
            ])
            height_errors = np.asarray([
                float(r[f"{model}_abs_log_height_error"])
                for r in subset if r[f"{model}_abs_log_height_error"] != ""
            ])
            output.append({
                "group_type": group_type,
                "group": group_value,
                "model": model,
                "ground_truth": len(subset),
                "detected_at_operating_point": sum(int(r[f"{model}_detected"]) for r in subset),
                "best_iou_mean": float(ious.mean()) if len(ious) else 0.0,
                "best_iou_median": float(np.median(ious)) if len(ious) else 0.0,
                "best_iou_ge_050": int((ious >= 0.50).sum()),
                "best_iou_ge_075": int((ious >= 0.75).sum()),
                "median_center_error_gt_diagonal": float(np.median(centers)) if len(centers) else 0.0,
                "median_abs_log_width_error": float(np.median(width_errors)) if len(width_errors) else 0.0,
                "median_abs_log_height_error": float(np.median(height_errors)) if len(height_errors) else 0.0,
            })
    return output


def failure_breakdown(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    threshold: float,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for image_id, gts in ground_truth.items():
        selected = [
            {"box": row["box"], "confidence": row["score"]}
            for row in predictions.get(image_id, []) if row["score"] >= threshold
        ]
        matches, matched_gt, _ = greedy_match(gts, selected, 0.50)
        counts["detected"] += len(matches)
        for index, gt in enumerate(gts):
            if index in matched_gt:
                continue
            candidate = best_candidate(gt, predictions.get(image_id, []))
            if candidate is None or candidate["iou"] < 0.10:
                counts["no_meaningful_saved_candidate"] += 1
            elif candidate["iou"] < 0.50:
                counts["localization_below_iou50"] += 1
            elif candidate["score"] < threshold:
                counts["confidence_below_threshold"] += 1
            else:
                counts["one_to_one_competition"] += 1
    return dict(counts)


def prediction_diagnostics(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    threshold: float,
) -> dict[str, Any]:
    score_values: list[float] = []
    iou_values: list[float] = []
    duplicate_pairs = 0
    unmatched = Counter()
    for image_id, rows in predictions.items():
        gts = ground_truth.get(image_id, [])
        for prediction in rows:
            score_values.append(prediction["score"])
            iou_values.append(max((box_iou(gt["box"], prediction["box"]) for gt in gts), default=0.0))
        selected = [row for row in rows if row["score"] >= threshold]
        matches, _, matched_pred = greedy_match(
            gts,
            [{"box": row["box"], "confidence": row["score"]} for row in selected],
            0.50,
        )
        del matches
        for index, prediction in enumerate(selected):
            if index in matched_pred:
                continue
            overlap = max((box_iou(gt["box"], prediction["box"]) for gt in gts), default=0.0)
            if overlap >= 0.50:
                unmatched["duplicate_or_competition_iou_ge_050"] += 1
            elif overlap >= 0.10:
                unmatched["localization_iou_010_050"] += 1
            else:
                unmatched["weak_or_no_gt_overlap"] += 1
        for first in range(len(selected)):
            for second in range(first + 1, len(selected)):
                if box_iou(selected[first]["box"], selected[second]["box"]) > 0.50:
                    duplicate_pairs += 1
    return {
        "saved_predictions": len(score_values),
        "score_min": min(score_values) if score_values else None,
        "score_iou_spearman_post_nms": spearman(score_values, iou_values),
        "overlapping_prediction_pairs_above_nms_iou": duplicate_pairs,
        "unmatched_at_operating_point": dict(unmatched),
        "scope": "saved post-NMS/top-k candidates only; pre-NMS losses are not attributable",
    }


def make_plots(output_dir: Path, summaries: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    colors = {"yolo11s": "#d95f02", "frozen_mvr": "#1b9e77", "lora_mvr": "#7570b3"}
    plt.figure(figsize=(7, 4.5))
    for model in MODEL_ORDER:
        per_iou = summaries[model]["coco"]["per_max_det"]["100"]["per_iou"]
        plt.plot(IOU_THRESHOLDS, [per_iou[f"{x:.2f}"]["ar"] for x in IOU_THRESHOLDS], marker="o", label=MODEL_LABELS[model], color=colors[model])
    plt.xlabel("IoU threshold"); plt.ylabel("Recall at maxDets=100")
    plt.ylim(0, 1); plt.grid(alpha=0.25); plt.legend(); plt.tight_layout()
    plt.savefig(output_dir / "recall_vs_iou.png", dpi=180); plt.close()

    plt.figure(figsize=(7, 4.5))
    bins = np.linspace(0, 1, 101)
    for model in MODEL_ORDER:
        values = np.asarray([float(row[f"{model}_best_iou"]) for row in rows])
        plt.hist(values, bins=bins, density=True, histtype="step", cumulative=True, linewidth=2, label=MODEL_LABELS[model], color=colors[model])
    plt.xlabel("Best saved post-NMS candidate IoU"); plt.ylabel("Cumulative GT fraction")
    plt.xlim(0, 1); plt.ylim(0, 1); plt.grid(alpha=0.25); plt.legend(); plt.tight_layout()
    plt.savefig(output_dir / "best_candidate_iou_cdf.png", dpi=180); plt.close()

    visibility = (20, 40, 70, 100)
    x = np.arange(len(visibility)); width = 0.25
    plt.figure(figsize=(8, 4.5))
    for index, model in enumerate(MODEL_ORDER):
        values = []
        for level in visibility:
            subset = [row for row in rows if row["visibility"] == level]
            values.append(sum(float(row[f"{model}_best_iou"]) >= 0.75 for row in subset) / len(subset))
        plt.bar(x + (index - 1) * width, values, width=width, label=MODEL_LABELS[model], color=colors[model])
    plt.xticks(x, [str(value) for value in visibility]); plt.xlabel("Visibility (%)")
    plt.ylabel("GT fraction with best candidate IoU >= 0.75"); plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.25); plt.legend(); plt.tight_layout()
    plt.savefig(output_dir / "high_iou_coverage_by_visibility.png", dpi=180); plt.close()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    ground_truth, manifest = load_ground_truth(args.annotations, args.manifest)
    image_ids = sorted(manifest)
    image_id_set = set(image_ids)
    paths = {
        "yolo11s": args.yolo_predictions,
        "frozen_mvr": args.frozen_predictions,
        "lora_mvr": args.lora_predictions,
    }
    thresholds = {
        "yolo11s": args.yolo_threshold,
        "frozen_mvr": args.frozen_threshold,
        "lora_mvr": args.lora_threshold,
    }
    predictions: dict[str, dict[int, list[dict[str, Any]]]] = {}
    artifacts = {}
    for model, path in paths.items():
        predictions[model], artifacts[model] = load_predictions(path, image_id_set)

    all_gt, _ = to_eval_inputs(ground_truth, defaultdict(list))
    gt_by_image = defaultdict(list)
    for gt in all_gt:
        gt_by_image[gt.image_id].append(gt)
    summaries: dict[str, Any] = {}
    for model in MODEL_ORDER:
        _, all_predictions = to_eval_inputs(ground_truth, predictions[model])
        pred_by_image = defaultdict(list)
        for prediction in all_predictions:
            pred_by_image[prediction.image_id].append(prediction)
        coco = evaluate_coco_style(all_gt, all_predictions, image_ids)
        fixed = evaluate_custom_metrics(gt_by_image, pred_by_image, image_ids, thresholds[model], 0.50)
        oracle_predictions = localization_oracle(ground_truth, predictions[model])
        _, oracle_eval_predictions = to_eval_inputs(ground_truth, oracle_predictions)
        oracle_coco = evaluate_coco_style(all_gt, oracle_eval_predictions, image_ids)
        summaries[model] = {
            "artifact": artifacts[model],
            "operating_threshold": thresholds[model],
            "coco": coco,
            "fixed_threshold": fixed,
            "failure_breakdown": failure_breakdown(ground_truth, predictions[model], thresholds[model]),
            "prediction_diagnostics": prediction_diagnostics(ground_truth, predictions[model], thresholds[model]),
            "localization_oracle": {
                "definition": "GT-assisted non-deployable box-only oracle; snap candidates with IoU>=0.10 to best GT while preserving scores, ranking, backgrounds, and duplicates",
                "AP": oracle_coco["AP"], "AP50": oracle_coco["AP50"],
                "AP75": oracle_coco["AP75"], "AR100": oracle_coco["AR_by_max_dets"]["100"],
            },
        }

    rows = per_gt_rows(ground_truth, predictions, thresholds)
    groups = summarize_gt_groups(rows)
    make_plots(args.output_dir, summaries, rows)
    write_csv(args.output_dir / "per_gt_localization.csv", rows)
    write_csv(args.output_dir / "localization_by_group.csv", groups)
    comparison_rows = []
    for model in MODEL_ORDER:
        fixed = summaries[model]["fixed_threshold"]
        coco = summaries[model]["coco"]
        comparison_rows.append({
            "model": model,
            "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"],
            "threshold": thresholds[model], "recall": fixed["overall"]["recall"],
            "precision": fixed["overall"]["precision"],
            "FP_per_image": fixed["false_positives_per_image"],
            "R20": fixed["by_visibility"]["20"]["recall"],
            "R40": fixed["by_visibility"]["40"]["recall"],
            "R70": fixed["by_visibility"]["70"]["recall"],
            "R100": fixed["by_visibility"]["100"]["recall"],
            **{f"oracle_{key}": value for key, value in summaries[model]["localization_oracle"].items() if key != "definition"},
        })
    write_csv(args.output_dir / "model_comparison.csv", comparison_rows)
    output = {
        "scope": {
            "images": len(image_ids), "ground_truth": len(all_gt),
            "manifest": str(args.manifest.resolve()),
            "candidate_limitation": "all inputs are saved post-NMS/top-k predictions",
        },
        "models": summaries,
        "paired_best_iou": {
            "yolo_minus_frozen_mean": float(np.mean([float(r["yolo11s_best_iou"]) - float(r["frozen_mvr_best_iou"]) for r in rows])),
            "yolo_minus_lora_mean": float(np.mean([float(r["yolo11s_best_iou"]) - float(r["lora_mvr_best_iou"]) for r in rows])),
            "lora_minus_frozen_mean": float(np.mean([float(r["lora_mvr_best_iou"]) - float(r["frozen_mvr_best_iou"]) for r in rows])),
        },
        "comparison": comparison_rows,
    }
    (args.output_dir / "analysis_summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "comparison": comparison_rows}, indent=2))


if __name__ == "__main__":
    main()
