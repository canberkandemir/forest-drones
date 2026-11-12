#!/usr/bin/env python3
"""Offline localization comparison for the matched MVR FCOS loss pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_confidence_sweep,
)
from scripts.analyze_dinov3_mvr_frozen_vs_lora import load_ground_truth, load_predictions
from scripts.evaluate_mvr_sampling_experiment import FP_BUDGETS, THRESHOLDS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--giou-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def geometry(gt_box: list[float], pred_box: list[float]) -> dict[str, float]:
    gx1, gy1, gx2, gy2 = gt_box
    px1, py1, px2, py2 = pred_box
    gw, gh = max(gx2 - gx1, 1e-9), max(gy2 - gy1, 1e-9)
    pw, ph = max(px2 - px1, 1e-9), max(py2 - py1, 1e-9)
    center_error = math.hypot((px1 + px2 - gx1 - gx2) / 2, (py1 + py2 - gy1 - gy2) / 2)
    return {
        "center_error_gt_diagonal": center_error / max(math.hypot(gw, gh), 1e-9),
        "width_ratio": pw / gw,
        "height_ratio": ph / gh,
        "area_ratio": pw * ph / (gw * gh),
        "abs_log_width_error": abs(math.log(pw / gw)),
        "abs_log_height_error": abs(math.log(ph / gh)),
    }


def error_type(iou: float, values: dict[str, float]) -> str:
    if iou >= 0.50:
        return "iou_ge_050"
    if iou < 0.10:
        return "no_meaningful_overlap"
    center_bad = values["center_error_gt_diagonal"] > 0.15
    scale_bad = not (
        0.75 <= values["width_ratio"] <= 1.33
        and 0.75 <= values["height_ratio"] <= 1.33
    )
    if center_bad and scale_bad:
        return "mixed_center_scale"
    if center_bad:
        return "center_dominant"
    if scale_bad:
        return "scale_dominant"
    return "uncertain"


def evaluation_inputs(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    image_ids: list[int],
) -> tuple[dict[int, list[EvaluationGroundTruth]], dict[int, list[EvaluationPrediction]]]:
    gt = defaultdict(list)
    pred = defaultdict(list)
    for image_id in image_ids:
        gt[image_id] = [
            EvaluationGroundTruth(
                image_id=image_id,
                annotation_id=int(row["annotation_id"]),
                box=row["box"],
                visibility_level=int(row["visibility_level"]),
            )
            for row in ground_truth.get(image_id, [])
        ]
        pred[image_id] = [
            EvaluationPrediction(image_id=image_id, box=row["box"], confidence=row["score"])
            for row in predictions.get(image_id, [])
        ]
    return gt, pred


def summarize(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    relevant = [row for row in rows if row[f"{prefix}_has_candidate"]]
    failures = [row for row in relevant if row[f"{prefix}_best_iou"] < 0.50]
    counts: dict[str, int] = defaultdict(int)
    for row in failures:
        counts[row[f"{prefix}_error_type"]] += 1
    return {
        "ground_truth": len(rows),
        "candidates": len(relevant),
        "iou_ge_050": sum(row[f"{prefix}_best_iou"] >= 0.50 for row in relevant),
        "iou_ge_075": sum(row[f"{prefix}_best_iou"] >= 0.75 for row in relevant),
        "median_center_error_gt_diagonal": float(
            np.median([row[f"{prefix}_center_error_gt_diagonal"] for row in relevant])
        ),
        "median_abs_log_width_error": float(
            np.median([row[f"{prefix}_abs_log_width_error"] for row in relevant])
        ),
        "median_abs_log_height_error": float(
            np.median([row[f"{prefix}_abs_log_height_error"] for row in relevant])
        ),
        "scale_outside_075_133": sum(
            not (
                0.75 <= row[f"{prefix}_width_ratio"] <= 1.33
                and 0.75 <= row[f"{prefix}_height_ratio"] <= 1.33
            )
            for row in relevant
        ),
        "localization_error_types": dict(sorted(counts.items())),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    ground_truth, manifest = load_ground_truth(args.annotations, args.manifest)
    image_ids = sorted(manifest)
    models = {}
    artifacts = {}
    for name, path in (
        ("baseline", args.baseline_predictions),
        ("giou", args.giou_predictions),
    ):
        models[name], artifacts[name] = load_predictions(path, set(image_ids))

    rows = []
    for image_id in image_ids:
        for gt in ground_truth.get(image_id, []):
            row: dict[str, Any] = {
                "image_id": image_id,
                "annotation_id": gt["annotation_id"],
                "visibility": gt["visibility_level"],
                "gt_width": gt["width"],
                "gt_height": gt["height"],
                "gt_area": gt["area"],
            }
            for name, predictions in models.items():
                candidate = max(
                    predictions.get(image_id, []),
                    key=lambda item: box_iou(gt["box"], item["box"]),
                    default=None,
                )
                row[f"{name}_has_candidate"] = candidate is not None
                if candidate is None:
                    row[f"{name}_best_iou"] = 0.0
                    for key in (
                        "score", "center_error_gt_diagonal", "width_ratio", "height_ratio",
                        "area_ratio", "abs_log_width_error", "abs_log_height_error",
                    ):
                        row[f"{name}_{key}"] = ""
                    row[f"{name}_error_type"] = "no_saved_candidate"
                else:
                    iou = float(box_iou(gt["box"], candidate["box"]))
                    values = geometry(gt["box"], candidate["box"])
                    row[f"{name}_best_iou"] = iou
                    row[f"{name}_score"] = candidate["score"]
                    for key, value in values.items():
                        row[f"{name}_{key}"] = value
                    row[f"{name}_error_type"] = error_type(iou, values)
            rows.append(row)

    with (args.output_dir / "per_gt_box_diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    output: dict[str, Any] = {
        "scope": {
            "images": len(image_ids),
            "ground_truth": len(rows),
            "candidate_scope": "saved post-threshold, post-top-300, post-NMS predictions",
            "error_rules": {
                "center_bad": "center error > 0.15 GT diagonal",
                "scale_bad": "width or height ratio outside [0.75, 1.33]",
            },
        },
        "models": {},
    }
    diagnostic_rows = []
    for name, predictions in models.items():
        gt_eval, pred_eval = evaluation_inputs(ground_truth, predictions, image_ids)
        sweep = evaluate_confidence_sweep(
            gt_eval, pred_eval, image_ids, THRESHOLDS, 0.50, FP_BUDGETS
        )
        model_summary = summarize(rows, name)
        model_summary["artifact"] = artifacts[name]
        model_summary["exploratory_val600_matched_budgets"] = sweep[
            "matched_false_positive_budgets"
        ]
        output["models"][name] = model_summary
        for budget in FP_BUDGETS:
            metric = sweep["matched_false_positive_budgets"][str(budget)]
            diagnostic_rows.append(
                {
                    "model": name,
                    "budget": budget,
                    "threshold": metric["confidence_threshold"],
                    "recall": metric["overall"]["recall"],
                    "precision": metric["overall"]["precision"],
                    "R20": metric["by_visibility"].get("20", {}).get("recall", 0.0),
                    "R40": metric["by_visibility"].get("40", {}).get("recall", 0.0),
                    "FP_per_image": metric["false_positives_per_image"],
                }
            )
    (args.output_dir / "localization_summary.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "exploratory_val600_matched_budgets.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostic_rows[0]))
        writer.writeheader()
        writer.writerows(diagnostic_rows)


if __name__ == "__main__":
    main()
