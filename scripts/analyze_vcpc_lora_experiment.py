#!/usr/bin/env python3
"""Calibration-locked offline analysis of standard LoRA versus VCPC-LoRA."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forestpersons.evaluation import (
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from scripts.evaluate_dinov3_mvr_fcos import THRESHOLDS
from scripts.evaluate_mvr_sampling_experiment import (
    collect,
    detected_annotations,
    flattened,
    localization_diagnostics,
    raw_candidate_diagnostics,
    spearman,
)


FP_BUDGET = 0.425


def load_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
    grouped: dict[int, list[EvaluationPrediction]] = {}
    for row in json.loads(path.read_text()):
        x, y, width, height = [float(value) for value in row["bbox"]]
        image_id = int(row["image_id"])
        grouped.setdefault(image_id, []).append(
            EvaluationPrediction(image_id, [x, y, x + width, y + height], float(row["score"]))
        )
    return grouped


def load_raw_diagnostics(directory: Path, samples: list[Any]) -> dict[str, Any]:
    archive = np.load(directory / "raw_candidates.npz")
    ids = archive["image_ids"].astype(int).tolist()
    expected = [int(sample.image_id) for sample in samples]
    if ids != expected:
        raise ValueError(f"Raw-candidate image order differs in {directory}")
    offsets = archive["offsets"]
    best: list[float] = []
    scores: list[float] = []
    ious: list[float] = []
    for index, sample in enumerate(samples):
        start, end = int(offsets[index]), int(offsets[index + 1])
        raw = {
            "boxes": archive["boxes"][start:end],
            "class_scores": archive["class_scores"][start:end],
            "centerness_scores": archive["centerness_scores"][start:end],
        }
        gt = annotations_to_eval_ground_truth(int(sample.image_id), sample.annotations)
        diagnostic = raw_candidate_diagnostics(raw, gt, topk=300)
        best.extend(diagnostic["best_gt_ious"])
        scores.extend(diagnostic["topk_scores"])
        ious.extend(diagnostic["topk_ious"])
    return {
        "ground_truth": len(best),
        "best_raw_iou_mean": float(np.mean(best)),
        "best_raw_iou_ge_050": sum(value >= 0.50 for value in best),
        "best_raw_iou_ge_075": sum(value >= 0.75 for value in best),
        "pre_nms_top300_score_iou_spearman": spearman(scores, ious),
        "candidate_scope": "all decoded cells for coverage; score-ranked top-300 before NMS for correlation",
    }


def checkpoint_match(control_path: Path, candidate_path: Path) -> dict[str, Any]:
    control = torch.load(control_path, map_location="cpu", weights_only=False)
    candidate = torch.load(candidate_path, map_location="cpu", weights_only=False)
    for checkpoint in (control, candidate):
        if checkpoint.get("arm") != "lora" or checkpoint.get("head") != "mvr_fcos":
            raise ValueError("Both checkpoints must be LoRA Full-MVR FCOS")
    for key in ("manifest_sha256", "initial_head_sha256", "completed_epoch", "optimizer_steps", "training_config"):
        if control.get(key) != candidate.get(key):
            raise ValueError(f"Matched training differs for {key}")
    control_orders = [row["sample_order_sha256"] for row in control["history"]]
    candidate_orders = [row["sample_order_sha256"] for row in candidate["history"]]
    if control_orders != candidate_orders:
        raise ValueError("Matched training sample order differs")
    if float(control.get("vcpc_weight", 0.0)) != 0.0 or float(candidate.get("vcpc_weight", 0.0)) <= 0.0:
        raise ValueError("Expected standard LoRA control and positive-weight VCPC candidate")
    return {
        "matched": True,
        "manifest_sha256": control["manifest_sha256"],
        "initial_head_sha256": control["initial_head_sha256"],
        "sample_order_sha256": control_orders,
        "optimizer_steps": control["optimizer_steps"],
        "training_config": control["training_config"],
        "control_runtime_seconds": control.get("runtime_seconds"),
        "candidate_runtime_seconds": candidate.get("runtime_seconds"),
        "candidate_vcpc_weight": candidate["vcpc_weight"],
        "candidate_history": candidate["history"],
    }


def evaluate_split(samples: list[Any], directory: Path) -> tuple[dict[str, Any], dict[int, list[Any]], dict[int, list[EvaluationPrediction]]]:
    ids = [int(sample.image_id) for sample in samples]
    gt = {int(sample.image_id): annotations_to_eval_ground_truth(int(sample.image_id), sample.annotations) for sample in samples}
    predictions = load_predictions(directory / "canonical_predictions_coco.json")
    predictions = {image_id: predictions.get(image_id, []) for image_id in ids}
    coco = evaluate_coco_style(flattened(gt, ids), flattened(predictions, ids), ids)
    result = {
        "images": len(ids),
        "ground_truth": sum(len(gt[image_id]) for image_id in ids),
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"],
        "post_nms": localization_diagnostics(gt, predictions),
        "pre_nms": load_raw_diagnostics(directory, samples),
        "inference_metadata": json.loads((directory / "metadata.json").read_text()),
    }
    return result, gt, predictions


def metric_row(model: str, result: dict[str, Any], operating: dict[str, Any]) -> dict[str, Any]:
    visibility = operating["by_visibility"]
    return {
        "model": model,
        "AP": result["AP"], "AP50": result["AP50"], "AP75": result["AP75"],
        "AR100": result["AR100"],
        "threshold": operating["confidence_threshold"],
        "recall": operating["overall"]["recall"],
        "precision": operating["overall"]["precision"],
        "R20": visibility.get("20", {}).get("recall", 0.0),
        "R40": visibility.get("40", {}).get("recall", 0.0),
        "R70": visibility.get("70", {}).get("recall", 0.0),
        "R100": visibility.get("100", {}).get("recall", 0.0),
        "FP_per_image": operating["false_positives_per_image"],
        "post_nms_iou75_coverage": result["post_nms"]["best_candidate_iou_ge_075"],
        "pre_nms_iou75_coverage": result["pre_nms"]["best_raw_iou_ge_075"],
        "post_nms_score_iou_spearman": result["post_nms"]["score_best_gt_iou_spearman"],
        "pre_nms_score_iou_spearman": result["pre_nms"]["pre_nms_top300_score_iou_spearman"],
        "seconds_per_image": result["inference_metadata"]["seconds_per_image"],
        "peak_mps_driver_bytes": result["inference_metadata"]["peak_mps_driver_bytes"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--control-checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path, required=True)
    parser.add_argument("--control-calibration", type=Path, required=True)
    parser.add_argument("--control-val", type=Path, required=True)
    parser.add_argument("--candidate-calibration", type=Path, required=True)
    parser.add_argument("--candidate-val", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    training_match = checkpoint_match(args.control_checkpoint, args.candidate_checkpoint)
    calibration = collect(args.root, args.calibration_manifest)
    val = collect(args.root, args.val_manifest)
    if {int(item.image_id) for item in calibration} & {int(item.image_id) for item in val}:
        raise ValueError("Calibration200 overlaps val600")
    directories = {
        "control": (args.control_calibration, args.control_val),
        "vcpc": (args.candidate_calibration, args.candidate_val),
    }
    summary: dict[str, Any] = {"training_match": training_match, "models": {}, "paired": {}}
    rows = []
    detections = {}
    for name, (cal_dir, val_dir) in directories.items():
        cal_result, cal_gt, cal_predictions = evaluate_split(calibration, cal_dir)
        cal_ids = [int(sample.image_id) for sample in calibration]
        sweep = evaluate_confidence_sweep(cal_gt, cal_predictions, cal_ids, THRESHOLDS, 0.50, (FP_BUDGET,))
        chosen = sweep["matched_false_positive_budgets"][str(FP_BUDGET)]
        threshold = float(chosen["confidence_threshold"])
        val_result, val_gt, val_predictions = evaluate_split(val, val_dir)
        val_ids = [int(sample.image_id) for sample in val]
        operating = evaluate_custom_metrics(val_gt, val_predictions, val_ids, threshold, 0.50)
        summary["models"][name] = {
            "calibration200": {**cal_result, "selected_operating_point": chosen},
            "val600": {**val_result, "locked_operating_point": operating},
        }
        rows.append(metric_row(name, val_result, operating))
        detections[name] = detected_annotations(val_gt, val_predictions, threshold)
    summary["paired"] = {
        "both": len(detections["control"] & detections["vcpc"]),
        "control_only": len(detections["control"] - detections["vcpc"]),
        "vcpc_only": len(detections["vcpc"] - detections["control"]),
    }
    control, candidate = rows
    go = (
        candidate["FP_per_image"] <= FP_BUDGET
        and (candidate["AP"] > control["AP"] or candidate["AP75"] > control["AP75"])
        and candidate["recall"] >= control["recall"] - 0.005
        and candidate["R20"] >= control["R20"] - 0.01
        and candidate["R40"] >= control["R40"] - 0.01
    )
    summary["decision"] = "GO" if go else "NO-GO"
    summary["decision_rule"] = "AP or AP75 improves; recall preserved within 0.005; R20/R40 within 0.01; FP/image <=0.425"
    summary["protocol"] = {
        "threshold_selection": "calibration200 only, independently per model, highest recall at FP/image <=0.425",
        "evaluation": "locked val600, one-to-one IoU=0.50; COCO-style AP/AR independent of operating threshold",
        "candidate_floor": 0.001, "topk": 300, "nms_iou": 0.50,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output_dir / "val600_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = [
        "# VCPC-LoRA matched ForestPersons pilot", "",
        "Thresholds were selected on calibration200 only and applied unchanged to val600.", "",
        "| Model | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image | pre IoU75 | post IoU75 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['AP']:.4f} | {row['AP50']:.4f} | {row['AP75']:.4f} | "
            f"{row['AR100']:.4f} | {row['recall']:.4f} | {row['R20']:.4f} | {row['R40']:.4f} | "
            f"{row['FP_per_image']:.4f} | {row['pre_nms_iou75_coverage']} | {row['post_nms_iou75_coverage']} |"
        )
    lines += ["", f"Paired GT: {summary['paired']}.", "", f"Decision: **{summary['decision']}**."]
    (args.output_dir / "comparison_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"metrics": rows, "paired": summary["paired"], "decision": summary["decision"]}, indent=2))


if __name__ == "__main__":
    main()
