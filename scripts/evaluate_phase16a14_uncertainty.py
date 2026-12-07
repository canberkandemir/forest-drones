#!/usr/bin/env python3
"""Evaluate post-hoc detector uncertainty from preserved Phase 16A.1/16A.2 predictions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

from forestpersons import ForestPersonsDataset
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_custom_metrics,
)
from forestpersons.detection import evaluate_image_matches
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.uncertainty import (
    binary_ranking_metrics,
    choose_uncertainty_cutoff,
    disagreement_features,
    label_candidates,
    model_disagreement,
    risk_coverage,
)


FP_BUDGET = 0.425
METHODS = ("confidence", "tta_score", "tta_box", "model", "combined")


def load_samples(root: Path, manifest: Path) -> list[Any]:
    payload = json.loads(manifest.read_text())
    split = str(payload.get("split", "val"))
    dataset = ForestPersonsDataset(root, split=split)
    by_file = {sample.file_name: sample for sample in dataset.samples}
    samples = [by_file[str(row["file_name"])] for row in payload["images"]]
    if len(samples) != len({int(sample.image_id) for sample in samples}):
        raise ValueError(f"Duplicate image IDs in {manifest}")
    return samples


def load_cache(path: Path) -> dict[str, dict[int, list[dict[str, Any]]]]:
    payload = json.loads(path.read_text())
    return {
        view: {
            int(image_id): [
                {"box": [float(v) for v in row["box"]], "score": float(row["score"])}
                for row in rows
            ]
            for image_id, rows in images.items()
        }
        for view, images in payload.items()
    }


def gt_maps(samples: list[Any]) -> tuple[dict[int, list[dict[str, Any]]], list[int]]:
    result: dict[int, list[dict[str, Any]]] = {}
    ids = []
    for sample in samples:
        image_id = int(sample.image_id)
        ids.append(image_id)
        result[image_id] = [
            {
                "box": item.box,
                "visibility_level": item.visibility_level,
                "annotation_id": item.annotation_id,
            }
            for item in annotations_to_eval_ground_truth(image_id, sample.annotations)
        ]
    return result, ids


def candidate_rows(
    cache: dict[str, dict[int, list[dict[str, Any]]]],
    gt: dict[int, list[dict[str, Any]]],
    image_ids: list[int],
    confidence_threshold: float,
    peer: dict[str, dict[int, list[dict[str, Any]]]] | None,
) -> list[dict[str, Any]]:
    output = []
    alternative_views = ("scale075_original", "scale125_original", "scale100_flip")
    for image_id in image_ids:
        canonical = cache["scale100_original"][image_id]
        labels = label_candidates(gt[image_id], canonical)
        for index, (candidate, label) in enumerate(zip(canonical, labels, strict=True)):
            features = disagreement_features(
                candidate, [cache[name][image_id] for name in alternative_views]
            )
            peer_uncertainty = None
            if peer is not None:
                peer_uncertainty = model_disagreement(candidate, peer["scale100_original"][image_id])
            values = [
                features["confidence_uncertainty"],
                min(1.0, 2.0 * features["score_disagreement"]),
                features["box_disagreement"],
            ]
            if peer_uncertainty is not None:
                values.append(peer_uncertainty)
            output.append({
                "image_id": image_id,
                "candidate_index": index,
                "box": candidate["box"],
                "score": candidate["score"],
                "above_operating_threshold": candidate["score"] >= confidence_threshold,
                "true_positive": label.true_positive,
                "duplicate": label.duplicate,
                "best_iou": label.best_iou,
                "localization_error": label.localization_error,
                **features,
                "model_disagreement": peer_uncertainty,
                "combined": sum(values) / len(values),
            })
    return output


def method_key(method: str) -> str:
    return {
        "confidence": "confidence_uncertainty",
        "tta_score": "score_disagreement",
        "tta_box": "box_disagreement",
        "model": "model_disagreement",
        "combined": "combined",
    }[method]


def diagnostics(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    key = method_key(method)
    eligible = [row for row in rows if row[key] is not None]
    fp_labels = [not row["true_positive"] for row in eligible]
    uncertainty = [float(row[key]) for row in eligible]
    localized = [row for row in eligible if row["localization_error"] is not None]
    return {
        "candidate_count": len(eligible),
        "duplicates": sum(bool(row["duplicate"]) for row in eligible),
        "false_positive_error": binary_ranking_metrics(fp_labels, uncertainty),
        "localization_error": binary_ranking_metrics(
            [bool(row["localization_error"]) for row in localized],
            [float(row[key]) for row in localized],
        ),
        "risk_coverage": risk_coverage(fp_labels, uncertainty),
    }


def evaluate_filtered(
    rows: list[dict[str, Any]], gt: dict[int, list[dict[str, Any]]], image_ids: list[int],
    method: str, cutoff: float,
) -> dict[str, Any]:
    key = method_key(method)
    predictions: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in rows:
        if row[key] is None or not row["above_operating_threshold"] or float(row[key]) > cutoff:
            continue
        predictions[int(row["image_id"])].append(
            EvaluationPrediction(int(row["image_id"]), row["box"], float(row["score"]))
        )
    by_image = {image_id: predictions.get(image_id, []) for image_id in image_ids}
    ground = {
        image_id: [
            EvaluationGroundTruth(image_id, item["annotation_id"], item["box"], item["visibility_level"])
            for item in gt[image_id]
        ]
        for image_id in image_ids
    }
    flat_gt = [item for image_id in image_ids for item in ground[image_id]]
    flat_predictions = [item for image_id in image_ids for item in by_image[image_id]]
    custom = evaluate_custom_metrics(ground, by_image, image_ids, 0.0, 0.50)
    coco = evaluate_coco_style(flat_gt, flat_predictions, image_ids)
    size = {name: {"ground_truth": 0, "matched": 0} for name in ("small", "medium", "large")}
    for image_id in image_ids:
        raw_gt = [{"box": item.box, "visibility_level": item.visibility_level} for item in ground[image_id]]
        raw_pred = [{"box": item.box, "confidence": item.confidence} for item in by_image[image_id]]
        matches, _, _, _, _ = evaluate_image_matches(raw_gt, raw_pred, 0.50)
        matched = {int(item["gt_index"]) for item in matches}
        for index, item in enumerate(raw_gt):
            width = item["box"][2] - item["box"][0]; height = item["box"][3] - item["box"][1]
            area = width * height
            bucket = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            size[bucket]["ground_truth"] += 1; size[bucket]["matched"] += int(index in matched)
    for values in size.values():
        values["recall"] = values["matched"] / values["ground_truth"] if values["ground_truth"] else None
    return {
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"],
        "recall": custom["overall"]["recall"],
        "R20": custom["by_visibility"].get("20", {}).get("recall"),
        "R40": custom["by_visibility"].get("40", {}).get("recall"),
        "fp_per_image": custom["false_positives_per_image"],
        "true_positives": custom["overall"]["true_positives"],
        "false_positives": custom["overall"]["false_positives"],
        "false_negatives": custom["overall"]["false_negatives"],
        "size_recall": size,
    }


def missed_gt_summary(rows: list[dict[str, Any]], gt: dict[int, list[dict[str, Any]]], image_ids: list[int]) -> dict[str, int]:
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_image[int(row["image_id"])].append(row)
    result = {"ground_truth": 0, "no_iou50_candidate": 0, "candidate_below_threshold_or_duplicate": 0}
    for image_id in image_ids:
        candidates = by_image[image_id]
        for target in gt[image_id]:
            result["ground_truth"] += 1
            overlaps = [row for row in candidates if _iou(row["box"], target["box"]) >= 0.50]
            if not overlaps:
                result["no_iou50_candidate"] += 1
            elif not any(row["above_operating_threshold"] and row["true_positive"] for row in overlaps):
                result["candidate_below_threshold_or_duplicate"] += 1
    return result


def _iou(a: list[float], b: list[float]) -> float:
    from forestpersons.detection import box_iou
    return box_iou(a, b)


def make_gallery(path: Path, samples: list[Any], rows: list[dict[str, Any]], method: str) -> None:
    key = method_key(method)
    sample_by_id = {int(sample.image_id): sample for sample in samples}
    cases = sorted(rows, key=lambda row: float(row[key] or 0.0))
    selected = []
    for pool in (
        [r for r in reversed(cases) if r["true_positive"]],
        [r for r in reversed(cases) if not r["true_positive"] and not r["duplicate"]],
        [r for r in cases if r["true_positive"]],
        [r for r in cases if r["duplicate"]],
    ):
        if pool:
            selected.append(pool[0])
    if not selected:
        return
    fig, axes = plt.subplots(1, len(selected), figsize=(5 * len(selected), 4))
    if len(selected) == 1:
        axes = [axes]
    for ax, row in zip(axes, selected, strict=True):
        sample = sample_by_id[int(row["image_id"])]
        with Image.open(sample.image_path) as opened:
            image = opened.convert("RGB")
        ax.imshow(image); ax.axis("off")
        x1, y1, x2, y2 = row["box"]
        ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor="red", linewidth=2))
        ax.set_title(f"{method} u={float(row[key]):.3f}\nscore={row['score']:.3f} TP={row['true_positive']} dup={row['duplicate']}", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def model_run(
    label: str, model_dir: Path, peer_dir: Path | None, cal_samples: list[Any], eval_samples: list[Any],
    output: Path,
) -> dict[str, Any]:
    summary = json.loads((model_dir / "summary.json").read_text())
    threshold = float(summary["selected"]["A_baseline"]["threshold"])
    cal_cache = load_cache(model_dir / "calibration_augmentation_predictions.json")
    eval_cache = load_cache(model_dir / "val600_augmentation_predictions.json")
    peer_cal = load_cache(peer_dir / "calibration_augmentation_predictions.json") if peer_dir else None
    peer_eval = load_cache(peer_dir / "val600_augmentation_predictions.json") if peer_dir else None
    cal_gt, cal_ids = gt_maps(cal_samples); eval_gt, eval_ids = gt_maps(eval_samples)
    cal_rows = candidate_rows(cal_cache, cal_gt, cal_ids, threshold, peer_cal)
    eval_rows = candidate_rows(eval_cache, eval_gt, eval_ids, threshold, peer_eval)
    methods = [method for method in METHODS if method != "model" or peer_dir is not None]
    results = []
    calibration_diagnostics = {method: diagnostics(cal_rows, method) for method in methods}
    # Combined is reported as deployable only when it improves calibration AURC over confidence.
    combined_supported = (
        calibration_diagnostics["combined"]["risk_coverage"]["AURC"]
        < calibration_diagnostics["confidence"]["risk_coverage"]["AURC"]
    )
    baseline_evaluation = evaluate_filtered(
        eval_rows, eval_gt, eval_ids, "confidence", 1.0
    )
    for method in methods:
        calibration_operating = [
            {"uncertainty": row[method_key(method)], "true_positive": row["true_positive"]}
            for row in cal_rows if row[method_key(method)] is not None and row["above_operating_threshold"]
        ]
        selection = choose_uncertainty_cutoff(calibration_operating, image_count=len(cal_ids), fp_budget=FP_BUDGET)
        metrics = evaluate_filtered(eval_rows, eval_gt, eval_ids, method, float(selection["cutoff"]))
        baseline_detections = baseline_evaluation["true_positives"] + baseline_evaluation["false_positives"]
        metrics["retained_detection_coverage"] = (
            (metrics["true_positives"] + metrics["false_positives"]) / baseline_detections
            if baseline_detections else 0.0
        )
        metrics["false_positives_removed"] = baseline_evaluation["false_positives"] - metrics["false_positives"]
        metrics["true_positives_lost"] = baseline_evaluation["true_positives"] - metrics["true_positives"]
        results.append({
            "method": method, "calibration": selection, "evaluation": metrics,
            "diagnostics": diagnostics(eval_rows, method),
            "deployable": method != "combined" or combined_supported,
        })
    output.mkdir(parents=True, exist_ok=True)
    make_gallery(output / f"{label}_uncertainty_gallery.jpg", eval_samples, eval_rows, "confidence")
    payload = {
        "model": label, "operating_confidence_threshold": threshold,
        "calibration_images": len(cal_ids), "evaluation_images": len(eval_ids),
        "combined_calibration_supported": combined_supported,
        "baseline_evaluation": baseline_evaluation,
        "missed_ground_truth": missed_gt_summary(eval_rows, eval_gt, eval_ids),
        "calibration_diagnostics": calibration_diagnostics, "results": results,
    }
    (output / f"{label}.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path("/Users/canberk/Desktop/LogXY"))
    parser.add_argument("--output-dir", type=Path, required=True)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16A.14 actual evaluation requires online W&B")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    root = args.artifact_root
    rgb_base = root / "outputs/phase16a1_forestpersons_multiscale_tta_20261121"
    thermal_dino = root / "outputs/forestpersons_ir/phase16a2_thermal_multiscale_tta_20261125_dino"
    thermal_yolo = root / "outputs/forestpersons_ir/phase16a2_thermal_multiscale_tta_20261125_yolo/yolo11s"
    rgb_cal_manifest = root / "outputs/subsets/forestpersons_val_fusion_calibration_200_seed20261015_manifest.json"
    rgb_val_manifest = root / "outputs/subsets/forestpersons_val_600_seed20261010_manifest.json"
    thermal_root = root / "data/forestpersons_ir/pilot_400_100_600_20261110"
    thermal_cal_manifest = thermal_root / "manifests/calibration.json"
    thermal_val_manifest = thermal_root / "manifests/val.json"
    rgb_cal = load_samples(root / "data", rgb_cal_manifest); rgb_val = load_samples(root / "data", rgb_val_manifest)
    thermal_cal = load_samples(thermal_root, thermal_cal_manifest); thermal_val = load_samples(thermal_root, thermal_val_manifest)
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        replace(
            tracking,
            run_name=tracking.run_name or "phase16a14_saved_prediction_uncertainty",
            group=tracking.group or "phase16a14_uncertainty_estimation",
            tags=(*tracking.tags, "phase16a14", "uncertainty"),
            phase="phase16a14_uncertainty_estimation",
        ),
        config={"phase": "16A.14", "saved_predictions_only": True, "fp_budget": FP_BUDGET, "holdout_used": False},
        job_type="evaluation",
    )
    try:
        specs = [
            ("rgb_frozen", rgb_base / "dino/frozen", rgb_base / "dino/lora", rgb_cal, rgb_val),
            ("rgb_lora", rgb_base / "dino/lora", rgb_base / "dino/frozen", rgb_cal, rgb_val),
            ("rgb_yolo11s", rgb_base / "yolo/yolo11s", None, rgb_cal, rgb_val),
            ("thermal_frozen", thermal_dino / "frozen", thermal_dino / "lora", thermal_cal, thermal_val),
            ("thermal_lora", thermal_dino / "lora", thermal_dino / "frozen", thermal_cal, thermal_val),
            ("thermal_yolo11s", thermal_yolo, None, thermal_cal, thermal_val),
        ]
        summaries = [model_run(label, directory, peer, cal, val, args.output_dir / "models") for label, directory, peer, cal, val in specs]
        table_rows = []
        for summary in summaries:
            for row in summary["results"]:
                metric = row["evaluation"]
                diag = row["diagnostics"]
                table_rows.append([
                    summary["model"], row["method"], row["deployable"], metric["AP"], metric["AP75"],
                    metric["recall"], metric["R20"], metric["R40"], metric["fp_per_image"],
                    diag["false_positive_error"]["AUROC"], diag["false_positive_error"]["AUPRC"],
                    diag["localization_error"]["AUROC"], diag["risk_coverage"]["AURC"],
                ])
        columns = ["model", "method", "deployable", "AP", "AP75", "recall", "R20", "R40", "fp_per_image", "fp_AUROC", "fp_AUPRC", "localization_AUROC", "AURC"]
        table = tracker.log_table("uncertainty_benchmark", columns=columns, rows=table_rows)
        if table is not None:
            tracker.log_native_bar("fp_auroc", table, label="method", value="fp_AUROC", title="False-positive error AUROC")
        best = max((row for row in table_rows if row[2]), key=lambda row: (row[9] if row[9] is not None else -1))
        tracker.update_summary({"models": len(summaries), "evaluated_methods": len(table_rows), "best_fp_AUROC": best[9]})
        aggregate = {"phase": "16A.14", "wandb_run_id": tracker.run_id, "wandb_url": tracker.run_url, "models": summaries, "table_columns": columns, "table_rows": table_rows}
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "summary.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
