#!/usr/bin/env python3
"""Run Phase 16A.17 from preserved predictions and verified historical summaries."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from forestpersons import ForestPersonsDataset
from forestpersons.error_decomposition import (
    Detection,
    GroundTruth,
    binary_auroc,
    exclusive_prediction_taxonomy,
    ground_truth_coverage,
    score_independent_error_labels,
    summarize_coverage,
    visibility_coverage,
    xywh_to_xyxy,
)
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path("/Users/canberk/Desktop/LogXY"))
    parser.add_argument("--output-dir", type=Path, required=True)
    add_wandb_arguments(parser)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_ground_truth(
    data_root: Path, manifest_path: Path
) -> tuple[list[int], list[GroundTruth], dict[int, Any]]:
    dataset = ForestPersonsDataset(data_root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    manifest = read_json(manifest_path)
    image_ids = [int(item["image_id"]) for item in manifest["images"]]
    ground_truth: list[GroundTruth] = []
    selected_samples = {}
    for image_id in image_ids:
        sample = by_id[image_id]
        selected_samples[image_id] = sample
        for annotation in sample.annotations:
            metadata = annotation.get("metadata", {})
            if metadata.get("visibility_level") is None:
                continue
            ground_truth.append(
                GroundTruth(
                    image_id=image_id,
                    annotation_id=int(annotation["id"]),
                    box=xywh_to_xyxy(annotation["bbox"]),
                    visibility=int(metadata["visibility_level"]),
                    pose=str(metadata.get("pose", "unavailable")),
                )
            )
    return image_ids, ground_truth, selected_samples


def load_predictions(path: Path, image_ids: set[int]) -> list[Detection]:
    payload = read_json(path)
    predictions: list[Detection] = []
    for index, item in enumerate(payload):
        image_id = int(item["image_id"])
        if image_id not in image_ids:
            continue
        predictions.append(
            Detection(
                image_id=image_id,
                box=xywh_to_xyxy(item["bbox"]),
                score=float(item["score"]),
                source_index=index,
            )
        )
    return predictions


def eval_metrics(
    image_ids: list[int], ground_truth: list[GroundTruth], predictions: list[Detection]
) -> dict[str, Any]:
    gt = [
        EvaluationGroundTruth(
            image_id=item.image_id,
            annotation_id=item.annotation_id,
            box=list(item.box),
            visibility_level=item.visibility,
            pose=item.pose,
        )
        for item in ground_truth
    ]
    pred = [
        EvaluationPrediction(item.image_id, list(item.box), item.score)
        for item in predictions
    ]
    result = evaluate_coco_style(gt, pred, image_ids)
    return {
        "AP": result["AP"],
        "AP50": result["AP50"],
        "AP75": result["AP75"],
        "AR100": result["AR_by_max_dets"]["100"],
    }


def analyze_model(
    *,
    protocol: str,
    model: str,
    image_ids: list[int],
    ground_truth: list[GroundTruth],
    prediction_path: Path,
    threshold: float,
    reported_metrics: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    predictions = load_predictions(prediction_path, set(image_ids))
    all_taxonomy = exclusive_prediction_taxonomy(predictions, ground_truth)
    operating = [item for item in predictions if item.score >= threshold]
    operating_taxonomy = exclusive_prediction_taxonomy(operating, ground_truth)
    coverage_rows = ground_truth_coverage(predictions, ground_truth)
    operating_coverage_rows = ground_truth_coverage(operating, ground_truth)
    standard_fp_labels = [
        int(row["category"] != "correct") for row in all_taxonomy["prediction_rows"]
    ]
    independent_fp_labels = score_independent_error_labels(predictions, ground_truth)
    uncertainty_scores = [-item.score for item in predictions]
    category_by_source = {
        int(row["source_index"]): str(row["category"])
        for row in all_taxonomy["prediction_rows"]
    }
    kept_without_background = [
        item for item in predictions
        if category_by_source[item.source_index] != "background"
    ]
    kept_without_background_or_duplicates = [
        item for item in predictions
        if category_by_source[item.source_index] not in {"background", "duplicate"}
    ]
    measured = {
        "protocol": protocol,
        "model": model,
        "prediction_file": str(prediction_path),
        "saved_predictions": len(predictions),
        "threshold": threshold,
        "reported_metrics": reported_metrics,
        "post_nms_coverage": summarize_coverage(coverage_rows),
        "operating_coverage": summarize_coverage(operating_coverage_rows),
        "operating_taxonomy": operating_taxonomy["counts"],
        "all_saved_taxonomy": all_taxonomy["counts"],
        "confidence_fp_auroc_score_ranked_labels": binary_auroc(
            standard_fp_labels, uncertainty_scores
        ),
        "confidence_fp_auroc_score_independent_geometry_labels": binary_auroc(
            independent_fp_labels, uncertainty_scores
        ),
        "fp_prevalence_score_ranked_labels": (
            sum(standard_fp_labels) / len(standard_fp_labels) if standard_fp_labels else None
        ),
        "fp_prevalence_score_independent_geometry_labels": (
            sum(independent_fp_labels) / len(independent_fp_labels)
            if independent_fp_labels
            else None
        ),
        "oracle_background_removed": eval_metrics(
            image_ids, ground_truth, kept_without_background
        ),
        "oracle_background_and_duplicates_removed": eval_metrics(
            image_ids, ground_truth, kept_without_background_or_duplicates
        ),
        "oracle_warning": "ground-truth-informed diagnostic; not deployable",
        "raw_pre_nms_available": False,
    }
    visibility_rows = [
        {"protocol": protocol, "model": model, **row}
        for row in visibility_coverage(coverage_rows)
    ]
    taxonomy_rows = [
        {"protocol": protocol, "model": model, "category": key, "count": value}
        for key, value in operating_taxonomy["counts"].items()
    ]
    return measured, visibility_rows, taxonomy_rows


def model_specs(root: Path) -> list[dict[str, Any]]:
    final = read_json(
        root / "outputs/benchmark/forestpersons_final_detectors_holdout1200_20261102/summary.json"
    )
    unet = read_json(
        root / "outputs/dinov3_mvr/unet_decoder_pilot_20261110/evaluation_calibration200_val600/summary.json"
    )
    few = read_json(root / "outputs/phase16a16_few_shot_completion_20261208/summary/benchmark.json")
    specs = []
    for key in ("yolo11s", "frozen_mvr", "lora_mvr"):
        item = final["models"][key]
        specs.append(
            {
                "protocol": "rgb_holdout1200_image_disjoint",
                "model": key,
                "manifest": root / "outputs/subsets/forestpersons_val_fusion_independent_1200_seed20261015_manifest.json",
                "predictions": Path(item["prediction_file"]),
                "threshold": item["operating_point"]["confidence_threshold"],
                "metrics": {
                    metric: item[metric]
                    for metric in ("AP", "AP50", "AP75", "AR100")
                }
                | {
                    "recall": item["operating_point"]["overall"]["recall"],
                    "FP_per_image": item["operating_point"]["false_positives_per_image"],
                },
            }
        )
    unet_dir = root / "outputs/dinov3_mvr/unet_decoder_pilot_20261110/evaluation_calibration200_val600"
    for key, filename in (("baseline", "baseline_val600_predictions_coco.json"), ("unet", "unet_val600_predictions_coco.json")):
        item = unet["models"][key]["val600"]
        locked = item["locked_metrics"]["0.425"]
        specs.append(
            {
                "protocol": "rgb_val600_unet_matched_2ep",
                "model": f"{key}_fcos",
                "manifest": root / "outputs/subsets/forestpersons_val_600_seed20261010_manifest.json",
                "predictions": unet_dir / filename,
                "threshold": locked["confidence_threshold"],
                "metrics": {
                    "AP": item["AP"], "AP50": item["AP50"], "AP75": item["AP75"],
                    "AR100": item["AR100"], "recall": locked["overall"]["recall"],
                    "FP_per_image": locked["false_positives_per_image"],
                },
            }
        )
    for item in few["new_results"]:
        if item["status"] != "completed":
            continue
        arm = "frozen_b400" if item["model_family"].startswith("frozen") else "yolo_b400"
        specs.append(
            {
                "protocol": "rgb_val600_clean_b400",
                "model": arm,
                "manifest": root / "outputs/subsets/forestpersons_val_600_seed20261010_manifest.json",
                "predictions": root / f"outputs/phase16a16_few_shot_completion_20261208/evaluation/{arm}/evaluation_predictions_coco.json",
                "threshold": item["confidence_threshold"],
                "metrics": {key: item[key] for key in ("AP", "AP50", "AP75", "AR100", "recall", "false_positives_per_image")},
            }
        )
    return specs


def add_historical_evidence(root: Path) -> dict[str, Any]:
    uncertainty = read_json(
        root / "outputs/phase16a14_uncertainty_estimation_20261207_tiefixed/summary.json"
    )
    phase6 = read_json(
        root / "outputs/forestpersons_ir/phase6_thermal_generalization_20261117/analysis_summary_v2/benchmark.json"
    )
    post = read_json(
        root / "outputs/dinov3_mvr/postprocessing_20261025/calibration200_holdout1200_analysis_canonical/summary.json"
    )
    scene = read_json(root / "outputs/phase16a15_scene_disjoint_20261207/analysis/analysis_summary.json")
    return {
        "thermal_phase6": phase6,
        "raw_candidate_postprocessing": {
            "source": "outputs/dinov3_mvr/postprocessing_20261025/calibration200_holdout1200_analysis_canonical",
            "raw_failure_summary": post.get("failure_stage_counts"),
            "locked_results": post.get("holdout_rows"),
        },
        "uncertainty_phase16a14": {
            "models": [
                {
                    "model": item["model"],
                    "baseline": item["baseline_evaluation"],
                    "missed_ground_truth": item["missed_ground_truth"],
                    "confidence_fp_auroc": next(
                        row["diagnostics"]["false_positive_error"]["AUROC"]
                        for row in item["results"] if row["method"] == "confidence"
                    ),
                    "candidate_count": next(
                        row["diagnostics"]["false_positive_error"]["count"]
                        for row in item["results"] if row["method"] == "confidence"
                    ),
                    "fp_prevalence": next(
                        row["diagnostics"]["false_positive_error"]["positives"]
                        / row["diagnostics"]["false_positive_error"]["count"]
                        for row in item["results"] if row["method"] == "confidence"
                    ),
                }
                for item in uncertainty["models"]
            ],
            "audit_note": "reported AUROC labels inherit score-ranked one-to-one matching and candidate pools with strong FP prevalence; fresh score-independent geometry labels are reported for the selected RGB comparisons",
        },
        "scene_isolation": scene,
    }


def create_gallery(
    output_path: Path,
    data_root: Path,
    samples: dict[int, Any],
    ground_truth: list[GroundTruth],
    model_results: dict[str, dict[str, Any]],
    model_predictions: dict[str, list[Detection]],
) -> list[dict[str, Any]]:
    gt_by_id = {item.annotation_id: item for item in ground_truth}
    yolo_ids = set(model_results["yolo11s"]["operating_matched_ids"])
    frozen_ids = set(model_results["frozen_mvr"]["operating_matched_ids"])
    candidates = {
        "both detected": sorted(yolo_ids & frozen_ids),
        "YOLO only": sorted(yolo_ids - frozen_ids),
        "DINO only": sorted(frozen_ids - yolo_ids),
        "missed by both": sorted(set(gt_by_id) - yolo_ids - frozen_ids),
    }
    selected: list[tuple[str, int | str]] = []
    for label, ids in candidates.items():
        ordered = sorted(ids, key=lambda identifier: (gt_by_id[identifier].visibility != 20, identifier))
        if ordered:
            selected.append((label, ordered[0]))
    if not selected:
        return []
    tiles = []
    rows = []
    for label, annotation_id in selected:
        gt = gt_by_id[annotation_id]
        sample = samples[int(gt.image_id)]
        image_path = data_root / "images" / sample.file_name
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((560, 315))
        scale_x = image.width / sample.width
        scale_y = image.height / sample.height
        draw = ImageDraw.Draw(image)
        gx1, gy1, gx2, gy2 = gt.box
        draw.rectangle((gx1 * scale_x, gy1 * scale_y, gx2 * scale_x, gy2 * scale_y), outline="lime", width=3)
        for model, color in (("yolo11s", "cyan"), ("frozen_mvr", "orange")):
            image_predictions = [item for item in model_predictions[model] if item.image_id == gt.image_id]
            if image_predictions:
                best = max(image_predictions, key=lambda item: _iou(item.box, gt.box))
                if _iou(best.box, gt.box) >= 0.1:
                    x1, y1, x2, y2 = best.box
                    draw.rectangle((x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y), outline=color, width=2)
                    draw.text((x1 * scale_x, max(0, y1 * scale_y - 13)), f"{model} {best.score:.2f} IoU {_iou(best.box, gt.box):.2f}", fill=color)
        canvas = Image.new("RGB", (580, 355), "white")
        canvas.paste(image, (10, 30))
        ImageDraw.Draw(canvas).text((10, 8), f"{label}; V{gt.visibility}; ann {annotation_id}", fill="black")
        tiles.append(canvas)
        rows.append({"category": label, "image_id": gt.image_id, "annotation_id": annotation_id, "visibility": gt.visibility, "file_name": sample.file_name})
    grid = Image.new("RGB", (1160, 710), "white")
    for index, tile in enumerate(tiles):
        grid.paste(tile, ((index % 2) * 580, (index // 2) * 355))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(output_path, quality=92)
    return rows


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    from forestpersons.error_decomposition import iou
    return iou(a, b)


def main() -> None:
    args = parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16A.17 requires online W&B")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        replace(
            tracking,
            run_name=tracking.run_name or "phase16a17_error_decomposition",
            group=tracking.group or "phase16a17_error_decomposition",
            tags=(*tracking.tags, "phase16a17", "saved-predictions", "diagnostic"),
            phase="phase16a17_error_decomposition",
        ),
        config={"phase": "16A.17", "saved_predictions_only": True, "training": False},
        job_type="analysis",
    )
    started = time.perf_counter()
    try:
        cache: dict[str, tuple[list[int], list[GroundTruth], dict[int, Any]]] = {}
        results = []
        visibility_rows: list[dict[str, Any]] = []
        taxonomy_rows: list[dict[str, Any]] = []
        predictions_by_protocol_model: dict[tuple[str, str], list[Detection]] = {}
        for spec in model_specs(args.artifact_root):
            manifest_key = str(spec["manifest"])
            if manifest_key not in cache:
                cache[manifest_key] = load_ground_truth(args.artifact_root / "data", spec["manifest"])
            image_ids, gt, _samples = cache[manifest_key]
            measured, visibility, taxonomy = analyze_model(
                protocol=spec["protocol"], model=spec["model"], image_ids=image_ids,
                ground_truth=gt, prediction_path=spec["predictions"], threshold=spec["threshold"],
                reported_metrics=spec["metrics"],
            )
            predictions = load_predictions(spec["predictions"], set(image_ids))
            op_taxonomy = exclusive_prediction_taxonomy(
                [item for item in predictions if item.score >= spec["threshold"]], gt
            )
            measured["operating_matched_ids"] = op_taxonomy["matched_annotation_ids"]
            results.append(measured)
            visibility_rows.extend(visibility)
            taxonomy_rows.extend(taxonomy)
            predictions_by_protocol_model[(spec["protocol"], spec["model"])] = predictions

        historical = add_historical_evidence(args.artifact_root)
        holdout_key = str(args.artifact_root / "outputs/subsets/forestpersons_val_fusion_independent_1200_seed20261015_manifest.json")
        _ids, holdout_gt, samples = cache[holdout_key]
        holdout_results = {item["model"]: item for item in results if item["protocol"] == "rgb_holdout1200_image_disjoint"}
        gallery_rows = create_gallery(
            output / "visualizations/yolo_vs_dino_holdout1200.jpg",
            args.artifact_root / "data", samples, holdout_gt, holdout_results,
            {model: predictions_by_protocol_model[("rgb_holdout1200_image_disjoint", model)] for model in ("yolo11s", "frozen_mvr")},
        )
        write_csv(output / "error_taxonomy.csv", taxonomy_rows)
        write_csv(output / "visibility_coverage.csv", visibility_rows)
        write_csv(output / "visualization_index.csv", gallery_rows)
        write_json(output / "model_error_decomposition.json", results)
        write_json(output / "historical_evidence.json", historical)

        taxonomy_table = tracker.log_table(
            "model_specific_error_taxonomy",
            columns=["protocol", "model", "category", "count"],
            rows=[[row["protocol"], row["model"], row["category"], row["count"]] for row in taxonomy_rows],
        )
        coverage_table = tracker.log_table(
            "post_nms_candidate_coverage",
            columns=["protocol", "model", "GT", "IoU50", "IoU75", "median_best_IoU", "raw_pre_nms_available"],
            rows=[[item["protocol"], item["model"], item["post_nms_coverage"]["ground_truth"], item["post_nms_coverage"]["iou50"], item["post_nms_coverage"]["iou75"], item["post_nms_coverage"]["median_best_iou"], item["raw_pre_nms_available"]] for item in results],
        )
        visibility_table = tracker.log_table(
            "visibility_specific_errors",
            columns=["protocol", "model", "visibility", "GT", "IoU50", "IoU75", "median_best_IoU"],
            rows=[[row["protocol"], row["model"], row["visibility"], row["ground_truth"], row["iou50"], row["iou75"], row["median_best_iou"]] for row in visibility_rows],
        )
        oracle_table = tracker.log_table(
            "oracle_upper_bounds",
            columns=["protocol", "model", "observed_AP", "background_removed_AP", "background_duplicate_removed_AP", "diagnostic_only"],
            rows=[[item["protocol"], item["model"], item["reported_metrics"].get("AP"), item["oracle_background_removed"]["AP"], item["oracle_background_and_duplicates_removed"]["AP"], True] for item in results],
        )
        confidence_table = tracker.log_table(
            "confidence_error_audit",
            columns=["protocol", "model", "score_ranked_FP_AUROC", "geometry_only_FP_AUROC", "score_ranked_FP_prevalence", "geometry_only_FP_prevalence"],
            rows=[[item["protocol"], item["model"], item["confidence_fp_auroc_score_ranked_labels"], item["confidence_fp_auroc_score_independent_geometry_labels"], item["fp_prevalence_score_ranked_labels"], item["fp_prevalence_score_independent_geometry_labels"]] for item in results],
        )
        historical_table = tracker.log_table(
            "historical_confidence_auroc_audit",
            columns=["model", "candidate_count", "FP_prevalence", "reported_confidence_FP_AUROC", "matching_note"],
            rows=[[item["model"], item["candidate_count"], item["fp_prevalence"], item["confidence_fp_auroc"], "score-ranked one-to-one labels; candidate-floor pool"] for item in historical["uncertainty_phase16a14"]["models"]],
        )
        domain_table = tracker.log_table(
            "sequence_folder_generalization",
            columns=["model", "AP", "AP75", "recall", "R20", "R40", "FP_per_image"],
            rows=[[model, values["AP"], values["AP75"], values["recall"], values["R20"], values["R40"], values["FP_per_image"]] for model, values in historical["scene_isolation"]["locked_metrics"].items()],
        )
        raw_stage_table = tracker.log_table(
            "candidate_generation_failures",
            columns=["model", "stage", "missed_ground_truth"],
            rows=[[model, stage, count] for model, stages in historical["raw_candidate_postprocessing"]["raw_failure_summary"].items() for stage, count in stages.items()],
        )
        localization_table = tracker.log_table(
            "localization_errors",
            columns=["protocol", "model", "GT", "IoU50", "IoU75", "median_best_IoU", "median_center_error", "median_width_ratio", "median_height_ratio"],
            rows=[[item["protocol"], item["model"], item["post_nms_coverage"]["ground_truth"], item["post_nms_coverage"]["iou50"], item["post_nms_coverage"]["iou75"], item["post_nms_coverage"]["median_best_iou"], item["post_nms_coverage"]["median_normalized_center_error"], item["post_nms_coverage"]["median_width_ratio"], item["post_nms_coverage"]["median_height_ratio"]] for item in results],
        )
        size_table = tracker.log_table(
            "person_size_specific_errors",
            columns=["model", "size", "ground_truth", "matched", "recall"],
            rows=[[item["model"], size, values["ground_truth"], values["matched"], values["recall"]] for item in historical["uncertainty_phase16a14"]["models"] for size, values in item["baseline"]["size_recall"].items()],
        )
        thermal_table = tracker.log_table(
            "thermal_error_summary",
            columns=["model", "AP", "AP75", "recall", "R20", "R40", "FP_per_image", "post_NMS_IoU50", "post_NMS_IoU75"],
            rows=[[item["label"], item["AP"], item["AP75"], item["recall"], item["R20"], item["R40"], item["fp_per_image"], item["localization"]["best_iou_ge_050"], item["localization"]["best_iou_ge_075"]] for item in historical["thermal_phase6"]["runs"]],
        )
        intervention_table = tracker.log_table(
            "comparative_intervention_effects",
            columns=["comparison", "protocol", "delta_AP", "delta_AP75", "delta_recall", "delta_FP_per_image", "interpretation"],
            rows=[
                ["LoRA minus Frozen", "RGB holdout1200", 0.0031672717, -0.0083230280, 0.0020533881, 0.0183333333, "small AP/recall gain; AP75 and FP worsened"],
                ["U-Net minus canonical", "RGB matched val600 2ep", -0.0658545904, -0.0708315317, -0.1321762350, -0.0933333333, "lower FP accompanied major coverage/recall loss"],
                ["folder-disjoint minus image-disjoint", "RGB evaluation200", -0.0822552346, -0.0609151308, -0.1004566210, 0.045, "released-folder generalization loss"],
                ["thermal LoRA minus Frozen", "ForestPersonsIR test1376", 0.0090592366, 0.0521364071, -0.0031705770, 0.1359011628, "AP75 gain but FP-budget regression"],
            ],
        )
        if taxonomy_table is not None:
            tracker.log_native_bar("error_category_distribution", taxonomy_table, label="category", value="count", title="Operating-point error categories")
        if coverage_table is not None:
            tracker.log_native_bar("iou75_coverage", coverage_table, label="model", value="IoU75", title="Post-NMS IoU>=0.75 coverage")
        if visibility_table is not None:
            tracker.log_native_bar("visibility_iou50", visibility_table, label="visibility", value="IoU50", title="Visibility-specific IoU>=0.50 coverage")
        if oracle_table is not None:
            tracker.log_native_bar("oracle_ap", oracle_table, label="model", value="background_duplicate_removed_AP", title="Diagnostic oracle AP")
        if confidence_table is not None:
            tracker.log_native_bar("confidence_fp_auroc", confidence_table, label="model", value="geometry_only_FP_AUROC", title="Score-independent confidence FP AUROC")
        if historical_table is not None:
            tracker.log_native_bar("historical_confidence_auroc", historical_table, label="model", value="reported_confidence_FP_AUROC", title="Historical confidence FP AUROC")
        if domain_table is not None:
            tracker.log_native_bar("folder_isolation_ap75", domain_table, label="model", value="AP75", title="Folder-isolation AP75")
        if raw_stage_table is not None:
            tracker.log_native_bar("candidate_stage_failures", raw_stage_table, label="stage", value="missed_ground_truth", title="Raw-candidate failure stages")
        if localization_table is not None:
            tracker.log_native_bar("localization_center_error", localization_table, label="model", value="median_center_error", title="Median normalized center error")
        if size_table is not None:
            tracker.log_native_bar("person_size_recall", size_table, label="size", value="recall", title="Person-size recall")
        if thermal_table is not None:
            tracker.log_native_bar("thermal_iou75_coverage", thermal_table, label="model", value="post_NMS_IoU75", title="Thermal post-NMS IoU>=0.75 coverage")
        if intervention_table is not None:
            tracker.log_native_bar("intervention_ap75_change", intervention_table, label="comparison", value="delta_AP75", title="Measured AP75 intervention effects")
        tracker.update_summary({
            "models_analyzed": len(results), "protocols": len({item["protocol"] for item in results}),
            "tables": 12, "native_charts": 12, "training": 0,
            "analysis_seconds": time.perf_counter() - started,
        })
        summary = {
            "phase": "16A.17", "status": "completed_saved_prediction_diagnostic",
            "wandb_run_id": tracker.run_id, "wandb_url": tracker.run_url,
            "models": results, "historical": historical,
            "visualizations": {"paired_gallery": str(output / "visualizations/yolo_vs_dino_holdout1200.jpg"), "index": str(output / "visualization_index.csv")},
            "runtime_seconds": time.perf_counter() - started,
        }
        write_json(output / "summary.json", summary)
        print(json.dumps({"wandb_run_id": tracker.run_id, "wandb_url": tracker.run_url, "output": str(output), "models": len(results)}, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
