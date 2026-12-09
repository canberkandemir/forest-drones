#!/usr/bin/env python3
"""Summarize Phase 16A.16 from verified metrics and saved predictions."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from forestpersons import ForestPersonsDataset
from forestpersons.experiment_tracking import ExperimentTracker, WandbConfig


METRICS = ("AP", "AP50", "AP75", "AR100", "recall", "R20", "R40", "R70", "R100", "false_positives_per_image")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def iou_xywh(a: list[float], b: list[float]) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    inter = max(0.0, min(ax2, bx2) - max(a[0], b[0])) * max(0.0, min(ay2, by2) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def greedy_matches(gt: list[dict[str, Any]], pred: list[dict[str, Any]], threshold: float) -> set[int]:
    matched: set[int] = set()
    for candidate in sorted(pred, key=lambda row: float(row["score"]), reverse=True):
        choices = [(iou_xywh(candidate["bbox"], item["bbox"]), index) for index, item in enumerate(gt) if index not in matched]
        if choices:
            value, index = max(choices)
            if value >= 0.5:
                matched.add(index)
    return matched


def diagnostics(samples: list[Any], predictions: list[dict[str, Any]], threshold: float) -> tuple[dict[str, Any], dict[int, set[int]]]:
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        by_image[int(row["image_id"])].append(row)
    best_ious: list[float] = []
    visibility: dict[str, dict[str, int]] = defaultdict(lambda: {"gt": 0, "candidate_iou50": 0, "candidate_iou75": 0, "operating_matches": 0})
    size: dict[str, dict[str, int]] = defaultdict(lambda: {"gt": 0, "candidate_iou50": 0, "candidate_iou75": 0, "operating_matches": 0})
    operating_by_image: dict[int, set[int]] = {}
    for sample in samples:
        gt = [item for item in sample.annotations if item.get("metadata", {}).get("visibility_level") is not None]
        candidates = by_image[int(sample.image_id)]
        operating = [row for row in candidates if float(row["score"]) >= threshold]
        matches = greedy_matches(gt, operating, threshold)
        operating_by_image[int(sample.image_id)] = matches
        for index, item in enumerate(gt):
            best = max((iou_xywh(item["bbox"], row["bbox"]) for row in candidates), default=0.0)
            best_ious.append(best)
            vis = str(item["metadata"]["visibility_level"])
            area = float(item["bbox"][2]) * float(item["bbox"][3])
            size_name = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            for bucket in (visibility[vis], size[size_name]):
                bucket["gt"] += 1
                bucket["candidate_iou50"] += int(best >= 0.50)
                bucket["candidate_iou75"] += int(best >= 0.75)
                bucket["operating_matches"] += int(index in matches)
    ordered = sorted(best_ious)
    median = ordered[len(ordered) // 2] if ordered else 0.0
    return {
        "ground_truth": len(best_ious),
        "post_nms_candidate_iou50_count": sum(value >= 0.50 for value in best_ious),
        "post_nms_candidate_iou75_count": sum(value >= 0.75 for value in best_ious),
        "post_nms_candidate_iou50_coverage": sum(value >= 0.50 for value in best_ious) / len(best_ious),
        "post_nms_candidate_iou75_coverage": sum(value >= 0.75 for value in best_ious) / len(best_ious),
        "median_best_iou": median,
        "raw_pre_nms_available": False,
        "visibility": dict(sorted(visibility.items())),
        "size": dict(sorted(size.items())),
    }, operating_by_image


def panel(sample: Any, model_predictions: dict[str, list[dict[str, Any]]], thresholds: dict[str, float], output: Path, label: str) -> None:
    with Image.open(sample.image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for item in sample.annotations:
        if item.get("metadata", {}).get("visibility_level") is None:
            continue
        x, y, w, h = item["bbox"]
        vis = item["metadata"]["visibility_level"]
        draw.rectangle((x, y, x + w, y + h), outline="lime", width=4)
        draw.text((x, max(0, y - 14)), f"GT V{vis}", fill="lime")
    colors = {"frozen": "red", "yolo": "cyan"}
    for model, rows in model_predictions.items():
        for row in rows:
            if float(row["score"]) < thresholds[model]:
                continue
            x, y, w, h = row["bbox"]
            draw.rectangle((x, y, x + w, y + h), outline=colors[model], width=3)
            draw.text((x, y + h + 2), f"{model} {row['score']:.2f}", fill=colors[model])
    draw.rectangle((0, 0, min(image.width, 760), 28), fill="black")
    draw.text((8, 7), f"{label} | green=GT red=Frozen cyan=YOLO", fill="white")
    image.thumbnail((1280, 720))
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, quality=90)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--historical-rgb", type=Path, required=True)
    parser.add_argument("--historical-thermal", type=Path, required=True)
    parser.add_argument("--frozen-metrics", type=Path, required=True)
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    parser.add_argument("--yolo-metrics", type=Path, required=True)
    parser.add_argument("--yolo-training-summary", type=Path, required=True)
    parser.add_argument("--yolo-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = ForestPersonsDataset(args.root, split="val")
    by_file = {sample.file_name: sample for sample in dataset.samples}
    manifest = load(args.manifest)
    samples = [by_file[row["file_name"]] for row in manifest["images"]]
    frozen, yolo = load(args.frozen_metrics), load(args.yolo_metrics)
    yolo_training = load(args.yolo_training_summary)
    yolo["training_seconds"] = float(yolo_training["training_seconds"])
    frozen_pred, yolo_pred = load(args.frozen_predictions), load(args.yolo_predictions)
    frozen_diag, frozen_matches = diagnostics(samples, frozen_pred, float(frozen["confidence_threshold"]))
    yolo_diag, yolo_matches = diagnostics(samples, yolo_pred, float(yolo["confidence_threshold"]))

    pred_maps: dict[str, dict[int, list[dict[str, Any]]]] = {"frozen": defaultdict(list), "yolo": defaultdict(list)}
    for model, rows in (("frozen", frozen_pred), ("yolo", yolo_pred)):
        for row in rows:
            pred_maps[model][int(row["image_id"])].append(row)
    categories: dict[str, list[Any]] = defaultdict(list)
    for sample in samples:
        f = frozen_matches[int(sample.image_id)]
        y = yolo_matches[int(sample.image_id)]
        low = any(int(item.get("metadata", {}).get("visibility_level", 100)) <= 40 for item in sample.annotations)
        if low and y - f:
            categories["yolo_only_low_visibility"].append(sample)
        if low and f - y:
            categories["frozen_only_low_visibility"].append(sample)
        if f & y:
            categories["both_detect"].append(sample)
        if len(f | y) < len(sample.annotations):
            categories["persistent_miss"].append(sample)
    gallery_manifest = []
    for label in ("yolo_only_low_visibility", "frozen_only_low_visibility", "both_detect", "persistent_miss"):
        for index, sample in enumerate(categories[label][:2]):
            path = args.output_dir / "visualizations" / f"{label}_{index + 1}.jpg"
            panel(sample, {model: pred_maps[model][int(sample.image_id)] for model in pred_maps}, {"frozen": frozen["confidence_threshold"], "yolo": yolo["confidence_threshold"]}, path, label)
            gallery_manifest.append({"category": label, "image_id": int(sample.image_id), "file_name": sample.file_name, "path": str(path)})

    historical = load(args.historical_rgb)
    thermal = load(args.historical_thermal)
    current_rows = []
    for protocol, row, status in (("clean_b400_phase16a16", frozen, "completed"), ("clean_b400_phase16a16", yolo, "completed")):
        current_rows.append({"protocol": protocol, "status": status, **{key: row.get(key) for key in ("model_family", "training_images", *METRICS, "confidence_threshold", "calibration_fp_per_image", "training_seconds", "evaluation_seconds_per_image", "peak_mps_driver_bytes", "trainable_parameters", "wandb_run_id", "wandb_run_url")}})
    current_rows.append({"protocol": "clean_b400_phase16a16", "status": "interrupted_resource_safety", "model_family": "lora_dinov3_vits16_full_mvr_fcos", "training_images": 400, **{key: None for key in METRICS}, "confidence_threshold": None, "calibration_fp_per_image": None, "training_seconds": None, "evaluation_seconds_per_image": None, "peak_mps_driver_bytes": 12756680704, "trainable_parameters": 997350, "wandb_run_id": "3xlzs789", "wandb_run_url": "https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/3xlzs789"})
    benchmark = {
        "phase": "16A.16", "status": "completed_bounded_with_lora_resource_interruption",
        "protocol": {"new_clean_b400": "protected-partition-clean train400; 20 epochs; 8000 image exposures; calibration200 threshold; val600 evaluation; single seed", "historical": "Phase 13 values retained under their original overlapping nested manifests and schedules; not merged with clean B400", "raw_candidate_limit": "saved outputs are post-NMS top-300 only"},
        "new_results": current_rows,
        "diagnostics": {"frozen": frozen_diag, "yolo": yolo_diag},
        "historical_rgb": historical["results"], "historical_thermal": thermal["results"],
        "gallery": gallery_manifest,
    }
    (args.output_dir / "benchmark.json").write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "benchmark.csv", current_rows)
    (args.output_dir / "diagnostics.json").write_text(json.dumps(benchmark["diagnostics"], indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "gallery_manifest.csv", gallery_manifest)

    tracker = ExperimentTracker.start(WandbConfig(mode="online", project=os.environ.get("WANDB_PROJECT", "logxy"), entity=os.environ.get("WANDB_ENTITY"), run_name="phase16a16_few_shot_completion_aggregate", group="phase16a16_few_shot_completion", tags=("phase16a16", "aggregate", "few-shot"), phase="phase16a16_few_shot_completion"), config={"phase": "16A.16", "source": "verified local aggregate metrics only", "media_upload": False}, job_type="report")
    try:
        historical_rows = [[row["model_family"], row["training_images"], row["AP"], row["AP75"], row["recall"], row["R20"], row["R40"], row["false_positives_per_image"], row.get("training_seconds", 0)] for row in historical["results"]]
        hist_table = tracker.log_table("historical_rgb_label_efficiency", columns=("model", "images", "AP", "AP75", "recall", "R20", "R40", "FP_per_image", "training_seconds"), rows=historical_rows)
        current_table = tracker.log_table("clean_b400_comparison", columns=("model", "status", "AP", "AP75", "AR100", "recall", "R20", "R40", "FP_per_image"), rows=[[row["model_family"], row["status"], row["AP"], row["AP75"], row["AR100"], row["recall"], row["R20"], row["R40"], row["false_positives_per_image"]] for row in current_rows])
        thermal_table = tracker.log_table("thermal_label_efficiency", columns=("model", "images", "AP", "AP75", "recall", "R20", "R40", "FP_per_image"), rows=[[row["arm"], row["train_images"], row["AP"], row["AP75"], row["recall"], row["R20"], row["R40"], row["fp_per_image"]] for row in thermal["results"]])
        tracker.log_table("training_schedule_compatibility", columns=("protocol", "model", "images", "status", "matched_unique_images", "matched_exposures"), rows=[["phase13_historical", row["model_family"], row["training_images"], "historical_only", False, False] for row in historical["results"]] + [["phase16a16_clean_b400", row["model_family"], 400, row["status"], True, True] for row in current_rows])
        tracker.log_table("visibility_specific_performance", columns=("model", "visibility", "GT", "candidate_iou50", "candidate_iou75", "operating_matches"), rows=[[model, vis, values["gt"], values["candidate_iou50"], values["candidate_iou75"], values["operating_matches"]] for model, diag in (("frozen", frozen_diag), ("yolo", yolo_diag)) for vis, values in diag["visibility"].items()])
        tracker.log_table("fp_budget_compliance", columns=("model", "calibration_FP", "evaluation_FP", "budget", "compliant_on_evaluation"), rows=[[row["model_family"], row["calibration_fp_per_image"], row["false_positives_per_image"], 0.425, row["false_positives_per_image"] is not None and row["false_positives_per_image"] <= 0.425] for row in current_rows])
        tracker.log_table("computational_costs", columns=("model", "status", "training_seconds", "inference_seconds_per_image", "peak_mps_bytes", "trainable_parameters"), rows=[[row["model_family"], row["status"], row["training_seconds"], row["evaluation_seconds_per_image"], row["peak_mps_driver_bytes"], row["trainable_parameters"]] for row in current_rows])
        for metric in ("AP", "AP75", "recall", "R20", "R40", "FP_per_image"):
            tracker.log_native_line(f"historical_{metric.lower()}", hist_table, x="images", y=metric, title=f"Historical RGB {metric} versus labeled images")
        for metric in ("AP", "AP75", "recall", "R20", "R40", "FP_per_image"):
            tracker.log_native_bar(f"clean_b400_{metric.lower()}", current_table, label="model", value=metric, title=f"Clean B400 {metric}")
        tracker.log_native_line("thermal_ap75", thermal_table, x="images", y="AP75", title="Thermal AP75 versus labeled images")
        tracker.update_summary({"historical_rgb_rows": len(historical_rows), "clean_b400_rows": len(current_rows), "thermal_rows": len(thermal["results"]), "native_tables": 7, "native_charts": 13, "lora_status": "interrupted_resource_safety"})
        benchmark["aggregate_wandb"] = {"run_id": tracker.run_id, "run_url": tracker.run_url}
        (args.output_dir / "benchmark.json").write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    finally:
        tracker.finish()
    print(json.dumps({"output": str(args.output_dir), "gallery": len(gallery_manifest), "wandb": benchmark.get("aggregate_wandb")}, indent=2))


if __name__ == "__main__":
    main()
