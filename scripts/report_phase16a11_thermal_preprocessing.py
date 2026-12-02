#!/usr/bin/env python3
"""Publish Phase 16A.11 aggregate scalar evidence to W&B and local tracking."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from forestpersons.experiment_tracking import ExperimentTracker, WandbConfig


METHODS = ("identity", "clahe", "percentile", "gamma", "gaussian", "bilateral")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-root", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--source-test-control", type=Path, required=True)
    parser.add_argument("--benchmark-json", type=Path, required=True)
    parser.add_argument("--benchmark-csv", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    args = parser.parse_args()
    analysis = load(args.analysis)
    source_screen = {}
    pop_screen = {}
    for method in METHODS:
        source = load(args.phase_root / f"screen_source_{method}" / "summary.json")
        pop = load(args.phase_root / f"screen_pop_{method}" / "summary.json")
        source_row = source["results"]["calibration"]
        source_op = source_row["selected_operating_point"]
        source_screen[method] = {
            "AP": source_row["AP"], "AP50": source_row["AP50"], "AP75": source_row["AP75"],
            "AR100": source_row["AR100"], "threshold": source_op["confidence_threshold"],
            "precision": source_op["overall"]["precision"], "recall": source_op["overall"]["recall"],
            "R20": source_op["by_visibility"]["20"]["recall"],
            "R40": source_op["by_visibility"]["40"]["recall"],
            "FP_per_image": source_op["false_positives_per_image"],
            "preprocessing_latency_ms": source_row["preprocessing_latency_median_seconds"] * 1000,
            "total_latency_ms": source_row["latency_median_seconds"] * 1000,
            "peak_mps_bytes": source["observed_mps_driver_bytes"],
            "wandb_url": source["wandb_url"],
        }
        pop_row = pop["splits"]["val"]
        pop_op = pop_row["target_calibration_selected"]
        pop_screen[method] = {
            "AP": pop_row["AP"], "AP50": pop_row["AP50"], "AP75": pop_row["AP75"],
            "AR100": pop_row["AR100"], "threshold": pop_op["confidence_threshold"],
            "precision": pop_op["overall"]["precision"], "recall": pop_op["overall"]["recall"],
            "FP_per_image": pop_op["false_positives_per_image"],
            "preprocessing_latency_ms": pop_row["preprocessing_latency_median_seconds"] * 1000,
            "total_latency_ms": pop_row["latency_median_seconds"] * 1000,
            "peak_mps_bytes": pop["peak_mps_driver_bytes"],
            "wandb_url": pop["wandb_url"],
        }
    training = {}
    for method in ("identity", "gaussian"):
        rows = load(args.phase_root / f"train400_1ep_{method}" / "train_history.json")
        row = rows[-1]
        training[method] = {
            "images": row["processed_images"], "epochs": 1,
            "optimizer_steps": row["optimizer_steps_total"],
            "average_loss": row["loss"], "runtime_seconds": row["runtime_seconds"],
            "peak_mps_bytes": row["peak_mps_driver_bytes"],
            "wandb_run_id": row["wandb_run_id"], "wandb_run_url": row["wandb_run_url"],
        }
    source_test_control_summary = load(args.source_test_control / "summary.json")
    source_test_gaussian_summary = load(args.phase_root / "source_gaussian_test1376" / "summary.json")
    source_test_rows = []
    for label, summary in (
        ("identity_fixed_0.61", source_test_control_summary),
        ("gaussian_calibrated_0.58", source_test_gaussian_summary),
        ("gaussian_fixed_0.61", source_test_gaussian_summary),
    ):
        ranked = summary["results"]["test"]
        operating = (
            ranked["historical_threshold_operating"]
            if label == "gaussian_fixed_0.61"
            else ranked["locked_operating_point"]
        )
        source_test_rows.append({
            "dataset": "ForestPersonsIR test1376", "experiment": label,
            "AP": ranked["AP"], "AP50": ranked["AP50"], "AP75": ranked["AP75"],
            "AR100": ranked["AR100"], "threshold": operating["confidence_threshold"],
            "precision": operating["overall"]["precision"], "recall": operating["overall"]["recall"],
            "R20": operating["by_visibility"]["20"]["recall"],
            "R40": operating["by_visibility"]["40"]["recall"],
            "R70": operating["by_visibility"]["70"]["recall"],
            "R100": operating["by_visibility"]["100"]["recall"],
            "FP_per_image": operating["false_positives_per_image"],
            "latency_ms": ranked["latency_median_seconds"] * 1000,
            "preprocessing_latency_ms": ranked.get("preprocessing_latency_median_seconds", 0.0) * 1000,
            "wandb_url": summary.get("wandb_url"),
        })
    benchmark = {
        "phase": "16A.11", "date": "2026-12-02", "status": "completed",
        "architecture": "frozen DINOv3 ViT-S/16 + Full-MVR + FCOS",
        "image_audit": load(args.phase_root / "image_audit" / "thermal_image_audit.json"),
        "screening": {"ForestPersonsIR_calibration100": source_screen, "POP_calibration200": pop_screen},
        "selected_preprocessing": analysis["selection"],
        "inference_and_matched_training": analysis["forestpersons_ir"],
        "diagnostics": analysis["forestpersons_ir_diagnostics"],
        "POP_calibration_development_test": analysis["pop"],
        "ForestPersonsIR_test1376": source_test_rows,
        "training": training,
        "gallery": analysis["gallery"],
        "limitations": analysis["limitations"],
    }
    args.benchmark_json.parent.mkdir(parents=True, exist_ok=True)
    args.benchmark_json.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    csv_rows = []
    for dataset, section in benchmark["screening"].items():
        for method, values in section.items():
            csv_rows.append({"stage": "inference_screen", "dataset": dataset, "method": method, **values})
    for row in benchmark["inference_and_matched_training"]:
        csv_rows.append({"stage": "evaluation", "method": row["experiment"], **row})
    for row in benchmark["POP_calibration_development_test"]:
        csv_rows.append({"stage": "evaluation", "method": row["experiment"], **row})
    for row in benchmark["ForestPersonsIR_test1376"]:
        csv_rows.append({"stage": "protected_evaluation", "method": row["experiment"], **row})
    columns = sorted({key for row in csv_rows for key in row})
    with args.benchmark_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="online", project="logxy", run_name="phase16a11_thermal_preprocessing_aggregate_final",
            group="phase16a11_thermal_preprocessing",
            tags=("phase16a11", "aggregate", "thermal_preprocessing", "no_media"),
            local_root=args.local_root, phase="phase16a11_thermal_preprocessing",
            retrospective_reporting=True,
        ),
        config={
            "phase": "16A.11", "benchmark": str(args.benchmark_json.resolve()),
            "aggregate_scalar_reporting_only": True, "media_uploads": False,
            "predictions_uploaded": False, "checkpoints_uploaded": False,
        },
        job_type="analysis",
    )
    try:
        columns = ("dataset", "method", "AP", "AP75", "AR100", "precision", "recall", "R20", "R40", "FP_per_image", "threshold", "preprocessing_latency_ms", "total_latency_ms")
        screening_rows = []
        for dataset, section in benchmark["screening"].items():
            for method, values in section.items():
                screening_rows.append([dataset, method] + [values.get(key) for key in columns[2:]])
        screening_table = tracker.log_table("preprocessing_screen", columns=columns, rows=screening_rows)
        tracker.log_native_bar("screen_ap75", screening_table, label="method", value="AP75", title="Calibration AP75 by preprocessing")
        tracker.log_native_bar("screen_recall", screening_table, label="method", value="recall", title="Calibration recall by preprocessing")
        tracker.log_native_bar("screen_fp", screening_table, label="method", value="FP_per_image", title="Calibration FP/image (reference 0.425)")
        tracker.log_native_bar("screen_latency", screening_table, label="method", value="preprocessing_latency_ms", title="Preprocessing latency (ms/image)")

        final_columns = ("dataset", "experiment", "AP", "AP50", "AP75", "AR100", "precision", "recall", "R20", "R40", "FP_per_image", "threshold", "latency_ms", "preprocessing_latency_ms")
        final_rows = [[row.get(key) for key in final_columns] for row in benchmark["inference_and_matched_training"]]
        final_table = tracker.log_table("forestpersons_ir_final", columns=final_columns, rows=final_rows)
        tracker.log_native_bar("final_ap75", final_table, label="experiment", value="AP75", title="ForestPersonsIR val600 AP75")
        tracker.log_native_bar("final_recall", final_table, label="experiment", value="recall", title="ForestPersonsIR val600 recall")
        tracker.log_native_bar("final_fp", final_table, label="experiment", value="FP_per_image", title="ForestPersonsIR val600 FP/image")

        pop_columns = ("dataset", "experiment", "AP", "AP50", "AP75", "AR100", "precision", "recall", "FP_per_image", "threshold")
        pop_rows = [[row.get(key) for key in pop_columns] for row in benchmark["POP_calibration_development_test"]]
        pop_table = tracker.log_table("pop_fixed_comparison", columns=pop_columns, rows=pop_rows)
        tracker.log_native_bar("pop_ap75", pop_table, label="experiment", value="AP75", title="POP AP75 under identity and Gaussian input")
        tracker.log_native_bar("pop_recall", pop_table, label="experiment", value="recall", title="POP calibrated recall")
        tracker.log_native_bar("pop_fp", pop_table, label="experiment", value="FP_per_image", title="POP FP/image")

        test_columns = ("dataset", "experiment", "AP", "AP50", "AP75", "AR100", "precision", "recall", "R20", "R40", "FP_per_image", "threshold", "latency_ms", "preprocessing_latency_ms")
        test_rows = [[row.get(key) for key in test_columns] for row in benchmark["ForestPersonsIR_test1376"]]
        test_table = tracker.log_table("forestpersons_ir_test1376", columns=test_columns, rows=test_rows)
        tracker.log_native_bar("test_ap75", test_table, label="experiment", value="AP75", title="ForestPersonsIR test1376 AP75")
        tracker.log_native_bar("test_recall", test_table, label="experiment", value="recall", title="ForestPersonsIR test1376 recall")
        tracker.log_native_bar("test_fp", test_table, label="experiment", value="FP_per_image", title="ForestPersonsIR test1376 FP/image")

        visibility_rows = []
        size_rows = []
        coverage_rows = []
        for experiment, values in benchmark["diagnostics"].items():
            for visibility, row in values["visibility_recall"].items():
                visibility_rows.append([experiment, visibility, row["ground_truth"], row["matched"], row["recall"]])
            for size, row in values["size_recall_coco_area"].items():
                size_rows.append([experiment, size, row["ground_truth"], row["matched"], row["recall"]])
            coverage_rows.append([experiment, values["post_nms_candidate_iou50_coverage"], values["post_nms_candidate_iou75_coverage"], values["best_candidate_iou_median"]])
        visibility = tracker.log_table("visibility_performance", columns=("experiment", "visibility", "GT", "matched", "recall"), rows=visibility_rows)
        tracker.log_native_bar("visibility_recall", visibility, label="experiment", value="recall", title="Visibility-specific recall")
        size = tracker.log_table("person_size_performance", columns=("experiment", "COCO_size", "GT", "matched", "recall"), rows=size_rows)
        tracker.log_native_bar("size_recall", size, label="experiment", value="recall", title="COCO-size recall")
        coverage = tracker.log_table("post_nms_candidate_coverage", columns=("experiment", "IoU50_coverage", "IoU75_coverage", "median_best_IoU"), rows=coverage_rows)
        tracker.log_native_bar("iou75_coverage", coverage, label="experiment", value="IoU75_coverage", title="Post-NMS IoU≥0.75 candidate coverage")

        threshold_rows = []
        control = benchmark["inference_and_matched_training"][0]
        candidate = benchmark["inference_and_matched_training"][1]
        threshold_rows.extend([
            ["identity", "calibration_selected", control["threshold"], control["recall"], control["FP_per_image"]],
            ["gaussian", "calibration_selected", candidate["threshold"], candidate["recall"], candidate["FP_per_image"]],
        ])
        gaussian_summary = load(args.phase_root / "source_gaussian_cal_val" / "summary.json")
        fixed = gaussian_summary["results"]["val"]["historical_threshold_operating"]
        threshold_rows.append(["gaussian", "historical_fixed", 0.61, fixed["overall"]["recall"], fixed["false_positives_per_image"]])
        threshold_table = tracker.log_table("fixed_versus_recalibrated", columns=("method", "threshold_type", "threshold", "recall", "FP_per_image"), rows=threshold_rows)
        tracker.log_native_bar("threshold_fp", threshold_table, label="threshold_type", value="FP_per_image", title="Fixed versus recalibrated FP/image")

        training_rows = [[method, row["images"], row["optimizer_steps"], row["average_loss"], row["runtime_seconds"], row["peak_mps_bytes"], row["wandb_run_id"]] for method, row in training.items()]
        tracker.log_table("matched_training_cost", columns=("method", "images", "optimizer_steps", "average_loss", "runtime_seconds", "peak_mps_bytes", "run_id"), rows=training_rows)
        tracker.update_summary({
            "phase": 16.11, "selected_method": "gaussian",
            "source_inference_AP75_delta": benchmark["inference_and_matched_training"][1]["AP75"] - benchmark["inference_and_matched_training"][0]["AP75"],
            "matched_training_AP75_delta": benchmark["inference_and_matched_training"][3]["AP75"] - benchmark["inference_and_matched_training"][2]["AP75"],
            "POP_test_AP_delta": benchmark["POP_calibration_development_test"][5]["AP"] - benchmark["POP_calibration_development_test"][2]["AP"],
            "tables": 9, "native_charts": 17,
        })
        print(json.dumps({"run_id": tracker.run_id, "run_url": tracker.run_url, "local_dir": str(tracker.local_dir)}, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
