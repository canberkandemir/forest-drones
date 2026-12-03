#!/usr/bin/env python3
"""Aggregate the bounded Phase 16A.12 environmental-robustness runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

from forestpersons.experiment_tracking import ExperimentTracker, WandbConfig


COMPARABLE_FAMILIES = (
    "gaussian_blur",
    "motion_blur",
    "sensor_noise",
    "reduced_resolution",
    "jpeg",
    "contrast_brightness",
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def scalar_rows(label: str, summary: dict[str, Any]) -> list[dict[str, Any]]:
    dataset, model = label.split("_", 1)
    rows = []
    for configuration, result in summary["results"].items():
        evaluation = result["evaluation"]
        fixed = evaluation["fixed_operating"]
        recalibrated = evaluation["recalibrated_operating"]
        subgroups = evaluation["fixed_subgroups"]
        raw = result["evaluation_timing"].get("raw_candidate_diagnostics") or {}
        post = evaluation["post_nms_candidate_diagnostics"]
        visibility = subgroups.get("visibility", {})
        size = subgroups.get("size", {})
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "configuration": configuration,
                "family": result["config"]["family"],
                "severity": result["config"]["severity"],
                "AP": evaluation["AP"],
                "AP50": evaluation["AP50"],
                "AP75": evaluation["AP75"],
                "AR100": evaluation["AR100"],
                "precision": fixed["overall"]["precision"],
                "recall": fixed["overall"]["recall"],
                "FP_per_image": fixed["false_positives_per_image"],
                "fixed_threshold": evaluation["fixed_threshold"],
                "recalibrated_threshold": evaluation["recalibrated_threshold"],
                "recalibrated_precision": recalibrated["overall"]["precision"],
                "recalibrated_recall": recalibrated["overall"]["recall"],
                "recalibrated_FP_per_image": recalibrated["false_positives_per_image"],
                "R20": visibility.get("20", {}).get("recall"),
                "R40": visibility.get("40", {}).get("recall"),
                "R70": visibility.get("70", {}).get("recall"),
                "R100": visibility.get("100", {}).get("recall"),
                "GT20": visibility.get("20", {}).get("ground_truth"),
                "GT40": visibility.get("40", {}).get("ground_truth"),
                "small_recall": size.get("small", {}).get("recall"),
                "small_GT": size.get("small", {}).get("ground_truth"),
                "medium_recall": size.get("medium", {}).get("recall"),
                "large_recall": size.get("large", {}).get("recall"),
                "raw_IoU50_coverage": raw.get("iou50_fraction"),
                "raw_IoU75_coverage": raw.get("iou75_fraction"),
                "raw_best_IoU_median": raw.get("best_iou_median"),
                "post_IoU50_coverage": post.get("iou50_fraction"),
                "post_IoU75_coverage": post.get("iou75_fraction"),
                "post_best_IoU_median": post.get("best_iou_median"),
                "AP_retention": evaluation["retention"]["AP"]["retention"],
                "AP75_retention": evaluation["retention"]["AP75"]["retention"],
                "recall_retention": evaluation["fixed_recall_retention"],
                "lost_vs_clean": evaluation["lost_vs_clean"],
                "recovered_vs_clean": evaluation["recovered_vs_clean"],
                "transform_median_ms": result["evaluation_timing"]["transform_median_ms"],
                "inference_median_ms": result["evaluation_timing"]["inference_median_ms"],
                "peak_mps_driver_bytes": result["evaluation_timing"]["peak_mps_driver_bytes"],
                "checkpoint_sha256": summary["checkpoint_sha256"],
                "wandb_run_id": summary["wandb_run_id"],
                "wandb_url": summary["wandb_url"],
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-yolo", type=Path, required=True)
    parser.add_argument("--rgb-frozen", type=Path, required=True)
    parser.add_argument("--thermal-yolo", type=Path, required=True)
    parser.add_argument("--thermal-frozen", type=Path, required=True)
    parser.add_argument("--benchmark-json", type=Path, required=True)
    parser.add_argument("--benchmark-csv", type=Path, required=True)
    parser.add_argument("--aggregate-dir", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    args = parser.parse_args()

    inputs = {
        "rgb_yolo11s": load(args.rgb_yolo),
        "rgb_frozen_mvr": load(args.rgb_frozen),
        "thermal_yolo11s": load(args.thermal_yolo),
        "thermal_frozen_mvr": load(args.thermal_frozen),
    }
    rows = [row for label, summary in inputs.items() for row in scalar_rows(label, summary)]
    write_csv(args.benchmark_csv, rows)
    args.aggregate_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.aggregate_dir / "environmental_robustness_comparison.csv", rows)

    mean_corruption = []
    for dataset in ("rgb", "thermal"):
        for model in ("yolo11s", "frozen_mvr"):
            selected = [
                row for row in rows
                if row["dataset"] == dataset
                and row["model"] == model
                and row["family"] in COMPARABLE_FAMILIES
            ]
            mean_corruption.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "configurations": len(selected),
                    "mean_AP": mean(row["AP"] for row in selected),
                    "mean_AP75": mean(row["AP75"] for row in selected),
                    "mean_recall": mean(row["recall"] for row in selected),
                    "mean_FP_per_image": mean(row["FP_per_image"] for row in selected),
                    "mean_AP_retention": mean(row["AP_retention"] for row in selected),
                    "mean_AP75_retention": mean(row["AP75_retention"] for row in selected),
                    "mean_R20": mean(row["R20"] for row in selected if row["R20"] is not None),
                    "mean_R40": mean(row["R40"] for row in selected if row["R40"] is not None),
                    "mean_small_recall": mean(
                        row["small_recall"] for row in selected if row["small_recall"] is not None
                    ),
                }
            )
    write_csv(args.aggregate_dir / "mean_corruption_performance.csv", mean_corruption)

    benchmark = {
        "phase": "16A.12",
        "date": "2026-12-03",
        "status": "completed_bounded_primary_matrix",
        "primary_matrix": {
            "rgb": ["clean", *COMPARABLE_FAMILIES, "rgb_haze"],
            "thermal": ["clean", *COMPARABLE_FAMILIES],
            "representative_severity_only": True,
        },
        "protocol": {
            "primary": "fixed clean-domain threshold",
            "secondary": "same corruption independently calibrated on calibration split",
            "FP_budget": 0.425,
            "evaluation": {"rgb": "ForestPersons val600", "thermal": "ForestPersonsIR val600"},
            "streaming": True,
            "corrupted_images_persisted": False,
        },
        "models": {
            label: {
                "checkpoint": summary["checkpoint"],
                "checkpoint_sha256": summary["checkpoint_sha256"],
                "fixed_threshold": summary["fixed_threshold"],
                "wandb_run_id": summary["wandb_run_id"],
                "wandb_url": summary["wandb_url"],
            }
            for label, summary in inputs.items()
        },
        "results": rows,
        "mean_corruption_performance": mean_corruption,
        "unexecuted": [
            "additional severity levels",
            "RGB LoRA robustness matrix",
            "thermal LoRA robustness matrix",
            "holdout1200/test1376/POP robustness matrices",
            "optional corruption-aware training",
        ],
        "excluded_runs": [
            "thermal YOLO run using best.pt instead of canonical last.pt",
            "interrupted RGB Frozen pre-vectorization run",
            "failed thermal Frozen import-path startup before inference",
        ],
        "limitations": [
            "Synthetic corruptions are controlled stress tests, not calibrated physical sensor or atmospheric models.",
            "RGB and thermal robustness means use the same six non-haze corruption families, but the datasets and clean performance differ.",
            "Only one representative severity per family was executed.",
            "Correlated frames were not treated as independent confidence-interval samples; no scene bootstrap is reported.",
        ],
    }
    args.benchmark_json.parent.mkdir(parents=True, exist_ok=True)
    args.benchmark_json.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    (args.aggregate_dir / "aggregate_summary.json").write_text(
        json.dumps(benchmark, indent=2) + "\n", encoding="utf-8"
    )

    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="online",
            project="logxy",
            run_name="phase16a12_environmental_robustness_aggregate_final",
            group="phase16a12_environmental_robustness",
            tags=("phase16a12", "aggregate", "robustness", "no_media"),
            local_root=args.local_root,
            phase="phase16a12_environmental_robustness",
            retrospective_reporting=True,
        ),
        config={
            "phase": "16A.12",
            "benchmark": str(args.benchmark_json.resolve()),
            "representative_severity_only": True,
            "media_uploads": False,
            "predictions_uploaded": False,
            "checkpoints_uploaded": False,
        },
        job_type="analysis",
    )
    try:
        main_columns = (
            "dataset", "model", "configuration", "AP", "AP50", "AP75", "AR100",
            "precision", "recall", "FP_per_image", "AP_retention", "AP75_retention",
            "transform_median_ms", "inference_median_ms",
        )
        for dataset in ("rgb", "thermal"):
            dataset_rows = [[row.get(key) for key in main_columns] for row in rows if row["dataset"] == dataset]
            table = tracker.log_table(f"{dataset}_robustness_comparison", columns=main_columns, rows=dataset_rows)
            tracker.log_native_bar(f"{dataset}_ap", table, label="configuration", value="AP", title=f"{dataset.upper()} AP by corruption")
            tracker.log_native_bar(f"{dataset}_ap75", table, label="configuration", value="AP75", title=f"{dataset.upper()} AP75 by corruption")
            tracker.log_native_bar(f"{dataset}_recall", table, label="configuration", value="recall", title=f"{dataset.upper()} recall by corruption")
            tracker.log_native_bar(f"{dataset}_fp", table, label="configuration", value="FP_per_image", title=f"{dataset.upper()} FP/image by corruption (reference 0.425)")

        threshold_columns = (
            "dataset", "model", "configuration", "fixed_threshold", "recall", "FP_per_image",
            "recalibrated_threshold", "recalibrated_recall", "recalibrated_FP_per_image",
        )
        threshold_table = tracker.log_table(
            "fixed_versus_recalibrated",
            columns=threshold_columns,
            rows=[[row.get(key) for key in threshold_columns] for row in rows],
        )
        tracker.log_native_bar("fixed_fp", threshold_table, label="configuration", value="FP_per_image", title="Fixed-threshold FP/image")
        tracker.log_native_bar("recalibrated_fp", threshold_table, label="configuration", value="recalibrated_FP_per_image", title="Recalibrated FP/image")

        visibility_columns = ("dataset", "model", "configuration", "GT20", "R20", "GT40", "R40")
        visibility_table = tracker.log_table(
            "visibility_specific_robustness",
            columns=visibility_columns,
            rows=[[row.get(key) for key in visibility_columns] for row in rows],
        )
        tracker.log_native_bar("r20", visibility_table, label="configuration", value="R20", title="R20 by corruption")
        tracker.log_native_bar("r40", visibility_table, label="configuration", value="R40", title="R40 by corruption")

        size_columns = ("dataset", "model", "configuration", "small_GT", "small_recall", "medium_recall", "large_recall")
        size_table = tracker.log_table(
            "person_size_specific_robustness",
            columns=size_columns,
            rows=[[row.get(key) for key in size_columns] for row in rows],
        )
        tracker.log_native_bar("small_recall", size_table, label="configuration", value="small_recall", title="Small-person recall by corruption")

        coverage_columns = (
            "dataset", "model", "configuration", "raw_IoU50_coverage", "raw_IoU75_coverage",
            "post_IoU50_coverage", "post_IoU75_coverage", "post_best_IoU_median",
        )
        coverage_table = tracker.log_table(
            "candidate_and_localization_coverage",
            columns=coverage_columns,
            rows=[[row.get(key) for key in coverage_columns] for row in rows],
        )
        tracker.log_native_bar("raw_iou75", coverage_table, label="configuration", value="raw_IoU75_coverage", title="Raw IoU>=0.75 candidate coverage")
        tracker.log_native_bar("post_iou75", coverage_table, label="configuration", value="post_IoU75_coverage", title="Post-NMS IoU>=0.75 candidate coverage")

        mean_columns = tuple(mean_corruption[0])
        mean_table = tracker.log_table(
            "mean_corruption_performance",
            columns=mean_columns,
            rows=[[row.get(key) for key in mean_columns] for row in mean_corruption],
        )
        tracker.log_native_bar("mean_ap_retention", mean_table, label="model", value="mean_AP_retention", title="Mean AP retention across six matched corruptions")
        tracker.log_native_bar("mean_ap75_retention", mean_table, label="model", value="mean_AP75_retention", title="Mean AP75 retention across six matched corruptions")
        tracker.update_summary(
            {
                "phase": 16.12,
                "valid_primary_runs": 4,
                "evaluated_configurations": len(rows),
                "aggregate_tables": 7,
                "native_charts": 16,
                "synthetic_physical_claims": False,
            }
        )
        print(json.dumps({"run_id": tracker.run_id, "run_url": tracker.run_url, "local_dir": str(tracker.local_dir)}, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
