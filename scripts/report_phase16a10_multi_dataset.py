#!/usr/bin/env python3
"""Publish Phase 16A.10 aggregate scalar evidence to W&B and local tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
)


def rows(section: dict[str, dict[str, Any]], dataset: str) -> list[list[Any]]:
    output = []
    for model, metrics in section.items():
        output.append([
            dataset, model, metrics.get("AP"), metrics.get("AP50"), metrics.get("AP75"),
            metrics.get("AR100"), metrics.get("precision"), metrics.get("recall"),
            metrics.get("R20"), metrics.get("R40"), metrics.get("FP_per_image"),
            metrics.get("threshold"), metrics.get("run_id", "historical"),
        ])
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--target-history", type=Path, required=True)
    parser.add_argument("--mixed-history", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))

    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="online",
            project="logxy",
            run_name="phase16a10_multi_dataset_aggregate",
            group="phase16a10_multi_dataset_training",
            tags=("phase16a10", "aggregate", "multi_dataset", "no_media"),
            local_root=args.local_root,
            phase="phase16a10_multi_dataset_training",
            retrospective_reporting=True,
        ),
        config={
            "phase": "16A.10",
            "source": str(args.benchmark.resolve()),
            "scope": "aggregate scalar reporting only",
            "media_uploads": False,
            "raw_predictions_uploaded": False,
        },
        job_type="analysis",
    )
    try:
        tracker.log({"reporting": {"benchmark_rows": 12, "media_uploads": 0}}, step=0)
        metric_columns = [
            "dataset", "model", "AP", "AP50", "AP75", "AR100", "precision",
            "recall", "R20", "R40", "FP_per_image", "threshold", "run_id",
        ]
        pop_rows = rows(benchmark["pop_test900"], "POP test900")
        source_rows = rows(benchmark["source_test1376"], "ForestPersonsIR test1376")
        pop_table = tracker.log_table("pop_benchmark_comparison", columns=metric_columns, rows=pop_rows)
        source_table = tracker.log_table(
            "forestpersons_ir_benchmark_comparison", columns=metric_columns, rows=source_rows
        )
        tracker.log_native_bar("pop_ap", pop_table, label="model", value="AP", title="POP test900 AP")
        tracker.log_native_bar("pop_ap75", pop_table, label="model", value="AP75", title="POP test900 AP75")
        tracker.log_native_bar("pop_recall", pop_table, label="model", value="recall", title="POP test900 recall")
        tracker.log_native_bar("pop_fp", pop_table, label="model", value="FP_per_image", title="POP test900 FP/image (reference 0.425)")
        tracker.log_native_line("pop_recall_fp", pop_table, x="FP_per_image", y="recall", title="POP test900 recall versus FP/image")
        tracker.log_native_bar("source_ap", source_table, label="model", value="AP", title="ForestPersonsIR test1376 AP")
        tracker.log_native_bar("source_ap75", source_table, label="model", value="AP75", title="ForestPersonsIR test1376 AP75")
        tracker.log_native_bar("source_recall", source_table, label="model", value="recall", title="ForestPersonsIR source retention")
        tracker.log_native_bar("source_fp", source_table, label="model", value="FP_per_image", title="ForestPersonsIR FP/image (reference 0.425)")

        visibility_rows = []
        for model, metrics in benchmark["source_test1376"].items():
            for visibility in ("20", "40", "70", "100"):
                key = f"R{visibility}"
                if key in metrics:
                    visibility_rows.append([model, visibility, metrics[key]])
        visibility = tracker.log_table(
            "visibility_performance", columns=("model", "visibility", "recall"), rows=visibility_rows
        )
        tracker.log_native_bar(
            "visibility_recall", visibility, label="model", value="recall",
            title="ForestPersonsIR visibility-specific recall (all groups in table)",
        )

        size_rows = []
        for dataset, section in (("POP", benchmark["pop_test900"]), ("ForestPersonsIR", benchmark["source_test1376"])):
            for model, metrics in section.items():
                if "tiny_recall" in metrics:
                    size_rows.append([dataset, model, "tiny_lt32px", metrics["tiny_recall"]])
                if "post_nms_iou50_coverage" in metrics:
                    size_rows.append([dataset, model, "all_post_nms_iou50", metrics["post_nms_iou50_coverage"]])
                if "post_nms_iou75_coverage" in metrics:
                    size_rows.append([dataset, model, "all_post_nms_iou75", metrics["post_nms_iou75_coverage"]])
        size_table = tracker.log_table(
            "person_size_performance", columns=("dataset", "model", "statistic", "value"), rows=size_rows
        )
        tracker.log_native_bar(
            "tiny_and_candidate_coverage", size_table, label="model", value="value",
            title="Measured size/candidate statistics (see statistic column)",
        )

        training_rows = []
        for model, values in benchmark["training"].items():
            training_rows.append([
                model, values["epochs"], values["optimizer_steps"], values["total_exposures"],
                values["runtime_seconds"], values["peak_mps_bytes"], values["wandb_run_id"],
            ])
        tracker.log_table(
            "training_budget_comparison",
            columns=("model", "epochs", "optimizer_steps", "total_exposures", "runtime_seconds", "peak_mps_bytes", "run_id"),
            rows=training_rows,
        )
        tracker.log_table(
            "computational_costs",
            columns=("model", "runtime_seconds", "peak_mps_bytes", "optimizer_steps"),
            rows=[[row[0], row[4], row[5], row[2]] for row in training_rows],
        )

        calibration_rows = []
        for model, values in benchmark["shared_calibration"].items():
            calibration_rows.append([
                model, "shared", values["threshold"], values["combined_calibration_FP_per_image"],
                values["combined_calibration_recall"], values["pop_test_FP_per_image"],
                values["source_test_FP_per_image"],
            ])
        for model, values in benchmark["pop_test900"].items():
            if model.endswith("b200"):
                calibration_rows.append([model, "target_domain_specific", values["threshold"], None, None, values["FP_per_image"], None])
        for model, values in benchmark["source_test1376"].items():
            if model.endswith("b200"):
                calibration_rows.append([model, "source_domain_specific", values["threshold"], None, None, None, values["FP_per_image"]])
        calibration_table = tracker.log_table(
            "shared_versus_domain_specific_calibration",
            columns=("model", "calibration", "threshold", "calibration_FP_per_image", "calibration_recall", "POP_test_FP_per_image", "source_test_FP_per_image"),
            rows=calibration_rows,
        )
        tracker.log_native_bar(
            "shared_threshold_transfer", calibration_table, label="model", value="threshold",
            title="Shared versus domain-specific thresholds",
        )

        retention_rows = []
        original = benchmark["source_test1376"]["original_source"]
        for model, values in benchmark["source_test1376"].items():
            retention_rows.append([
                model, values["AP"], values["recall"], values["FP_per_image"],
                values["AP"] / original["AP"], values["recall"] / original["recall"],
            ])
        tracker.log_table(
            "source_domain_retention",
            columns=("model", "AP", "recall", "FP_per_image", "AP_retention_ratio", "recall_retention_ratio"),
            rows=retention_rows,
        )

        curve_rows = []
        domain_loss_rows = []
        for model, path in (("target_only_b200", args.target_history), ("mixed_b200", args.mixed_history)):
            history = json.loads(path.read_text(encoding="utf-8"))
            for row in history:
                curve_rows.append([model, row["epoch"], row["loss"]])
                if model == "mixed_b200":
                    source = row["domain_losses"]["source"]
                    target = row["domain_losses"]["target"]
                    domain_loss_rows.append([
                        row["epoch"],
                        source["classification_loss"] + source["box_loss"] + source["centerness_loss"],
                        target["classification_loss"] + target["box_loss"] + target["centerness_loss"],
                    ])
        curve = tracker.log_table(
            "training_loss_curves", columns=("model", "epoch", "average_loss"), rows=curve_rows
        )
        tracker.log_native_line(
            "training_loss", curve, x="epoch", y="average_loss", title="Measured epoch-average training loss"
        )
        domain_loss = tracker.log_table(
            "source_target_training_losses",
            columns=("epoch", "source_total_loss", "target_total_loss"),
            rows=domain_loss_rows,
        )
        tracker.log_native_line(
            "source_training_loss", domain_loss, x="epoch", y="source_total_loss",
            title="Mixed B200 source-domain training loss",
        )
        tracker.log_native_line(
            "target_training_loss", domain_loss, x="epoch", y="target_total_loss",
            title="Mixed B200 target-domain training loss",
        )

        scaling_rows = [
            ["target_only", 100, benchmark["pop_test900"]["target_only_b100"]["AP"], benchmark["pop_test900"]["target_only_b100"]["recall"]],
            ["target_only", 200, benchmark["pop_test900"]["target_only_b200"]["AP"], benchmark["pop_test900"]["target_only_b200"]["recall"]],
            ["mixed", 100, benchmark["pop_test900"]["mixed_b100"]["AP"], benchmark["pop_test900"]["mixed_b100"]["recall"]],
            ["mixed", 200, benchmark["pop_test900"]["mixed_b200"]["AP"], benchmark["pop_test900"]["mixed_b200"]["recall"]],
        ]
        scaling = tracker.log_table(
            "training_data_scaling", columns=("strategy", "images_per_domain", "POP_AP", "POP_recall"), rows=scaling_rows
        )
        tracker.log_native_line(
            "training_data_scaling_ap", scaling, x="images_per_domain", y="POP_AP",
            title="POP AP across B100 and B200 records",
        )

        tracker.update_summary({
            "phase": 16.10,
            "POP": benchmark["pop_test900"]["mixed_b200"],
            "source": benchmark["source_test1376"]["mixed_b200"],
            "tables": 11,
            "native_charts": 16,
        })
        print(json.dumps({"run_id": tracker.run_id, "run_url": tracker.run_url, "local_dir": str(tracker.local_dir)}, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
