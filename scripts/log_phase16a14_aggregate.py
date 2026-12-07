#!/usr/bin/env python3
"""Log aggregate Phase 16A.14 tables and native charts from verified local results."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--corruption-summary", type=Path, required=True)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16A.14 aggregate logging requires online W&B")
    data = json.loads(args.summary.read_text()); corruption = json.loads(args.corruption_summary.read_text())
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        replace(tracking, run_name=tracking.run_name or "phase16a14_uncertainty_aggregate", group=tracking.group or "phase16a14_uncertainty_estimation", tags=(*tracking.tags, "phase16a14", "aggregate"), phase="phase16a14_uncertainty_estimation"),
        config={"phase": "16A.14", "source_run": data["wandb_run_id"], "corruption_run": corruption["wandb_run_id"], "aggregate_metrics_only": True},
        job_type="reporting",
    )
    try:
        rows = []
        risk_rows = []
        localization_rows = []
        filtering_rows = []
        for model in data["models"]:
            modality = model["model"].split("_", 1)[0]
            baseline = model["baseline_evaluation"]
            for result in model["results"]:
                evaluation = result["evaluation"]; diagnostics = result["diagnostics"]
                row = [model["model"], result["method"], result["deployable"], evaluation["AP"], evaluation["AP75"], evaluation["recall"], evaluation["R20"], evaluation["R40"], evaluation["fp_per_image"], evaluation["retained_detection_coverage"], evaluation["false_positives_removed"], evaluation["true_positives_lost"], diagnostics["false_positive_error"]["AUROC"], diagnostics["false_positive_error"]["AUPRC"], diagnostics["localization_error"]["AUROC"], diagnostics["localization_error"]["AUPRC"], diagnostics["risk_coverage"]["AURC"]]
                rows.append(row)
                filtering_rows.append([model["model"], result["method"], baseline["false_positives"], evaluation["false_positives"], baseline["true_positives"], evaluation["true_positives"], evaluation["fp_per_image"]])
                localization_rows.append([model["model"], result["method"], diagnostics["localization_error"]["AUROC"], diagnostics["localization_error"]["AUPRC"]])
                for point in diagnostics["risk_coverage"]["points"]:
                    risk_rows.append([model["model"], result["method"], point["coverage"], point["risk"]])
        columns = ["model", "method", "deployable", "AP", "AP75", "recall", "R20", "R40", "fp_per_image", "retained_coverage", "FP_removed", "TP_lost", "FP_AUROC", "FP_AUPRC", "loc_AUROC", "loc_AUPRC", "AURC"]
        all_table = tracker.log_table("confidence_vs_uncertainty", columns=columns, rows=rows)
        tracker.log_table("rgb_uncertainty_benchmarks", columns=columns, rows=[row for row in rows if row[0].startswith("rgb_")])
        tracker.log_table("thermal_uncertainty_benchmarks", columns=columns, rows=[row for row in rows if row[0].startswith("thermal_")])
        tracker.log_table("tta_disagreement", columns=columns, rows=[row for row in rows if row[1] in ("tta_score", "tta_box")])
        tracker.log_table("frozen_lora_disagreement", columns=columns, rows=[row for row in rows if row[1] == "model"])
        filter_table = tracker.log_table("false_positive_filtering", columns=["model", "method", "baseline_FP", "filtered_FP", "baseline_TP", "filtered_TP", "fp_per_image"], rows=filtering_rows)
        risk_table = tracker.log_table("risk_coverage_operating_points", columns=["model", "method", "coverage", "risk"], rows=risk_rows)
        loc_table = tracker.log_table("localization_error_identification", columns=["model", "method", "AUROC", "AUPRC"], rows=localization_rows)
        corrupt_columns = ["dataset", "model", "corruption", "family", "mean_retained_uncertainty", "fp_AUROC", "fp_AUPRC", "AP", "AP75", "AP_loss_from_clean", "recall", "fp_per_image"]
        corrupt_table = tracker.log_table("clean_vs_corrupted_uncertainty", columns=corrupt_columns, rows=[[row[column] for column in corrupt_columns] for row in corruption["rows"]])
        if all_table is not None:
            tracker.log_native_bar("fp_error_auroc", all_table, label="method", value="FP_AUROC", title="False-positive error AUROC")
            tracker.log_native_bar("localization_error_auroc", all_table, label="method", value="loc_AUROC", title="Localization-error AUROC")
            tracker.log_native_bar("fp_budget", all_table, label="model", value="fp_per_image", title="Evaluation FP per image")
        if risk_table is not None:
            tracker.log_native_line("risk_coverage", risk_table, x="coverage", y="risk", title="Risk versus retained detection coverage")
        if filter_table is not None:
            tracker.log_native_bar("fp_reduction", filter_table, label="method", value="filtered_FP", title="False positives after filtering")
            tracker.log_native_bar("tp_retention", filter_table, label="method", value="filtered_TP", title="True positives after filtering")
        if loc_table is not None:
            tracker.log_native_bar("localization_pr", loc_table, label="method", value="AUPRC", title="Localization-error precision-recall area")
        if corrupt_table is not None:
            tracker.log_native_bar("corruption_uncertainty", corrupt_table, label="corruption", value="mean_retained_uncertainty", title="Clean versus corrupted uncertainty")
            tracker.log_native_bar("corruption_ap_loss", corrupt_table, label="corruption", value="AP_loss_from_clean", title="Performance versus corruption")
        tracker.update_summary({"models": len(data["models"]), "methods": len(rows), "tables": 9, "native_charts": 9, "corruption_conditions": len(corruption["rows"])})
        print(json.dumps({"wandb_run_id": tracker.run_id, "wandb_url": tracker.run_url}, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
