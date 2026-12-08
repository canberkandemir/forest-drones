#!/usr/bin/env python3
"""Log verified Phase 16A.15 aggregate tables and native W&B charts."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--protocol-audit", type=Path, required=True)
    parser.add_argument("--evaluation-summary", type=Path, required=True)
    parser.add_argument("--image-checkpoint", type=Path, required=True)
    parser.add_argument("--scene-checkpoint", type=Path, required=True)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16A.15 aggregate logging requires online W&B")
    analysis = json.loads((args.analysis / "analysis_summary.json").read_text())
    audit = json.loads(args.protocol_audit.read_text())
    evaluation = json.loads(args.evaluation_summary.read_text())
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        replace(tracking, run_name=tracking.run_name or "phase16a15_scene_disjoint_aggregate", group=tracking.group or "phase16a15_scene_disjoint_evaluation", tags=(*tracking.tags, "phase16a15", "aggregate"), phase="phase16a15_scene_disjoint_evaluation"),
        config={"phase": "16A.15", "aggregate_metrics_only": True, "image_checkpoint": str(args.image_checkpoint), "scene_checkpoint": str(args.scene_checkpoint), "group_definition": audit["group_definition"]},
        job_type="reporting",
    )
    try:
        historical_rows = [
            ["ForestPersons RGB holdout1200", "image-disjoint", 1200, 50, "0 exact images; all 50 released sequence folders overlap training-side manifests", "historically exposed"],
            ["ForestPersons RGB scene216", "released-folder-disjoint", 216, 2, "0 released-folder overlap with train5000/calibration200/val600/holdout1200", "historically exposed; only two groups"],
            ["ForestPersonsIR test1376", "sequence-disjoint", 1376, 3, "sequences 055/076/084 excluded from development", "historically exposed; physical scene identity unavailable"],
            ["ForestBelongings protected", "acquisition-disjoint", 1179, None, "acquisition grouping used", "cross-dataset evaluation"],
            ["POP protected", "scene-disjoint", 900, None, "released scene grouping used", "cross-dataset evaluation"],
            ["AOS integral images", "official scene-disjoint", 9612, 18, "9,612 paired renderings from 18 independent samples", "correlated renderings"],
        ]
        historical = tracker.log_table("historical_partition_overlap_audit", columns=["partition", "isolation", "images", "groups", "verified_overlap_finding", "limitation"], rows=historical_rows)
        distribution_rows = []
        for partition, summary in audit["summaries"].items():
            distribution_rows.append([partition, summary["images"], summary["person_annotations"], summary["groups"], summary["visibility"].get("20", 0), summary["visibility"].get("40", 0), summary["visibility"].get("70", 0), summary["visibility"].get("100", 0)])
        distribution = tracker.log_table("dataset_group_distributions", columns=["partition", "images", "persons", "groups", "V20", "V40", "V70", "V100"], rows=distribution_rows)
        comparison_rows = []
        for model, metrics in analysis["locked_metrics"].items():
            comparison_rows.append([model, metrics["AP"], metrics["AP50"], metrics["AP75"], metrics["AR100"], metrics["precision"], metrics["recall"], metrics["R20"], metrics["R40"], metrics["R70"], metrics["R100"], metrics["FP_per_image"], metrics["threshold"]])
        comparison = tracker.log_table("image_vs_scene_disjoint_comparison", columns=["model", "AP", "AP50", "AP75", "AR100", "precision", "recall", "R20", "R40", "R70", "R100", "FP_per_image", "threshold"], rows=comparison_rows)
        rgb = tracker.log_table("rgb_benchmark", columns=["model", "AP", "AP75", "recall", "FP_per_image"], rows=[[row[0], row[1], row[3], row[6], row[11]] for row in comparison_rows])
        thermal = tracker.log_table("thermal_benchmark_historical", columns=["model", "split", "AP", "AP75", "recall", "FP_per_image", "status"], rows=[["thermal-adapted Frozen MVR", "ForestPersonsIR val600", 0.4783, 0.3799, 0.9817, 0.395, "historical reference; not rerun"], ["YOLO11s zero-shot", "ForestPersonsIR val600", 0.6265, 0.7775, 0.9750, 0.755, "historical reference; not rerun"]])
        scene_rows = []
        for model in ("baseline", "scene_disjoint"):
            for row in read_csv(args.analysis / f"{model}_group_metrics.csv"):
                scene_rows.append([model, row["group"], int(row["images"]), int(row["ground_truth"]), float(row["recall"]), float(row["fp_per_image"])])
        scene_table = tracker.log_table("scene_sequence_performance", columns=["model", "verified_sequence_folder", "images", "ground_truth", "recall", "FP_per_image"], rows=scene_rows)
        visibility_rows = []
        for model, rows in analysis["subgroups"].items():
            for row in rows:
                if row["attribute"] == "visibility": visibility_rows.append([model, row["value"], row["ground_truth"], row["true_positives"], row["recall"]])
        visibility = tracker.log_table("visibility_specific_generalization", columns=["model", "visibility", "ground_truth", "true_positives", "recall"], rows=visibility_rows)
        transfer_rows = [[model, evaluation["calibration_selection"]["candidates"][model]["threshold"], values["calibration_fp_per_image"], values["evaluation_fp_per_image"], values["absolute_error"], values["budget_satisfied_on_evaluation"]] for model, values in analysis["calibration_transfer"].items()]
        transfer = tracker.log_table("calibration_transfer", columns=["model", "threshold", "calibration_FP_per_image", "evaluation_FP_per_image", "transfer_error", "evaluation_budget_satisfied"], rows=transfer_rows)
        import torch
        cost_rows = []
        for model, path in (("baseline", args.image_checkpoint), ("scene_disjoint", args.scene_checkpoint)):
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            eval_model = evaluation["models"][model]["locked_evaluation200"]
            cost_rows.append([model, checkpoint["training_samples"], checkpoint["completed_epoch"], checkpoint["training_samples"] * checkpoint["completed_epoch"], checkpoint["runtime_seconds"], checkpoint["peak_mps_driver_bytes"], eval_model["seconds_per_image"], checkpoint["parameter_counts"]["trainable"]])
        costs = tracker.log_table("computational_costs", columns=["model", "training_images", "epochs", "optimizer_steps", "training_seconds", "peak_MPS_bytes", "cached_head_seconds_per_image", "trainable_parameters"], rows=cost_rows)
        gap_rows = [[metric, value, analysis["relative_retention"].get(metric)] for metric, value in analysis["generalization_gap_scene_minus_image"].items()]
        gaps = tracker.log_table("generalization_gaps", columns=["metric", "scene_minus_image", "relative_retention"], rows=gap_rows)
        if comparison is not None:
            tracker.log_native_bar("ap_comparison", comparison, label="model", value="AP", title="Locked evaluation AP")
            tracker.log_native_bar("ap75_comparison", comparison, label="model", value="AP75", title="Locked evaluation AP75")
            tracker.log_native_bar("recall_comparison", comparison, label="model", value="recall", title="Locked evaluation recall")
            tracker.log_native_bar("fp_comparison", comparison, label="model", value="FP_per_image", title="Locked evaluation FP/image")
        if scene_table is not None:
            tracker.log_native_line("scene_recall", scene_table, x="verified_sequence_folder", y="recall", title="Recall by released sequence folder")
        if visibility is not None:
            tracker.log_native_bar("visibility_recall", visibility, label="visibility", value="recall", title="Visibility-specific recall")
        if gaps is not None:
            tracker.log_native_bar("generalization_gap", gaps, label="metric", value="scene_minus_image", title="Scene-minus-image generalization gap")
        if transfer is not None:
            tracker.log_native_bar("calibration_transfer", transfer, label="model", value="evaluation_FP_per_image", title="Calibration threshold transfer")
        if costs is not None:
            tracker.log_native_bar("training_cost", costs, label="model", value="training_seconds", title="Matched training cost")
        duplicate_count = audit["exact_hash_duplicates"]
        if isinstance(duplicate_count, dict):
            duplicate_count = duplicate_count.get("duplicate_groups", duplicate_count.get("count", 0))
        tracker.update_summary({"tables": 10, "native_charts": 9, "locked_evaluation_images": 200, "verified_groups": 40, "exact_hash_duplicates": int(duplicate_count), "scene_minus_image_AP": analysis["generalization_gap_scene_minus_image"]["AP"], "scene_minus_image_recall": analysis["generalization_gap_scene_minus_image"]["recall"]})
        print(json.dumps({"wandb_run_id": tracker.run_id, "wandb_url": tracker.run_url}, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
