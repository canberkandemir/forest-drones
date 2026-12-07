#!/usr/bin/env python3
"""Publish approved aggregate Phase 16A.13 scalar tables/charts to W&B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forestpersons.experiment_tracking import ExperimentTracker, WandbConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-metrics", type=Path, required=True)
    parser.add_argument("--thermal-metrics", type=Path, required=True)
    parser.add_argument("--rgb-diagnostics", type=Path, required=True)
    parser.add_argument("--thermal-diagnostics", type=Path, required=True)
    parser.add_argument("--wandb-project", default="logxy")
    parser.add_argument("--wandb-entity")
    args = parser.parse_args()
    metrics = []
    for modality, path in (("rgb", args.rgb_metrics), ("thermal", args.thermal_metrics)):
        for row in json.loads(path.read_text(encoding="utf-8")):
            metrics.append((modality, row))
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="online", project=args.wandb_project, entity=args.wandb_entity,
            run_name="phase16a13_feature_representation_aggregate",
            group="phase16a13_feature_representation_ablation",
            tags=("phase16a13", "aggregate", "rgb", "thermal"),
            phase="phase16a13_feature_representation_ablation",
            retrospective_reporting=True,
        ),
        config={
            "phase": "16A.13", "source": "verified local metrics",
            "uploads": "approved aggregate scalar tables only",
        },
        job_type="reporting",
    )
    benchmark_columns = (
        "representation", "modality", "layers", "AP", "AP50", "AP75", "AR100",
        "precision", "recall", "R20", "R40", "R70", "R100", "FP_per_image",
        "calibration_FP_per_image", "threshold", "head_latency_ms", "train_seconds",
        "trainable_parameters", "peak_MPS_bytes",
    )
    benchmark_rows = []
    visibility_rows = []
    localization_rows = []
    for modality, row in metrics:
        name = f"{modality}:{row['label']}"
        benchmark_rows.append((
            name, modality, "+".join(map(str, row["layers"])), row["AP"], row["AP50"],
            row["AP75"], row["AR100"], row["precision"], row["recall"], row["R20"],
            row["R40"], row["R70"], row["R100"], row["false_positives_per_image"],
            row["calibration_fp_per_image"], row["confidence_threshold"],
            row["head_seconds_per_image"] * 1000, row["training_seconds"],
            row["parameter_counts"]["trainable"], row["training_peak_mps_bytes"],
        ))
        for visibility in (20, 40, 70, 100):
            visibility_rows.append((name, modality, visibility, row[f"R{visibility}"], row["visibility_denominators"].get(str(visibility), 0)))
        localization_rows.append((
            name, modality, row["raw_top300_iou50"]["fraction"],
            row["raw_top300_iou75"]["fraction"], row["post_nms_iou50"]["fraction"],
            row["post_nms_iou75"]["fraction"], row["operating_iou75"]["fraction"],
        ))
    benchmark = tracker.log_table("rgb_thermal_layer_ablation", columns=benchmark_columns, rows=benchmark_rows)
    for metric, title in (("AP", "AP by representation"), ("AP75", "AP75 by representation"), ("recall", "Recall by representation"), ("R20", "R20 by representation"), ("R40", "R40 by representation"), ("head_latency_ms", "Cached head latency by representation")):
        tracker.log_native_bar(metric.lower(), benchmark, label="representation", value=metric, title=title)
    tracker.log_table("visibility_specific_recall", columns=("representation", "modality", "visibility", "recall", "ground_truth"), rows=visibility_rows)
    localization = tracker.log_table("localization_coverage", columns=("representation", "modality", "raw_iou50", "raw_iou75", "post_nms_iou50", "post_nms_iou75", "operating_iou75"), rows=localization_rows)
    tracker.log_native_bar("raw_iou75", localization, label="representation", value="raw_iou75", title="Raw top-300 IoU>=0.75 coverage")
    tracker.log_native_bar("post_nms_iou75", localization, label="representation", value="post_nms_iou75", title="Post-NMS IoU>=0.75 coverage")
    redundancy_rows = []
    for modality, path in (("rgb", args.rgb_diagnostics), ("thermal", args.thermal_diagnostics)):
        data = json.loads(path.read_text(encoding="utf-8"))
        for pair, values in data["pairwise_same_patch_cosine"].items():
            redundancy_rows.append((modality, pair, values["mean"], values["std"]))
    redundancy = tracker.log_table("layer_redundancy", columns=("modality", "layer_pair", "mean_cosine", "std_cosine"), rows=redundancy_rows)
    tracker.log_native_bar("layer_redundancy", redundancy, label="layer_pair", value="mean_cosine", title="Same-patch inter-layer cosine")
    tracker.update_summary({"representations": len(benchmark_rows), "rgb_best_AP": max(row[1]["AP"] for row in metrics if row[0] == "rgb"), "thermal_best_AP": max(row[1]["AP"] for row in metrics if row[0] == "thermal")})
    print({"run_id": tracker.run_id, "run_url": tracker.run_url})
    tracker.finish()


if __name__ == "__main__":
    main()
