#!/usr/bin/env python3
"""Analyze confidence uncertainty under preserved Phase 16A.12 corruptions."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.uncertainty import binary_ranking_metrics, label_candidates
from evaluate_phase16a14_uncertainty import gt_maps, load_samples


def load_coco(path: Path) -> dict[int, list[dict[str, Any]]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    result: dict[int, list[dict[str, Any]]] = {}
    for row in payload:
        x, y, w, h = [float(v) for v in row["bbox"]]
        result.setdefault(int(row["image_id"]), []).append(
            {"box": [x, y, x + w, y + h], "score": float(row["score"])}
        )
    return result


def evaluate_directory(directory: Path, gt: dict[int, list[dict[str, Any]]], image_ids: list[int]) -> list[dict[str, Any]]:
    summary = json.loads((directory / "summary.json").read_text())
    clean_ap = float(summary["results"]["clean__clean"]["evaluation"]["AP"])
    rows = []
    for key, result in summary["results"].items():
        path = directory / f"{key}_val_predictions_coco.json.gz"
        predictions = load_coco(path)
        labels, scores = [], []
        retained_uncertainty = []
        for image_id in image_ids:
            image_rows = predictions.get(image_id, [])
            image_labels = label_candidates(gt[image_id], image_rows)
            labels.extend(not item.true_positive for item in image_labels)
            scores.extend(1.0 - float(row["score"]) for row in image_rows)
            retained_uncertainty.extend(
                1.0 - float(row["score"])
                for row in image_rows
                if float(row["score"]) >= float(summary["fixed_threshold"])
            )
        ranking = binary_ranking_metrics(labels, scores)
        fixed = result["evaluation"]
        rows.append({
            "dataset": summary["dataset"], "model": summary["model"],
            "corruption": key, "family": result["config"]["family"],
            "mean_retained_uncertainty": float(np.mean(retained_uncertainty)) if retained_uncertainty else None,
            "fp_AUROC": ranking["AUROC"], "fp_AUPRC": ranking["AUPRC"],
            "AP": fixed["AP"], "AP75": fixed["AP75"],
            "AP_loss_from_clean": clean_ap - float(fixed["AP"]),
            "recall": fixed["fixed_operating"]["overall"]["recall"],
            "fp_per_image": fixed["fixed_operating"]["false_positives_per_image"],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path("/Users/canberk/Desktop/LogXY"))
    parser.add_argument("--output", type=Path, required=True)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16A.14 corruption evaluation requires online W&B")
    root = args.artifact_root
    rgb_cal = root / "outputs/subsets/forestpersons_val_600_seed20261010_manifest.json"
    thermal_root = root / "data/forestpersons_ir/pilot_400_100_600_20261110"
    thermal_manifest = thermal_root / "manifests/val.json"
    rgb_samples = load_samples(root / "data", rgb_cal); thermal_samples = load_samples(thermal_root, thermal_manifest)
    rgb_gt, rgb_ids = gt_maps(rgb_samples); thermal_gt, thermal_ids = gt_maps(thermal_samples)
    base = root / "outputs/phase16a12_environmental_robustness_20261203"
    specs = [
        (base / "rgb_frozen_mvr_v2", rgb_gt, rgb_ids),
        (base / "rgb_yolo11s", rgb_gt, rgb_ids),
        (base / "thermal_frozen_mvr_v2", thermal_gt, thermal_ids),
        (base / "thermal_yolo11s_canonical", thermal_gt, thermal_ids),
    ]
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        replace(tracking, run_name=tracking.run_name or "phase16a14_corruption_uncertainty", group=tracking.group or "phase16a14_uncertainty_estimation", tags=(*tracking.tags, "phase16a14", "corruption"), phase="phase16a14_uncertainty_estimation"),
        config={"phase": "16A.14", "source": "saved Phase16A.12 predictions", "method": "confidence uncertainty", "holdout_used": False},
        job_type="evaluation",
    )
    try:
        rows = [row for directory, gt, ids in specs for row in evaluate_directory(directory, gt, ids)]
        columns = ["dataset", "model", "corruption", "family", "mean_retained_uncertainty", "fp_AUROC", "fp_AUPRC", "AP", "AP75", "AP_loss_from_clean", "recall", "fp_per_image"]
        table_rows = [[row[column] for column in columns] for row in rows]
        table = tracker.log_table("clean_vs_corrupted_uncertainty", columns=columns, rows=table_rows)
        if table is not None:
            tracker.log_native_bar("corruption_uncertainty", table, label="corruption", value="mean_retained_uncertainty", title="Clean versus corrupted confidence uncertainty")
            tracker.log_native_bar("corruption_ap_loss", table, label="corruption", value="AP_loss_from_clean", title="AP loss under corruption")
        finite = [row for row in rows if row["mean_retained_uncertainty"] is not None]
        correlation = float(np.corrcoef([row["mean_retained_uncertainty"] for row in finite], [row["AP_loss_from_clean"] for row in finite])[0, 1])
        tracker.update_summary({"conditions": len(rows), "uncertainty_ap_loss_pearson": correlation})
        payload = {"phase": "16A.14", "wandb_run_id": tracker.run_id, "wandb_url": tracker.run_url, "uncertainty_ap_loss_pearson": correlation, "rows": rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
