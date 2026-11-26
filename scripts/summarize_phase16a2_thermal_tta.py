#!/usr/bin/env python3
"""Consolidate Phase 16A.2 thermal TTA summaries without model inference."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from forestpersons.evaluation import annotations_to_eval_ground_truth
from scripts.run_phase16a1_forestpersons_tta import matched_annotations, prediction_maps
from scripts.run_phase16a2_thermal_tta import collect_thermal_samples
from scripts.summarize_phase16a1_forestpersons_tta import agreement, load_coco, localization


def flatten_development(summary: dict[str, Any], model_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    result_by_name = {row["configuration"]: row for row in summary["results"]}
    raw = json.loads((model_dir / "val600_augmentation_predictions.json").read_text())
    thresholds = {
        "scale075_original": result_by_name["B_scale075"]["calibration_threshold"],
        "scale100_original": result_by_name["A_baseline"]["calibration_threshold"],
        "scale125_original": result_by_name["C_scale125"]["calibration_threshold"],
    }
    diagnostics = {
        "scale_agreement": {
            "scale100_to_scale075": agreement(
                raw["scale100_original"], raw["scale075_original"],
                thresholds["scale100_original"], thresholds["scale075_original"],
            ),
            "scale100_to_scale125": agreement(
                raw["scale100_original"], raw["scale125_original"],
                thresholds["scale100_original"], thresholds["scale125_original"],
            ),
        }
    }
    for row in summary["results"]:
        flat = {key: value for key, value in row.items() if key not in {"size_recall", "sources"}}
        flat.update({
            "split": "val600",
            "sources": "+".join(row["sources"]),
            "small_recall": row["size_recall"]["small"]["recall"],
            "medium_recall": row["size_recall"]["medium"]["recall"],
            "large_recall": row["size_recall"]["large"]["recall"],
            "wandb_run_id": summary["wandb_run_id"],
        })
        rows.append(flat)
    return rows, diagnostics


def flatten_test(test: dict[str, Any], wandb_run_id: str) -> list[dict[str, Any]]:
    rows = []
    for row in test["results"]:
        flat = {key: value for key, value in row.items() if key not in {"size_recall", "diagnostics"}}
        flat.update({
            "split": "test1376_historically_examined",
            "sources": "locked_baseline_or_calibration_selected",
            "small_recall": row["size_recall"]["small"]["recall"],
            "medium_recall": row["size_recall"]["medium"]["recall"],
            "large_recall": row["size_recall"]["large"]["recall"],
            "wandb_run_id": wandb_run_id,
        })
        rows.append(flat)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-root", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--model-dir", action="append", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    samples = collect_thermal_samples(args.development_root, args.evaluation_manifest)
    image_ids = [int(item.image_id) for item in samples]
    gt = {
        int(item.image_id): [
            {"box": row.box, "visibility_level": row.visibility_level, "annotation_id": row.annotation_id}
            for row in annotations_to_eval_ground_truth(int(item.image_id), item.annotations)
        ]
        for item in samples
    }
    rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    for model_dir in args.model_dir:
        summary = json.loads((model_dir / "summary.json").read_text())
        test = json.loads((model_dir / "test1376_summary.json").read_text())
        model = str(summary["model"])
        development_rows, model_diagnostics = flatten_development(summary, model_dir)
        for row in development_rows:
            prediction_path = model_dir / f"{row['configuration']}_val600_predictions_coco.json"
            local = localization(gt, load_coco(prediction_path), image_ids, row["calibration_threshold"])
            row["matched_median_iou"] = local["median_iou"]
            row["matched_mean_iou"] = local["mean_iou"]
        rows.extend(development_rows)
        rows.extend(flatten_test(test, summary["wandb_run_id"]))
        model_diagnostics["test1376"] = {
            row["configuration"]: row["diagnostics"] for row in test["results"]
        }
        diagnostics[model] = model_diagnostics
        provenance[model] = {
            "summary": str((model_dir / "summary.json").resolve()),
            "test_summary": str((model_dir / "test1376_summary.json").resolve()),
            "wandb_run_id": summary["wandb_run_id"],
            "wandb_url": summary["wandb_url"],
            "checkpoint": summary["evaluation_inference"]["checkpoint"],
            "checkpoint_sha256": summary["evaluation_inference"]["checkpoint_sha256"],
            "final_configuration": test["final_configuration"],
        }

    output = {
        "phase": "16A.2",
        "experiment": "ForestPersonsIR thermal multi-scale and flip TTA",
        "development_images": len(image_ids),
        "development_ground_truth": sum(map(len, gt.values())),
        "fp_budget": 0.425,
        "rows": rows,
        "diagnostics": diagnostics,
        "provenance": provenance,
        "limitations": [
            "val600 and test1376 have both been historically examined",
            "test1376 is sequence-disjoint from development but is not pristine researcher-unseen evidence",
            "calibration-selected thresholds may transfer above the 0.425 FP/image target",
            "YOLO11s is RGB-train5000 zero-shot rather than a thermal-trained baseline",
            "TTA views are deterministic transforms of one image, not temporal or multi-view evidence",
        ],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    excluded = {"peak_mps_driver_bytes"}
    scalar_rows = [{key: value for key, value in row.items() if key not in excluded} for row in rows]
    fieldnames: list[str] = []
    for row in scalar_rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(scalar_rows)
    print(json.dumps({"rows": len(rows), "json": str(args.output_json), "csv": str(args.output_csv)}, indent=2))


if __name__ == "__main__":
    main()
