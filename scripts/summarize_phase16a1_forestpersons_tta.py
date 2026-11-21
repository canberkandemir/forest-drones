#!/usr/bin/env python3
"""Consolidate Phase 16A.1 summaries and add localization/agreement diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou, evaluate_image_matches, xywh_to_xyxy
from forestpersons.evaluation import annotations_to_eval_ground_truth


def samples(root: Path, manifest: Path) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_file = {item.file_name: item for item in dataset.samples}
    rows = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    return [by_file[str(row["file_name"])] for row in rows]


def load_coco(path: Path) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        result.setdefault(int(row["image_id"]), []).append(
            {"box": xywh_to_xyxy(row["bbox"]), "confidence": float(row["score"])}
        )
    return result


def localization(
    gt: dict[int, list[dict[str, Any]]], predictions: dict[int, list[dict[str, Any]]],
    image_ids: list[int], threshold: float,
) -> dict[str, Any]:
    ious: list[float] = []
    for image_id in image_ids:
        rows = [row for row in predictions.get(image_id, []) if row["confidence"] >= threshold]
        matches, _, _, _, _ = evaluate_image_matches(gt[image_id], rows, 0.50)
        ious.extend(float(match["iou"]) for match in matches)
    array = np.asarray(ious, dtype=np.float64)
    return {
        "matched_boxes": len(ious),
        "mean_iou": float(array.mean()) if len(array) else None,
        "median_iou": float(np.median(array)) if len(array) else None,
        "p25_iou": float(np.quantile(array, 0.25)) if len(array) else None,
        "p75_iou": float(np.quantile(array, 0.75)) if len(array) else None,
    }


def agreement(
    first: dict[str, list[dict[str, Any]]], second: dict[str, list[dict[str, Any]]],
    first_threshold: float, second_threshold: float,
) -> dict[str, Any]:
    total = matched = 0
    for image_id, rows in first.items():
        source = [row for row in rows if float(row["score"]) >= first_threshold]
        target = [row for row in second.get(image_id, []) if float(row["score"]) >= second_threshold]
        total += len(source)
        for row in source:
            if target and max(box_iou(row["box"], item["box"]) for item in target) >= 0.50:
                matched += 1
    return {"source_detections": total, "matched": matched, "fraction": matched / total if total else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-dir", action="append", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    eval_samples = samples(args.root, args.manifest)
    image_ids = [int(item.image_id) for item in eval_samples]
    gt = {
        int(item.image_id): [
            {
                "box": row.box, "visibility_level": row.visibility_level,
                "annotation_id": row.annotation_id,
            }
            for row in annotations_to_eval_ground_truth(int(item.image_id), item.annotations)
        ]
        for item in eval_samples
    }
    rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    for model_dir in args.model_dir:
        summary = json.loads((model_dir / "summary.json").read_text(encoding="utf-8"))
        model = str(summary["model"])
        provenance[model] = {
            "summary": str((model_dir / "summary.json").resolve()),
            "wandb_run_id": summary["wandb_run_id"],
            "wandb_url": summary["wandb_url"],
            "checkpoint": summary["evaluation_inference"]["checkpoint"],
            "checkpoint_sha256": summary["evaluation_inference"]["checkpoint_sha256"],
        }
        model_diagnostics = {"localization": {}}
        result_by_name = {row["configuration"]: row for row in summary["results"]}
        for row in summary["results"]:
            prediction_path = model_dir / f"{row['configuration']}_val600_predictions_coco.json"
            predictions = load_coco(prediction_path)
            local = localization(gt, predictions, image_ids, row["calibration_threshold"])
            model_diagnostics["localization"][row["configuration"]] = local
            flat = {
                key: value for key, value in row.items()
                if key not in {"size_recall", "sources"}
            }
            flat.update({
                "sources": "+".join(row["sources"]),
                "medium_recall": row["size_recall"]["medium"]["recall"],
                "large_recall": row["size_recall"]["large"]["recall"],
                "matched_median_iou": local["median_iou"],
                "matched_mean_iou": local["mean_iou"],
                "wandb_run_id": summary["wandb_run_id"],
            })
            rows.append(flat)
        raw = json.loads((model_dir / "val600_augmentation_predictions.json").read_text())
        thresholds = {
            "scale075_original": result_by_name["B_scale075"]["calibration_threshold"],
            "scale100_original": result_by_name["A_baseline"]["calibration_threshold"],
            "scale125_original": result_by_name["C_scale125"]["calibration_threshold"],
        }
        model_diagnostics["scale_agreement"] = {
            "scale100_to_scale075": agreement(
                raw["scale100_original"], raw["scale075_original"],
                thresholds["scale100_original"], thresholds["scale075_original"],
            ),
            "scale100_to_scale125": agreement(
                raw["scale100_original"], raw["scale125_original"],
                thresholds["scale100_original"], thresholds["scale125_original"],
            ),
        }
        diagnostics[model] = model_diagnostics
    output = {
        "phase": "16A.1", "experiment": "ForestPersons multi-scale and flip TTA",
        "evaluation_images": len(image_ids), "ground_truth": sum(map(len, gt.values())),
        "fp_budget": 0.425, "rows": rows, "diagnostics": diagnostics,
        "provenance": provenance,
        "limitations": [
            "calibration200 and val600 are image-disjoint but not verified scene-disjoint",
            "val600 contains only one COCO-small ground-truth object",
            "calibration-selected thresholds may transfer above the FP budget",
            "TTA views are deterministic transforms of one image, not independent evidence",
        ],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "json": str(args.output_json), "csv": str(args.output_csv)}, indent=2))


if __name__ == "__main__":
    main()
