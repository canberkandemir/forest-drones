#!/usr/bin/env python3
"""Offline per-GT localization diagnostics for the matched Smooth-L1/DFL pilot."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from forestpersons.detection import box_iou
from scripts.analyze_dinov3_mvr_frozen_vs_lora import load_ground_truth, load_predictions


def geometry(gt: list[float], pred: list[float]) -> dict[str, float]:
    gx1, gy1, gx2, gy2 = gt; px1, py1, px2, py2 = pred
    gw, gh = max(gx2 - gx1, 1e-9), max(gy2 - gy1, 1e-9)
    pw, ph = max(px2 - px1, 1e-9), max(py2 - py1, 1e-9)
    return {
        "width_ratio": pw / gw,
        "height_ratio": ph / gh,
        "area_ratio": pw * ph / (gw * gh),
        "center_x_error_width": abs((px1 + px2 - gx1 - gx2) / 2) / gw,
        "center_y_error_height": abs((py1 + py2 - gy1 - gy2) / 2) / gh,
        "left_error_width": abs(px1 - gx1) / gw,
        "right_error_width": abs(px2 - gx2) / gw,
        "top_error_height": abs(py1 - gy1) / gh,
        "bottom_error_height": abs(py2 - gy2) / gh,
    }


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {key: 0.0 for key in ("mean", "p25", "p50", "p75", "p90")}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p25": float(np.quantile(array, 0.25)),
        "p50": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
    }


def summarize(rows: list[dict], model: str) -> dict:
    output = {}
    for visibility in ("all", 20, 40, 70, 100):
        subset = rows if visibility == "all" else [r for r in rows if r["visibility"] == visibility]
        prefix = f"{model}_"
        output[str(visibility)] = {
            "ground_truth": len(subset),
            "iou_mean": float(np.mean([r[prefix + "iou"] for r in subset])),
            "iou_ge_050": sum(r[prefix + "iou"] >= 0.50 for r in subset),
            "iou_ge_075": sum(r[prefix + "iou"] >= 0.75 for r in subset),
            "width_ratio": quantiles([r[prefix + "width_ratio"] for r in subset]),
            "height_ratio": quantiles([r[prefix + "height_ratio"] for r in subset]),
            "area_ratio": quantiles([r[prefix + "area_ratio"] for r in subset]),
            "side_distance_errors": {
                side: quantiles([r[prefix + side] for r in subset])
                for side in (
                    "left_error_width", "right_error_width",
                    "top_error_height", "bottom_error_height",
                )
            },
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--smooth-predictions", type=Path, required=True)
    parser.add_argument("--dfl-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    ground_truth, manifest = load_ground_truth(args.annotations, args.manifest)
    image_ids = sorted(manifest)
    predictions = {}
    for name, path in (("smooth", args.smooth_predictions), ("dfl", args.dfl_predictions)):
        predictions[name], _ = load_predictions(path, set(image_ids))
    rows = []
    for image_id in image_ids:
        for gt in ground_truth.get(image_id, []):
            row = {
                "image_id": image_id,
                "annotation_id": gt["annotation_id"],
                "visibility": gt["visibility_level"],
                "gt_width": gt["width"], "gt_height": gt["height"], "gt_area": gt["area"],
            }
            for name in ("smooth", "dfl"):
                candidate = max(
                    predictions[name].get(image_id, []),
                    key=lambda item: box_iou(gt["box"], item["box"]),
                    default=None,
                )
                if candidate is None:
                    row[f"{name}_iou"] = 0.0
                    row[f"{name}_score"] = 0.0
                    values = geometry(gt["box"], gt["box"])
                    values.update({key: 1e6 for key in values})
                else:
                    row[f"{name}_iou"] = float(box_iou(gt["box"], candidate["box"]))
                    row[f"{name}_score"] = float(candidate["score"])
                    values = geometry(gt["box"], candidate["box"])
                for key, value in values.items():
                    row[f"{name}_{key}"] = value
            rows.append(row)
    with (args.output_dir / "per_gt_localization.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {
        "scope": {"images": len(image_ids), "ground_truth": len(rows)},
        "smooth": summarize(rows, "smooth"),
        "dfl": summarize(rows, "dfl"),
    }
    (args.output_dir / "localization_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
