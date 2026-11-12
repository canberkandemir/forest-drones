#!/usr/bin/env python3
"""Offline MVR-FCOS localization and regression-gradient audit.

Uses the saved per-GT val600 diagnostics. It does not load a detector, perform
inference, or modify checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F


IOU_BINS = ("lt_010", "010_025", "025_050", "050_075", "ge_075")


def iou_bin(value: float) -> str:
    if value < 0.10:
        return "lt_010"
    if value < 0.25:
        return "010_025"
    if value < 0.50:
        return "025_050"
    if value < 0.75:
        return "050_075"
    return "ge_075"


def localization_error_type(row: dict[str, str], prefix: str = "frozen_mvr") -> str:
    """Classify meaningful IoU<.50 candidates using predeclared geometry rules."""

    iou = float(row[f"{prefix}_best_iou"])
    if iou < 0.10:
        return "no_meaningful_overlap"
    if iou >= 0.50:
        return "not_a_localization_failure"
    center_bad = float(row[f"{prefix}_center_error_gt_diagonal"]) > 0.15
    width_ratio = float(row[f"{prefix}_width_ratio"])
    height_ratio = float(row[f"{prefix}_height_ratio"])
    scale_bad = not (0.75 <= width_ratio <= 1.33 and 0.75 <= height_ratio <= 1.33)
    if center_bad and scale_bad:
        return "mixed_center_and_scale"
    if center_bad:
        return "center_dominant"
    if scale_bad:
        return "scale_dominant"
    return "uncertain_geometry"


def smooth_l1_log_distance_gradient(target: float, ratio: float) -> dict[str, float]:
    """Return the active FCOS scalar loss and gradient for one distance."""

    predicted = max(float(target) * float(ratio), 1e-6)
    raw = torch.tensor(math.log(math.expm1(predicted)), dtype=torch.float64, requires_grad=True)
    decoded = F.softplus(raw)
    target_tensor = torch.tensor(float(target), dtype=torch.float64)
    loss = F.smooth_l1_loss(
        torch.log1p(decoded), torch.log1p(target_tensor), beta=0.25
    )
    loss.backward()
    return {
        "target_distance_stride_units": float(target),
        "prediction_target_ratio": float(ratio),
        "predicted_distance_stride_units": predicted,
        "loss": float(loss.detach()),
        "absolute_gradient_wrt_raw": abs(float(raw.grad)),
    }


def summarize_group(rows: list[dict[str, str]], prefix: str) -> dict[str, Any]:
    ious = [float(row[f"{prefix}_best_iou"]) for row in rows]
    bins = Counter(iou_bin(value) for value in ious)
    return {
        "ground_truth": len(rows),
        "mean_best_iou": sum(ious) / len(ious) if ious else 0.0,
        "iou_ge_050": sum(value >= 0.50 for value in ious),
        "iou_ge_075": sum(value >= 0.75 for value in ious),
        "iou_bins": {name: bins[name] for name in IOU_BINS},
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-gt-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-prefix", default="frozen_mvr")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    with args.per_gt_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    prefix = args.model_prefix
    groups: dict[str, dict[str, Any]] = {"all": summarize_group(rows, prefix)}
    for key in ("visibility", "project_size"):
        values: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            values[row[key]].append(row)
        groups[key] = {
            value: summarize_group(group_rows, prefix)
            for value, group_rows in sorted(values.items())
        }

    error_counts = Counter(localization_error_type(row, prefix) for row in rows)
    error_rows = [
        {
            "image_id": row["image_id"],
            "annotation_id": row["annotation_id"],
            "visibility": row["visibility"],
            "project_size": row["project_size"],
            "best_iou": row[f"{prefix}_best_iou"],
            "center_error_gt_diagonal": row[f"{prefix}_center_error_gt_diagonal"],
            "width_ratio": row[f"{prefix}_width_ratio"],
            "height_ratio": row[f"{prefix}_height_ratio"],
            "area_ratio": row[f"{prefix}_area_ratio"],
            "error_type": localization_error_type(row, prefix),
        }
        for row in rows
    ]
    write_csv(args.output_dir / "per_gt_regression_diagnostics.csv", error_rows)

    gradient_rows = [
        smooth_l1_log_distance_gradient(distance, ratio)
        for ratio in (0.75, 1.25)
        for distance in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    ]
    write_csv(args.output_dir / "smooth_l1_gradient_by_distance.csv", gradient_rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    visibility_order = ("20", "40", "70", "100")
    x = range(len(visibility_order))
    axes[0].bar(
        [index - 0.18 for index in x],
        [groups["visibility"][value]["iou_ge_050"] / groups["visibility"][value]["ground_truth"] for value in visibility_order],
        width=0.36,
        label="IoU >= 0.50",
    )
    axes[0].bar(
        [index + 0.18 for index in x],
        [groups["visibility"][value]["iou_ge_075"] / groups["visibility"][value]["ground_truth"] for value in visibility_order],
        width=0.36,
        label="IoU >= 0.75",
    )
    axes[0].set_xticks(list(x), visibility_order)
    axes[0].set_xlabel("Visibility (%)")
    axes[0].set_ylabel("GT fraction")
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    for ratio in (0.75, 1.25):
        selected = [row for row in gradient_rows if row["prediction_target_ratio"] == ratio]
        axes[1].plot(
            [row["target_distance_stride_units"] for row in selected],
            [row["absolute_gradient_wrt_raw"] for row in selected],
            marker="o",
            label=f"prediction/target={ratio}",
        )
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Target L/T/R/B distance (stride units)")
    axes[1].set_ylabel("|gradient wrt raw box output|")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "localization_and_gradient_audit.png", dpi=160)
    plt.close(fig)

    summary = {
        "source": str(args.per_gt_csv.resolve()),
        "model_prefix": prefix,
        "groups": groups,
        "error_type_counts": dict(error_counts),
        "error_rule": {
            "scope": "saved best candidate; post-top-300 and post-NMS",
            "meaningful_overlap": "IoU >= 0.10",
            "localization_failure": "0.10 <= IoU < 0.50",
            "center_bad": "center error / GT diagonal > 0.15",
            "scale_bad": "width or height ratio outside [0.75, 1.33]",
        },
        "gradient_scope": (
            "Synthetic scalar analysis of the exact SmoothL1(log1p(softplus(raw)), "
            "log1p(target)), beta=0.25 objective; not an empirical training gradient distribution."
        ),
        "gradient_rows": gradient_rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "error_type_counts": dict(error_counts)}))


if __name__ == "__main__":
    main()
