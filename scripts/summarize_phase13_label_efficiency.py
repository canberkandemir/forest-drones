#!/usr/bin/env python3
"""Assemble the verified, intentionally partial Phase 13 benchmark matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


METRICS = (
    "AP",
    "AP50",
    "AP75",
    "AR100",
    "precision",
    "recall",
    "R20",
    "R40",
    "R70",
    "R100",
    "false_positives_per_image",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def portable_artifact_path(value: str | Path) -> str:
    """Remove machine-specific prefixes while retaining artifact provenance."""

    path = Path(value)
    for anchor in ("outputs", "models"):
        if anchor in path.parts:
            index = path.parts.index(anchor)
            return str(Path("$LOGXY_ARTIFACT_ROOT", *path.parts[index:]))
    return path.name


def normalized_row(row: dict[str, Any]) -> dict[str, Any]:
    missing = [name for name in METRICS if name not in row]
    if missing:
        raise ValueError(f"Phase 13 result is missing metrics: {missing}")
    return {
        "model_family": str(row["model_family"]),
        "training_images": int(row["training_images"]),
        **{name: float(row[name]) for name in METRICS},
        "confidence_threshold": float(row["confidence_threshold"]),
        "calibration_fp_per_image": float(row["calibration_fp_per_image"]),
        "training_epochs": int(row.get("training_epochs", 0)),
        "training_seconds": float(row.get("training_seconds", 0.0)),
        "peak_mps_bytes": int(row.get("peak_mps_bytes", 0)),
        "trainable_parameters": int(row.get("trainable_parameters", 0)),
        "wandb_run_id": row.get("wandb_run_id"),
        "wandb_run_url": row.get("wandb_run_url"),
        "training_wandb_run_id": row.get("training_wandb_run_id"),
        "training_wandb_run_url": row.get("training_wandb_run_url"),
        "checkpoint": portable_artifact_path(row["checkpoint"]),
    }


def yolo_row(metrics_path: Path, training_path: Path) -> dict[str, Any]:
    metrics = dict(read_json(metrics_path))
    training = dict(read_json(training_path))
    if int(metrics["training_images"]) != int(training["training_images"]):
        raise ValueError("YOLO evaluation and training summaries use different budgets")
    metrics.update(
        {
            "training_epochs": training["epochs"],
            "training_seconds": training["training_seconds"],
            "peak_mps_bytes": training.get("peak_mps_bytes", 0),
            "trainable_parameters": training.get("trainable_parameters", 0),
            "training_wandb_run_id": training.get("wandb_run_id"),
            "training_wandb_run_url": training.get("wandb_run_url"),
        }
    )
    return metrics


def parse_pair(value: str) -> tuple[Path, Path]:
    try:
        metrics, training = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected METRICS_JSON=TRAINING_JSON") from error
    return Path(metrics), Path(training)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-summary", type=Path, required=True)
    parser.add_argument("--lora-metrics", type=Path, action="append", default=[])
    parser.add_argument("--yolo-arm", type=parse_pair, action="append", default=[])
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    rows = [normalized_row(row) for row in read_json(args.frozen_summary)]
    rows.extend(normalized_row(read_json(path)) for path in args.lora_metrics)
    rows.extend(normalized_row(yolo_row(*pair)) for pair in args.yolo_arm)
    keys = [(row["model_family"], row["training_images"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate model-family/budget result in Phase 13 matrix")
    rows.sort(key=lambda row: (row["model_family"], row["training_images"]))

    payload = {
        "phase": 13,
        "status": "completed_bounded_single_seed_partial_matrix",
        "protocol": {
            "calibration": "calibration200; maximum recall with FP/image <= 0.425",
            "evaluation": "val600; no threshold or checkpoint selection",
            "seed": 20261012,
            "schedule": "20 fixed epochs; final-epoch checkpoints",
            "statistical_scope": "single-seed exploratory",
        },
        "coverage": {
            "frozen_budgets": [100, 400, 1000, 3000, 5000],
            "lora_budgets": [100],
            "yolo_budgets": [100, 1000],
            "unexecuted_cells": {
                "lora": [400, 1000, 3000, 5000],
                "yolo": [400, 3000, 5000],
            },
        },
        "results": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "output": str(args.output_json)}, indent=2))


if __name__ == "__main__":
    main()
