#!/usr/bin/env python3
"""Build the protocol-aware LogXY Phase 1 benchmark index.

This is an offline reporting utility. It does not initialize W&B, load model
weights, run inference, or alter experiment artifacts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from forestpersons.benchmarking import (
    UNAVAILABLE,
    build_registry_inventory,
    load_benchmark_records,
    load_experiment_registry,
    write_csv_rows,
)


METRIC_COLUMNS = (
    "AP",
    "AP50",
    "AP75",
    "AR100",
    "recall",
    "precision",
    "R20",
    "R40",
    "R70",
    "R100",
    "FP_per_image",
    "operating_threshold",
    "IoU75_coverage",
    "patch_AUROC",
    "patch_AP",
    "dice",
    "mask_IoU",
    "mIoU",
    "HD95",
    "latency_ms",
    "training_time_s",
    "trainable_parameters",
    "total_parameters",
    "model_size_MiB",
    "peak_memory_GiB",
    "spike_activity",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("docs/experiment_registry/experiments.csv"),
    )
    parser.add_argument(
        "--records",
        type=Path,
        default=Path("configs/phase1_benchmark_results_20261112.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/benchmarks"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry_rows = load_experiment_registry(args.registry)
    records = load_benchmark_records(args.records)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    inventory = build_registry_inventory(registry_rows)
    inventory_path = args.output_dir / "phase1_experiment_inventory_20261112.csv"
    write_csv_rows(inventory_path, inventory, list(inventory[0]))

    result_rows = [record.flat_dict(METRIC_COLUMNS) for record in records]
    results_path = args.output_dir / "phase1_verified_results_20261112.csv"
    write_csv_rows(results_path, result_rows, list(result_rows[0]))

    status_counts = Counter(row["status"] for row in registry_rows)
    execution_counts = Counter(row["execution_class"] for row in inventory)
    summary = {
        "registry_rows": len(registry_rows),
        "normalized_result_rows": len(records),
        "status_counts": dict(sorted(status_counts.items())),
        "execution_class_counts": dict(sorted(execution_counts.items())),
        "metric_columns": list(METRIC_COLUMNS),
        "missing_value_token": UNAVAILABLE,
        "source_registry": str(args.registry),
        "source_records": str(args.records),
        "outputs": [str(inventory_path), str(results_path)],
        "wandb_run_created": False,
    }
    summary_path = args.output_dir / "phase1_benchmark_summary_20261112.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
