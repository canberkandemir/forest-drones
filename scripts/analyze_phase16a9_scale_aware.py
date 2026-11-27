#!/usr/bin/env python3
"""Compare Phase 16A.9 saved POP predictions by historical size group."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from analyze_phase16a5_domain_adaptation import (
    analyze,
    flatten_rows,
    load_ground_truth,
    load_predictions,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)


def parse_model(value: str) -> tuple[str, Path, float]:
    try:
        label, prediction_path, threshold = value.split("=", 2)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "model must be LABEL=PREDICTIONS=THRESHOLD"
        ) from exc
    path = Path(prediction_path)
    if not label or not path.is_file():
        raise argparse.ArgumentTypeError(f"invalid model specification: {value}")
    return label, path, float(threshold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--model", type=parse_model, action="append", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16A.9 analysis requires online W&B")

    ground_truth, names = load_ground_truth(args.annotations)
    result = {
        "protocol": {
            "dataset": "Song et al. POP official test900 (historically exposed)",
            "image_ids": len(names),
            "matching_iou": 0.50,
            "size_groups": "maximum GT box side: <32, 32-64, >=64 pixels",
            "candidate_stage": "saved post-NMS=0.50, top-300, confidence>=0.001",
            "visibility_metrics": "unavailable: POP has no compatible visibility labels",
        },
        "models": {
            label: analyze(ground_truth, load_predictions(path), threshold)
            for label, path, threshold in args.model
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = flatten_rows(result)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "phase": "16A.9",
            "analysis": "saved_post_nms_size_stratification",
            "annotations": str(args.annotations.resolve()),
            "models": [label for label, _, _ in args.model],
            "threshold_source": "POP calibration200 only",
        },
        job_type="analysis",
    )
    try:
        tracker.update_summary(result["models"])
        result["wandb_run_id"] = tracker.run_id
        result["wandb_url"] = tracker.run_url
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        tracker.finish()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
