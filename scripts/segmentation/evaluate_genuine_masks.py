#!/usr/bin/env python3
"""Evaluate saved class-ID segmentation masks against a validated manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.segmentation import (
    SegmentationMetricAccumulator,
    load_genuine_manifest,
    read_class_id_mask,
    records_for_split,
    validate_genuine_mask_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument(
        "--predictions-root",
        type=Path,
        required=True,
        help="Directory containing one <sample-id>.png class-ID mask per sample",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hd95-class-id", type=int)
    parser.add_argument("--median-latency-ms", type=float)
    parser.add_argument("--parameter-count", type=int)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    audit = validate_genuine_mask_dataset(args.dataset_root, args.manifest)
    manifest = load_genuine_manifest(args.manifest)
    records = records_for_split(manifest, args.split)
    class_ids = sorted(int(value) for value in manifest["classes"])
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "task": "genuine_semantic_segmentation_evaluation",
            "dataset": manifest.get("dataset"),
            "manifest": str(args.manifest),
            "split": args.split,
            "samples": len(records),
            "class_ids": class_ids,
            "ignore_index": manifest.get("ignore_index"),
            "prediction_format": "single_channel_class_id_png",
            "uploads_enabled": False,
        },
        job_type="evaluation",
    )
    try:
        accumulator = SegmentationMetricAccumulator(
            class_ids,
            ignore_index=manifest.get("ignore_index"),
            hd95_class_id=args.hd95_class_id,
        )
        for record in records:
            target = read_class_id_mask(args.dataset_root / record.mask)
            prediction_path = args.predictions_root / f"{record.sample_id}.png"
            if not prediction_path.is_file():
                raise FileNotFoundError(prediction_path)
            prediction = read_class_id_mask(prediction_path)
            accumulator.update(prediction, target)
        metrics = accumulator.compute()
        if args.median_latency_ms is not None:
            metrics["median_inference_latency_ms"] = args.median_latency_ms
        if args.parameter_count is not None:
            metrics["parameter_count"] = args.parameter_count
        result = {
            "protocol": "logxy_genuine_segmentation_v1",
            "audit": audit,
            "split": args.split,
            "metrics": metrics,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        tracker.log({"evaluation": metrics})
        tracker.update_summary({"evaluation": metrics})
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
