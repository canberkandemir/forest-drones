#!/usr/bin/env python3
"""Prepare one ForestPersonsIR thermal subset for Ultralytics YOLO training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from forestpersons import ForestPersonsDataset
from scripts.prepare_yolo_forestpersons import load_manifest_files, write_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    train_files = load_manifest_files(args.training_manifest)
    calibration_files = load_manifest_files(args.calibration_manifest)
    if set(train_files) & set(calibration_files):
        raise ValueError("Training and calibration manifests overlap")

    args.output_dir.mkdir(parents=True)
    writer_args = SimpleNamespace(output_dir=args.output_dir, copy_images=False)
    summary = {
        "train": write_split(
            writer_args,
            "train",
            ForestPersonsDataset(args.training_root, split="train"),
            train_files,
        ),
        "val": write_split(
            writer_args,
            "val",
            ForestPersonsDataset(args.calibration_root, split="calibration"),
            calibration_files,
        ),
        "overlap_images": 0,
        "class_mapping": {"0": "person"},
        "copy_images": False,
        "training_manifest": str(args.training_manifest.resolve()),
        "calibration_manifest": str(args.calibration_manifest.resolve()),
        "thermal_channel_policy": "source files are verified equal-channel RGB containers",
    }
    yaml_path = args.output_dir / "forestpersons_ir_thermal_yolo.yaml"
    yaml_path.write_text(
        f"path: {args.output_dir.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n",
        encoding="utf-8",
    )
    summary["yaml"] = str(yaml_path.resolve())
    (args.output_dir / "conversion_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
