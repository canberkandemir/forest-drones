#!/usr/bin/env python3
"""Prepare leakage-audited Phase 8B quality-predictor candidate subsets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any


FORBIDDEN = {"055", "076", "084", "052", "056", "073", "077"}
MONITOR = {"059", "069"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sequence(file_name: str) -> str:
    return Path(file_name).parts[0].split("_", 1)[0]


def choose_evenly(rows: list[dict[str, Any]], sequences: set[str], total: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(rows, key=lambda item: (sequence(item["file_name"]), item["file_name"])):
        if sequence(row["file_name"]) in sequences:
            grouped[sequence(row["file_name"])].append(row)
    keys = sorted(grouped)
    selected: list[dict[str, Any]] = []
    cursor = 0
    while len(selected) < total:
        key = keys[cursor % len(keys)]
        offset = cursor // len(keys)
        if offset < len(grouped[key]):
            selected.append(grouped[key][offset])
        cursor += 1
        if cursor > total * len(keys) * 4:
            raise RuntimeError("Insufficient images for balanced selection")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--train1000-manifest", type=Path, required=True)
    parser.add_argument("--train3000-manifest", type=Path, required=True)
    parser.add_argument("--model-label", choices=("train1000_frozen", "train3000_lora"), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--fit-images", type=int, default=480)
    parser.add_argument("--monitor-images", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_root}")

    manifest1000 = json.loads(args.train1000_manifest.read_text(encoding="utf-8"))
    manifest3000 = json.loads(args.train3000_manifest.read_text(encoding="utf-8"))
    rows3000 = manifest3000["images"]
    train1000_ids = {int(row["image_id"]) for row in manifest1000["images"]}
    if args.model_label == "train1000_frozen":
        eligible = [row for row in rows3000 if int(row["image_id"]) not in train1000_ids]
        detector_in_sample = False
    else:
        eligible = list(rows3000)
        detector_in_sample = True
    observed = {sequence(row["file_name"]) for row in eligible}
    if observed & FORBIDDEN:
        raise ValueError(f"Forbidden development/test sequence in eligible rows: {sorted(observed & FORBIDDEN)}")
    fit_sequences = observed - MONITOR
    monitor_sequences = observed & MONITOR
    fit = choose_evenly(eligible, fit_sequences, args.fit_images)
    monitor = choose_evenly(eligible, monitor_sequences, args.monitor_images)
    fit_ids = {int(row["image_id"]) for row in fit}
    monitor_ids = {int(row["image_id"]) for row in monitor}
    if fit_ids & monitor_ids:
        raise ValueError("Fit and monitor image overlap")
    if {sequence(row["file_name"]) for row in fit} & {sequence(row["file_name"]) for row in monitor}:
        raise ValueError("Fit and monitor sequence overlap")

    coco = json.loads((args.source_root / "annotations" / "train.json").read_text(encoding="utf-8"))
    selected_ids = fit_ids | monitor_ids
    images = [row for row in coco["images"] if int(row["id"]) in selected_ids]
    annotations = [row for row in coco["annotations"] if int(row["image_id"]) in selected_ids]
    if len(images) != len(selected_ids):
        raise ValueError("Selected image IDs are missing from source annotation")

    args.output_root.mkdir(parents=True)
    (args.output_root / "annotations").mkdir()
    os.symlink(args.source_root / "images", args.output_root / "images", target_is_directory=True)
    candidate_coco = {"images": images, "annotations": annotations, "categories": coco["categories"]}
    (args.output_root / "annotations" / "calibration.json").write_text(
        json.dumps(candidate_coco, indent=2) + "\n", encoding="utf-8",
    )
    split = {
        "protocol": "phase8b_thermal_quality_prediction_v1_20261117",
        "model_label": args.model_label,
        "seed": args.seed,
        "detector_outputs_in_sample": detector_in_sample,
        "fit": {"image_ids": sorted(fit_ids), "sequences": sorted({sequence(row["file_name"]) for row in fit})},
        "monitor": {"image_ids": sorted(monitor_ids), "sequences": sorted({sequence(row["file_name"]) for row in monitor})},
        "forbidden_sequences": sorted(FORBIDDEN),
        "source_manifest_sha256": digest(args.train3000_manifest),
        "train1000_manifest_sha256": digest(args.train1000_manifest),
    }
    (args.output_root / "quality_split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    audit = {
        "status": "validated",
        "revision": "19ae63eadbaabf83e72ac499be3f9fb554f287a1",
        "selection": {
            "calibration": {"count": len(images), "sequences": sorted(observed)},
        },
        "phase8b": {
            "model_label": args.model_label,
            "fit_images": len(fit_ids),
            "monitor_images": len(monitor_ids),
            "detector_outputs_in_sample": detector_in_sample,
            "locked_test_accessed": False,
        },
    }
    (args.output_root / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_root": str(args.output_root.resolve()),
        "images": len(images), "annotations": len(annotations),
        "fit_images": len(fit_ids), "monitor_images": len(monitor_ids),
        "fit_sequences": split["fit"]["sequences"], "monitor_sequences": split["monitor"]["sequences"],
        "detector_outputs_in_sample": detector_in_sample,
        "quality_split_sha256": digest(args.output_root / "quality_split.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
