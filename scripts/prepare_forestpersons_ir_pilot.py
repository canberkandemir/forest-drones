#!/usr/bin/env python3
"""Download and validate only the bounded ForestPersonsIR thermal pilot."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from forestpersons.forestpersons_ir import (
    clean_coco_subset,
    deterministic_sample,
    duplicate_digest_groups,
    local_image_name,
    repository_image_path,
    sequence_name,
    sha256_file,
)


REPOSITORY = "etri/ForestPersonsIR"
REVISION = "19ae63eadbaabf83e72ac499be3f9fb554f287a1"
TRAIN_SEQUENCE = "060_FPV_Person_summer_forest"
CALIBRATION_SEQUENCE = "056_FPV_Person_summer_forest"
VALIDATION_SEQUENCES = (
    "052_FPV_Person_summer_forest",
    "073_FPV_Person_summer_forest",
    "077_FPV_Person_summer_forest",
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def available_thermal_rows(
    source: dict[str, Any], available: set[str], sequence: str,
) -> list[dict[str, Any]]:
    return [
        image for image in source["images"]
        if image.get("camera") is None
        and repository_image_path(image["file_name"]) in available
        and sequence_name(image["file_name"]) == sequence
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_root}")

    annotation_root = args.official_root / "annotations"
    train_source = load_json(annotation_root / "train.json")
    val_source = load_json(annotation_root / "val.json")
    info = HfApi().dataset_info(REPOSITORY, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise RuntimeError(f"Unexpected repository revision: {info.sha}")
    available_sizes = {item.rfilename: int(item.size or 0) for item in info.siblings}
    available = set(available_sizes)

    train_rows = available_thermal_rows(train_source, available, TRAIN_SEQUENCE)
    calibration_rows = deterministic_sample(
        available_thermal_rows(train_source, available, CALIBRATION_SEQUENCE), 100, args.seed + 1
    )
    validation_rows = []
    for offset, sequence in enumerate(VALIDATION_SEQUENCES):
        validation_rows.extend(deterministic_sample(
            available_thermal_rows(val_source, available, sequence), 200, args.seed + 100 + offset
        ))
    if len(train_rows) != 400:
        raise ValueError(f"Expected exactly 400 available rows in {TRAIN_SEQUENCE}, got {len(train_rows)}")

    selections = {
        "train": (train_source, train_rows),
        "calibration": (train_source, calibration_rows),
        "val": (val_source, validation_rows),
    }
    sequence_sets = {
        split: {sequence_name(row["file_name"]) for row in rows}
        for split, (_source, rows) in selections.items()
    }
    if any(sequence_sets[a] & sequence_sets[b] for a, b in (("train", "calibration"), ("train", "val"), ("calibration", "val"))):
        raise ValueError(f"Sequence leakage detected: {sequence_sets}")

    remote_paths = [
        repository_image_path(row["file_name"])
        for _split, (_source, rows) in selections.items() for row in rows
    ]
    if len(remote_paths) != len(set(remote_paths)):
        raise ValueError("Selected image paths overlap across splits")
    expected_bytes = sum(available_sizes[path] for path in remote_paths)
    args.output_root.mkdir(parents=True)

    def download(remote_path: str) -> Path:
        cached = Path(hf_hub_download(
            REPOSITORY, remote_path, repo_type="dataset", revision=REVISION,
        ))
        destination = args.output_root / "images" / local_image_name(remote_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        shutil.copy2(cached, destination)
        return destination

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        downloaded = list(executor.map(download, remote_paths))
    if sum(path.stat().st_size for path in downloaded) != expected_bytes:
        raise RuntimeError("Downloaded byte count differs from repository metadata")

    split_audits = {}
    for split, (source, rows) in selections.items():
        clean, audit = clean_coco_subset(source, rows, split)
        write_json(args.output_root / "annotations" / f"{split}.json", clean)
        write_json(args.output_root / "manifests" / f"{split}.json", {
            "dataset": REPOSITORY,
            "revision": REVISION,
            "split": split,
            "seed": args.seed,
            "sequences": sorted(sequence_sets[split]),
            "images": [
                {"image_id": image["id"], "file_name": image["file_name"]}
                for image in clean["images"]
            ],
        })
        split_audits[split] = audit

    modes = Counter(); dimensions = Counter(); extrema = []
    unequal_channels = unreadable = 0
    out_of_bounds = []
    clean_by_split = {
        split: load_json(args.output_root / "annotations" / f"{split}.json")
        for split in selections
    }
    for split, clean in clean_by_split.items():
        image_by_id = {image["id"]: image for image in clean["images"]}
        for image in clean["images"]:
            path = args.output_root / "images" / image["file_name"]
            try:
                with Image.open(path) as opened:
                    opened.load(); modes[opened.mode] += 1
                    dimensions[f"{opened.width}x{opened.height}"] += 1
                    array = np.asarray(opened)
            except Exception:
                unreadable += 1; continue
            if array.ndim == 3:
                unequal_channels += int(not np.array_equal(array[..., 0], array[..., 1]) or not np.array_equal(array[..., 0], array[..., 2]))
                intensity = array[..., 0]
            else:
                intensity = array
            extrema.append((int(intensity.min()), int(intensity.max())))
        for annotation in clean["annotations"]:
            image = image_by_id[annotation["image_id"]]
            x, y, width, height = map(float, annotation["bbox"])
            if x < 0 or y < 0 or x + width > float(image["width"]) or y + height > float(image["height"]):
                out_of_bounds.append({"split": split, "annotation_id": annotation["id"], "bbox": annotation["bbox"]})

    duplicate_groups = duplicate_digest_groups(downloaded)
    if unreadable or unequal_channels or out_of_bounds or duplicate_groups:
        raise RuntimeError(
            f"Integrity failure: unreadable={unreadable}, unequal_channels={unequal_channels}, "
            f"out_of_bounds={len(out_of_bounds)}, duplicate_groups={len(duplicate_groups)}"
        )
    audit = {
        "status": "validated",
        "authorization": "user-reported intended-use authorization; not independently verified",
        "repository": REPOSITORY,
        "revision": REVISION,
        "seed": args.seed,
        "selection": {
            "train": {"count": 400, "sequences": sorted(sequence_sets["train"])},
            "calibration": {"count": 100, "sequences": sorted(sequence_sets["calibration"])},
            "val": {"count": 600, "sequences": sorted(sequence_sets["val"])},
        },
        "download": {
            "files": len(downloaded), "expected_bytes": expected_bytes,
            "actual_bytes": sum(path.stat().st_size for path in downloaded),
        },
        "images": {
            "modes": dict(modes), "dimensions": dict(dimensions), "bit_depth": 8,
            "minimum_intensity": min(value[0] for value in extrema),
            "maximum_intensity": max(value[1] for value in extrema),
            "unequal_rgb_channel_images": unequal_channels,
            "unreadable": unreadable,
            "exact_duplicate_groups": duplicate_groups,
        },
        "annotations": split_audits,
        "out_of_bounds_annotations": out_of_bounds,
        "annotation_archive": {
            "path": str((args.official_root / "annotations.zip").resolve()),
            "sha256": sha256_file(args.official_root / "annotations.zip"),
        },
    }
    write_json(args.output_root / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
