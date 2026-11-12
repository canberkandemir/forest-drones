#!/usr/bin/env python3
"""Prepare the untouched official ForestPersonsIR thermal test partition."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from forestpersons.forestpersons_ir import (
    clean_coco_subset,
    local_image_name,
    repository_image_path,
    sequence_name,
    sha256_file,
)


REPOSITORY = "etri/ForestPersonsIR"
REVISION = "19ae63eadbaabf83e72ac499be3f9fb554f287a1"
EXPECTED_TEST_SEQUENCES = {
    "055_FPV_Person_summer_forest",
    "076_FPV_Person_summer_forest",
    "084_FPV_Person_summer_forest",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--prior-pilot-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_root}")

    source = load_json(args.official_root / "annotations" / "test.json")
    info = HfApi().dataset_info(REPOSITORY, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise RuntimeError(f"Unexpected repository revision: {info.sha}")
    available_sizes = {item.rfilename: int(item.size or 0) for item in info.siblings}
    rows = sorted(
        (
            image for image in source["images"]
            if image.get("camera") is None
            and repository_image_path(image["file_name"]) in available_sizes
        ),
        key=lambda image: (str(image["file_name"]), int(image["id"])),
    )
    sequences = {sequence_name(row["file_name"]) for row in rows}
    if sequences != EXPECTED_TEST_SEQUENCES or len(rows) != 1376:
        raise RuntimeError(f"Unexpected official test inventory: {len(rows)} rows, {sequences}")

    prior_paths: set[str] = set()
    prior_ids: set[int] = set()
    prior_local_files: list[Path] = []
    for split in ("train", "calibration", "val"):
        manifest = load_json(args.prior_pilot_root / "manifests" / f"{split}.json")
        prior_sequences = set(manifest["sequences"])
        if prior_sequences & sequences:
            raise RuntimeError(f"Sequence leakage with {split}: {prior_sequences & sequences}")
        for image in manifest["images"]:
            prior_paths.add(repository_image_path(image["file_name"]))
            prior_ids.add(int(image["image_id"]))
            prior_local_files.append(
                args.prior_pilot_root / "images" / local_image_name(image["file_name"])
            )
    selected_paths = {repository_image_path(row["file_name"]) for row in rows}
    selected_ids = {int(row["id"]) for row in rows}
    if selected_paths & prior_paths or selected_ids & prior_ids:
        raise RuntimeError("Official test overlaps prior pilot paths or image IDs")

    remote_paths = [repository_image_path(row["file_name"]) for row in rows]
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
    actual_bytes = sum(path.stat().st_size for path in downloaded)
    if actual_bytes != expected_bytes:
        raise RuntimeError(f"Downloaded byte mismatch: {actual_bytes} != {expected_bytes}")

    clean, annotation_audit = clean_coco_subset(source, rows, "test")
    write_json(args.output_root / "annotations" / "test.json", clean)
    write_json(args.output_root / "manifests" / "test.json", {
        "dataset": REPOSITORY,
        "revision": REVISION,
        "split": "test",
        "selection": "all repository-present camera-null official test rows",
        "sequences": sorted(sequences),
        "images": [
            {"image_id": image["id"], "file_name": image["file_name"]}
            for image in clean["images"]
        ],
    })

    modes: Counter[str] = Counter()
    dimensions: Counter[str] = Counter()
    extrema: list[tuple[int, int]] = []
    unequal_channels = unreadable = 0
    out_of_bounds: list[dict[str, Any]] = []
    image_by_id = {int(image["id"]): image for image in clean["images"]}
    test_digests: dict[str, str] = {}
    for path in downloaded:
        digest = sha256_file(path)
        if digest in test_digests:
            raise RuntimeError(f"Exact duplicate test images: {test_digests[digest]} and {path}")
        test_digests[digest] = str(path)
        try:
            with Image.open(path) as opened:
                opened.load()
                modes[opened.mode] += 1
                dimensions[f"{opened.width}x{opened.height}"] += 1
                array = np.asarray(opened)
        except Exception:
            unreadable += 1
            continue
        if array.ndim == 3:
            unequal_channels += int(
                not np.array_equal(array[..., 0], array[..., 1])
                or not np.array_equal(array[..., 0], array[..., 2])
            )
            intensity = array[..., 0]
        else:
            intensity = array
        extrema.append((int(intensity.min()), int(intensity.max())))
    prior_digest_overlap = []
    for path in prior_local_files:
        if not path.is_file():
            raise FileNotFoundError(f"Prior protected image missing: {path}")
        digest = sha256_file(path)
        if digest in test_digests:
            prior_digest_overlap.append({"prior": str(path), "test": test_digests[digest]})
    for annotation in clean["annotations"]:
        image = image_by_id[int(annotation["image_id"])]
        x, y, width, height = map(float, annotation["bbox"])
        if x < 0 or y < 0 or x + width > float(image["width"]) or y + height > float(image["height"]):
            out_of_bounds.append({"annotation_id": annotation["id"], "bbox": annotation["bbox"]})
    if unreadable or unequal_channels or prior_digest_overlap or out_of_bounds:
        raise RuntimeError(
            f"Integrity failure: unreadable={unreadable}, unequal_channels={unequal_channels}, "
            f"cross_split_duplicates={len(prior_digest_overlap)}, out_of_bounds={len(out_of_bounds)}"
        )

    audit = {
        "status": "validated_locked_independent_test",
        "authorization": "user-reported intended-use authorization; not independently verified",
        "repository": REPOSITORY,
        "revision": REVISION,
        "selection": {"test": {"count": len(rows), "sequences": sorted(sequences)}},
        "leakage_checks": {
            "prior_split_sequences": [
                "052_FPV_Person_summer_forest", "056_FPV_Person_summer_forest",
                "060_FPV_Person_summer_forest", "073_FPV_Person_summer_forest",
                "077_FPV_Person_summer_forest",
            ],
            "overlapping_sequences": [], "overlapping_repository_paths": [],
            "overlapping_image_ids": [], "exact_cross_split_duplicate_images": [],
        },
        "download": {"files": len(downloaded), "expected_bytes": expected_bytes, "actual_bytes": actual_bytes},
        "images": {
            "modes": dict(modes), "dimensions": dict(dimensions), "bit_depth": 8,
            "minimum_intensity": min(value[0] for value in extrema),
            "maximum_intensity": max(value[1] for value in extrema),
            "unequal_rgb_channel_images": unequal_channels, "unreadable": unreadable,
        },
        "annotations": {"test": annotation_audit},
        "out_of_bounds_annotations": out_of_bounds,
        "frozen_evaluation": {
            "checkpoint_sha256": "2d96582c6cdb8876b3985d1e75b3e4a0d2de24c4b6b48a4c9d9a8ce8f0267d34",
            "confidence_threshold": 0.60,
            "threshold_source": "calibration100 sequence 056; fixed before test acquisition/evaluation",
        },
    }
    write_json(args.output_root / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
