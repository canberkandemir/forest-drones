#!/usr/bin/env python3
"""Materialize validated nested ForestPersonsIR thermal training subsets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from forestpersons.forestpersons_ir import (
    clean_coco_subset,
    duplicate_digest_groups,
    local_image_name,
    repository_image_path,
    sequence_name,
    sha256_file,
)
from forestpersons.forestpersons_ir_scaling import nested_thermal_rows


REPOSITORY = "etri/ForestPersonsIR"
REVISION = "19ae63eadbaabf83e72ac499be3f9fb554f287a1"
SIZES = (400, 1000, 3000)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest_json(value: Any) -> str:
    return hashlib.sha256(
        (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    ).hexdigest()


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    bits = array[:, 1:] > array[:, :-1]
    value = 0
    for bit in bits.reshape(-1):
        value = (value << 1) | int(bit)
    return value


def subset_stats(clean: dict[str, Any]) -> dict[str, Any]:
    images = clean["images"]
    annotations = clean["annotations"]
    return {
        "images": len(images),
        "people": len(annotations),
        "sequences": dict(sorted(Counter(row["sequence_id"] for row in images).items())),
        "visibility": dict(sorted(Counter(str(row["visibility_level"]) for row in annotations).items())),
        "pose": dict(sorted(Counter(str(row["pose"]) for row in annotations).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.output_root.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite {args.output_root}")

    source = load_json(args.official_root / "annotations" / "train.json")
    base_manifest = load_json(args.pilot_root / "manifests" / "train.json")
    info = HfApi().dataset_info(REPOSITORY, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise RuntimeError(f"Unexpected repository revision: {info.sha}")
    available_sizes = {item.rfilename: int(item.size or 0) for item in info.siblings}
    subsets = nested_thermal_rows(
        source["images"], set(available_sizes), base_manifest["images"],
        sizes=SIZES, seed=args.seed,
    )
    selected = subsets[SIZES[-1]]
    selected_paths = [repository_image_path(row["file_name"]) for row in selected]
    if len(selected_paths) != len(set(selected_paths)):
        raise ValueError("Selected repository paths are not unique")
    args.output_root.mkdir(parents=True, exist_ok=args.resume)

    pilot_paths = {
        item["file_name"]: args.pilot_root / "images" / item["file_name"]
        for item in base_manifest["images"]
    }

    def materialize(row: dict[str, Any]) -> Path:
        local_name = local_image_name(row["file_name"])
        destination = args.output_root / "images" / local_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            expected_size = available_sizes[repository_image_path(row["file_name"])]
            if destination.is_file() and not destination.is_symlink() and destination.stat().st_size == expected_size:
                return destination
            raise RuntimeError(f"Existing resumed file is invalid: {destination}")
        source_path = pilot_paths.get(local_name)
        if source_path is None:
            error = None
            for attempt in range(1, 5):
                try:
                    source_path = Path(hf_hub_download(
                        REPOSITORY, repository_image_path(row["file_name"]),
                        repo_type="dataset", revision=REVISION,
                    ))
                    break
                except Exception as caught:
                    error = caught
                    if attempt == 4:
                        raise
                    time.sleep(float(attempt))
            if error is not None and "source_path" not in locals():
                raise error
        if source_path.is_symlink():
            source_path = source_path.resolve(strict=True)
        if not source_path.is_file() or source_path.is_symlink():
            raise RuntimeError(f"Unsafe source path: {source_path}")
        try:
            os.link(source_path, destination)
        except OSError:
            shutil.copy2(source_path, destination)
        return destination

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        paths = list(executor.map(materialize, selected))

    expected_bytes = sum(available_sizes[path] for path in selected_paths)
    actual_bytes = sum(path.stat().st_size for path in paths)
    if expected_bytes != actual_bytes:
        raise RuntimeError(f"Byte-count mismatch: {actual_bytes} != {expected_bytes}")

    clean_max, clean_audit = clean_coco_subset(source, selected, "train")
    write_json(args.output_root / "annotations" / "train.json", clean_max)
    clean_images = {int(row["id"]): row for row in clean_max["images"]}
    clean_annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in clean_max["annotations"]:
        clean_annotations[int(annotation["image_id"])].append(annotation)

    subset_audits = {}
    for size, rows in subsets.items():
        ids = {int(row["id"]) for row in rows}
        subset_clean = {
            **clean_max,
            "images": [clean_images[image_id] for image_id in ids],
            "annotations": [annotation for image_id in ids for annotation in clean_annotations[image_id]],
        }
        subset_clean["images"].sort(key=lambda row: (str(row["file_name"]), int(row["id"])))
        subset_clean["annotations"].sort(key=lambda row: int(row["id"]))
        manifest = {
            "dataset": REPOSITORY,
            "revision": REVISION,
            "split": "train",
            "seed": args.seed,
            "subset_size": size,
            "images": [
                {"image_id": row["id"], "file_name": row["file_name"]}
                for row in subset_clean["images"]
            ],
        }
        write_json(args.output_root / "manifests" / f"train{size}.json", manifest)
        subset_audits[str(size)] = {
            **subset_stats(subset_clean),
            "manifest_sha256": sha256_file(args.output_root / "manifests" / f"train{size}.json"),
            "selection_sha256": digest_json(sorted(ids)),
        }

    modes = Counter(); dimensions = Counter(); unequal_channels = unreadable = 0
    for path in paths:
        try:
            with Image.open(path) as image:
                image.load(); modes[image.mode] += 1
                dimensions[f"{image.width}x{image.height}"] += 1
                array = np.asarray(image)
        except Exception:
            unreadable += 1
            continue
        if array.ndim == 3:
            unequal_channels += int(
                not np.array_equal(array[..., 0], array[..., 1])
                or not np.array_equal(array[..., 0], array[..., 2])
            )

    duplicate_groups = duplicate_digest_groups(paths)
    development_paths = []
    for split in ("calibration", "val"):
        manifest = load_json(args.pilot_root / "manifests" / f"{split}.json")
        development_paths.extend(args.pilot_root / "images" / row["file_name"] for row in manifest["images"])
    development_digests = {sha256_file(path): str(path) for path in development_paths}
    cross_split_exact = [
        {"train": str(path), "development": development_digests[sha256_file(path)]}
        for path in paths if sha256_file(path) in development_digests
    ]

    train_hashes = [(path, dhash(path)) for path in paths]
    development_hashes = [(path, dhash(path)) for path in development_paths]
    near_pairs = []
    for train_path, train_hash in train_hashes:
        for dev_path, dev_hash in development_hashes:
            distance = (train_hash ^ dev_hash).bit_count()
            if distance <= 2:
                near_pairs.append({"train": str(train_path), "development": str(dev_path), "dhash_distance": distance})
                if len(near_pairs) >= 200:
                    break
        if len(near_pairs) >= 200:
            break

    if unreadable or unequal_channels or duplicate_groups or cross_split_exact:
        raise RuntimeError(
            f"Integrity failure unreadable={unreadable} unequal_channels={unequal_channels} "
            f"duplicate_groups={len(duplicate_groups)} cross_split_exact={len(cross_split_exact)}"
        )
    audit = {
        "status": "validated",
        "authorization": "user-reported ForestPersonsIR research authorization; not independently verified",
        "repository": REPOSITORY,
        "revision": REVISION,
        "seed": args.seed,
        "locked_test_sequences_excluded_without_image_access": ["055", "076", "084"],
        "calibration_sequence_excluded": "056_FPV_Person_summer_forest",
        "subsets": subset_audits,
        "download": {"files": len(paths), "expected_bytes": expected_bytes, "actual_bytes": actual_bytes},
        "images": {
            "modes": dict(modes), "dimensions": dict(dimensions), "unreadable": unreadable,
            "unequal_rgb_channel_images": unequal_channels,
        },
        "annotations": clean_audit,
        "exact_duplicate_groups_within_train3000": duplicate_groups,
        "cross_split_exact_duplicates": cross_split_exact,
        "cross_split_dhash_distance_le_2": {
            "count_or_lower_bound": len(near_pairs), "capped_at": 200, "pairs": near_pairs,
            "interpretation": "diagnostic only; perceptual proximity is not identity or leakage proof",
        },
    }
    write_json(args.output_root / "audit.json", audit)
    print(json.dumps({"status": audit["status"], "subsets": subset_audits, "download": audit["download"]}, indent=2))


if __name__ == "__main__":
    main()
