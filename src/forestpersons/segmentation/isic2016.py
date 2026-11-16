"""Preparation utilities for the official ISIC 2016 Task 1 release."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .genuine import MANIFEST_FORMAT, validate_genuine_mask_dataset


OFFICIAL_DIRECTORIES = {
    "train_images": "raw/train_images/ISBI2016_ISIC_Part1_Training_Data",
    "train_masks": "raw/train_masks/ISBI2016_ISIC_Part1_Training_GroundTruth",
    "test_images": "raw/test_images/ISBI2016_ISIC_Part1_Test_Data",
    "test_masks": "raw/test_masks/ISBI2016_ISIC_Part1_Test_GroundTruth",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_id_from_mask(path: Path) -> str:
    suffix = "_Segmentation"
    if not path.stem.endswith(suffix):
        raise ValueError(f"Unexpected ISIC mask filename: {path.name}")
    return path.stem[: -len(suffix)]


def _official_pairs(root: Path, split: str) -> dict[str, tuple[Path, Path]]:
    image_dir = root / OFFICIAL_DIRECTORIES[f"{split}_images"]
    mask_dir = root / OFFICIAL_DIRECTORIES[f"{split}_masks"]
    images = {path.stem: path for path in image_dir.glob("*.jpg")}
    masks = {sample_id_from_mask(path): path for path in mask_dir.glob("*.png")}
    if set(images) != set(masks):
        raise ValueError(
            f"ISIC {split} pairing mismatch: images_without_masks="
            f"{sorted(set(images) - set(masks))[:5]}, masks_without_images="
            f"{sorted(set(masks) - set(images))[:5]}"
        )
    return {sample_id: (images[sample_id], masks[sample_id]) for sample_id in sorted(images)}


def _validate_pair(image_path: Path, mask_path: Path) -> tuple[tuple[int, int], np.ndarray]:
    with Image.open(image_path) as image:
        image.verify()
    with Image.open(image_path) as image:
        image_size = image.size
    with Image.open(mask_path) as mask_image:
        mask = np.asarray(mask_image)
        mask_size = mask_image.size
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError(f"Expected one-channel uint8 mask: {mask_path}")
    values = set(map(int, np.unique(mask)))
    if not values.issubset({0, 255}) or 255 not in values:
        raise ValueError(f"Unexpected or empty ISIC mask values {sorted(values)}: {mask_path}")
    if image_size != mask_size:
        raise ValueError(f"ISIC image/mask size mismatch: {image_path} and {mask_path}")
    return image_size, mask


def _write_binary_mask(source: Path, destination: Path) -> None:
    with Image.open(source) as opened:
        binary = (np.asarray(opened, dtype=np.uint8) > 0).astype(np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with Image.open(destination) as existing:
            values = np.asarray(existing)
        if not np.array_equal(values, binary):
            raise ValueError(f"Existing processed mask differs from official source: {destination}")
        return
    Image.fromarray(binary, mode="L").save(destination)


def prepare_isic2016(
    root: Path,
    manifest_path: Path,
    audit_path: Path,
    *,
    calibration_size: int = 180,
    seed: int = 20261116,
    expected_train_count: int = 900,
    expected_test_count: int = 379,
) -> dict[str, Any]:
    """Create a leakage-clean manifest while preserving the official test split."""

    root = Path(root).resolve()
    if manifest_path.exists() or audit_path.exists():
        raise FileExistsError("Refusing to overwrite an existing ISIC manifest or audit")
    train_pairs = _official_pairs(root, "train")
    test_pairs = _official_pairs(root, "test")
    if len(train_pairs) != expected_train_count or len(test_pairs) != expected_test_count:
        raise ValueError(
            f"Expected official {expected_train_count}/{expected_test_count} pairs, "
            f"got {len(train_pairs)}/{len(test_pairs)}"
        )

    dimensions: dict[str, Counter[str]] = {"train": Counter(), "test": Counter()}
    image_hash_records: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split, pairs in (("train", train_pairs), ("test", test_pairs)):
        for sample_id, (image_path, mask_path) in pairs.items():
            size, _ = _validate_pair(image_path, mask_path)
            dimensions[split][f"{size[0]}x{size[1]}"] += 1
            image_hash_records[sha256(image_path)].append((split, sample_id))

    excluded_train: dict[str, str] = {}
    for records in image_hash_records.values():
        test_records = [item for item in records if item[0] == "test"]
        train_records = sorted(item for item in records if item[0] == "train")
        if test_records:
            for _, sample_id in train_records:
                excluded_train[sample_id] = "exact_image_duplicate_of_official_test"
        elif len(train_records) > 1:
            for _, sample_id in train_records[1:]:
                excluded_train[sample_id] = "exact_image_duplicate_within_official_train"

    development_ids = sorted(set(train_pairs) - set(excluded_train))
    if calibration_size <= 0 or calibration_size >= len(development_ids):
        raise ValueError("Calibration size must leave at least one training sample")
    shuffled = list(development_ids)
    random.Random(seed).shuffle(shuffled)
    calibration_ids = set(shuffled[:calibration_size])
    split_ids = {
        "train": sorted(set(development_ids) - calibration_ids),
        "calibration": sorted(calibration_ids),
        "test": sorted(test_pairs),
    }

    manifest: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "dataset": "ISIC 2016 Task 1 lesion segmentation",
        "source": "https://challenge.isic-archive.com/data/",
        "license": "CC0",
        "classes": {"0": "background", "1": "lesion"},
        "ignore_index": None,
        "seed": seed,
        "split_policy": {
            "official_test_preserved": True,
            "calibration_from_official_training": calibration_size,
            "exact_duplicate_training_records_excluded": excluded_train,
        },
        "splits": {},
    }
    for split, sample_ids in split_ids.items():
        source_pairs = test_pairs if split == "test" else train_pairs
        records = []
        for sample_id in sample_ids:
            image_path, source_mask = source_pairs[sample_id]
            processed_mask = root / "processed" / "binary_masks" / split / f"{sample_id}.png"
            _write_binary_mask(source_mask, processed_mask)
            records.append(
                {
                    "id": sample_id,
                    "image": str(image_path.relative_to(root)),
                    "mask": str(processed_mask.relative_to(root)),
                }
            )
        manifest["splits"][split] = records

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    validated = validate_genuine_mask_dataset(root, manifest_path)
    audit = {
        "status": "validated_isic2016_genuine_masks",
        "official_pair_counts": {"train": len(train_pairs), "test": len(test_pairs)},
        "prepared_split_counts": {key: len(value) for key, value in split_ids.items()},
        "excluded_official_training_records": excluded_train,
        "exact_duplicate_groups_in_official_release": sum(
            1 for records in image_hash_records.values() if len(records) > 1
        ),
        "official_dimensions": {
            split: dict(sorted(values.items())) for split, values in dimensions.items()
        },
        "manifest_sha256": sha256(manifest_path),
        "validation": validated,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
