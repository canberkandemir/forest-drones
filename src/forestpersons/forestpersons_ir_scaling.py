"""Deterministic nested ForestPersonsIR thermal scaling utilities."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from typing import Any, Iterable

from forestpersons.forestpersons_ir import repository_image_path, sequence_name


LOCKED_TEST_SEQUENCE_PREFIXES = ("055_", "076_", "084_")


def _sequence_seed(seed: int, sequence: str) -> int:
    digest = hashlib.sha256(sequence.encode("utf-8")).digest()
    return seed + int.from_bytes(digest[:4], "big")


def nested_thermal_rows(
    source_images: Iterable[dict[str, Any]],
    available_paths: set[str],
    base_manifest_images: list[dict[str, Any]],
    sizes: tuple[int, ...] = (400, 1000, 3000),
    calibration_sequence: str = "056_FPV_Person_summer_forest",
    seed: int = 20261116,
) -> dict[int, list[dict[str, Any]]]:
    """Build nested, sequence-balanced subsets while preserving the base exactly."""

    if tuple(sorted(set(sizes))) != sizes or not sizes:
        raise ValueError("sizes must be strictly increasing and unique")
    by_id = {int(row["id"]): row for row in source_images}
    base = []
    for item in base_manifest_images:
        image_id = int(item["image_id"])
        if image_id not in by_id:
            raise KeyError(f"Base image {image_id} is absent from source annotations")
        row = by_id[image_id]
        if str(row["file_name"]) != str(item["file_name"]):
            raise ValueError(f"Base filename mismatch for image {image_id}")
        base.append(row)
    if len(base) != sizes[0]:
        raise ValueError(f"Expected base size {sizes[0]}, found {len(base)}")
    if len({int(row["id"]) for row in base}) != len(base):
        raise ValueError("Base manifest contains duplicate image IDs")

    base_ids = {int(row["id"]) for row in base}
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_images:
        sequence = sequence_name(str(row["file_name"]))
        if row.get("camera") is not None:
            continue
        if repository_image_path(str(row["file_name"])) not in available_paths:
            continue
        if sequence == calibration_sequence or sequence.startswith(LOCKED_TEST_SEQUENCE_PREFIXES):
            continue
        if int(row["id"]) in base_ids:
            continue
        candidates[sequence].append(row)

    for sequence, rows in candidates.items():
        rows.sort(key=lambda row: (str(row["file_name"]), int(row["id"])))
        random.Random(_sequence_seed(seed, sequence)).shuffle(rows)

    # Round-robin interleaving prevents the largest sequence from dominating
    # and guarantees that train1000/train3000 use the same acquisition set.
    ordered_extra: list[dict[str, Any]] = []
    offsets = {sequence: 0 for sequence in candidates}
    sequence_order = sorted(candidates)
    required = sizes[-1] - len(base)
    while len(ordered_extra) < required:
        progressed = False
        for sequence in sequence_order:
            offset = offsets[sequence]
            if offset >= len(candidates[sequence]):
                continue
            ordered_extra.append(candidates[sequence][offset])
            offsets[sequence] += 1
            progressed = True
            if len(ordered_extra) == required:
                break
        if not progressed:
            raise ValueError(f"Only {len(base) + len(ordered_extra)} eligible images are available")

    result = {size: base + ordered_extra[: size - len(base)] for size in sizes}
    for smaller, larger in zip(sizes, sizes[1:]):
        small_ids = {int(row["id"]) for row in result[smaller]}
        large_ids = {int(row["id"]) for row in result[larger]}
        if not small_ids < large_ids:
            raise RuntimeError(f"Nested subset invariant failed for {smaller}/{larger}")
    return result


def optimizer_budget_plan(
    dataset_size: int, optimizer_steps: int, gradient_accumulation: int,
) -> dict[str, int]:
    if min(dataset_size, optimizer_steps, gradient_accumulation) <= 0:
        raise ValueError("budget inputs must be positive")
    image_exposures = optimizer_steps * gradient_accumulation
    full_epochs, partial_images = divmod(image_exposures, dataset_size)
    return {
        "dataset_size": dataset_size,
        "optimizer_steps": optimizer_steps,
        "gradient_accumulation": gradient_accumulation,
        "image_exposures": image_exposures,
        "full_epochs": full_epochs,
        "partial_epoch_images": partial_images,
        "max_epochs": full_epochs + int(partial_images > 0),
    }
