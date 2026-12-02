"""Leakage-safe utilities for Phase 16A.10 multi-dataset training."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping


def manifest_images(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("images")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must contain a non-empty images list")
    normalized = [dict(row) for row in rows]
    image_ids = [int(row["image_id"]) for row in normalized]
    file_names = [str(row["file_name"]).lower() for row in normalized]
    if len(image_ids) != len(set(image_ids)) or len(file_names) != len(set(file_names)):
        raise ValueError("Manifest contains duplicate image identity")
    return normalized


def nested_prefix(rows: Iterable[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Select a deterministic prefix from an already frozen nested manifest."""

    values = [dict(row) for row in rows]
    if count <= 0 or count > len(values):
        raise ValueError("Requested nested budget does not fit the frozen manifest")
    selected = values[:count]
    if len({int(row["image_id"]) for row in selected}) != count:
        raise ValueError("Nested prefix contains duplicate image IDs")
    return selected


def assert_nested(smaller: Iterable[dict[str, Any]], larger: Iterable[dict[str, Any]]) -> None:
    small = {(int(row["image_id"]), str(row["file_name"]).lower()) for row in smaller}
    large = {(int(row["image_id"]), str(row["file_name"]).lower()) for row in larger}
    if not small < large:
        raise ValueError("Training budgets are not strictly nested")


def assert_disjoint_roles(
    roles: Mapping[str, Iterable[dict[str, Any]]],
    *,
    group_key: Callable[[dict[str, Any]], str] | None = None,
) -> None:
    """Reject filename and optional acquisition-group reuse across roles."""

    seen_names: set[str] = set()
    seen_groups: set[str] = set()
    for role, iterable in roles.items():
        rows = list(iterable)
        names = {str(row["file_name"]).lower() for row in rows}
        if len(names) != len(rows):
            raise ValueError(f"Duplicate filename within {role}")
        if seen_names & names:
            raise ValueError(f"Filename leakage into {role}")
        seen_names.update(names)
        if group_key is None:
            continue
        groups = {str(group_key(row)) for row in rows}
        if seen_groups & groups:
            raise ValueError(f"Acquisition-group leakage into {role}")
        seen_groups.update(groups)


def exposure_plan(
    *, source_images: int, target_images: int, epochs: int, gradient_accumulation: int
) -> dict[str, int | float]:
    if min(source_images, target_images, epochs, gradient_accumulation) < 0:
        raise ValueError("Exposure inputs cannot be negative")
    if target_images <= 0 or epochs <= 0 or gradient_accumulation <= 0:
        raise ValueError("Target images, epochs and accumulation must be positive")
    images_per_epoch = source_images + target_images
    optimizer_steps = (images_per_epoch * epochs + gradient_accumulation - 1) // gradient_accumulation
    return {
        "source_images": source_images,
        "target_images": target_images,
        "images_per_epoch": images_per_epoch,
        "source_exposures": source_images * epochs,
        "target_exposures": target_images * epochs,
        "total_exposures": images_per_epoch * epochs,
        "optimizer_steps": optimizer_steps,
        "source_to_target_ratio": source_images / target_images,
    }


def image_and_instance_counts(
    rows: Iterable[dict[str, Any]], annotations: Iterable[dict[str, Any]]
) -> dict[str, Any]:
    values = list(rows)
    ids = {int(row["image_id"]) for row in values}
    selected = [row for row in annotations if int(row["image_id"]) in ids]
    return {
        "images": len(values),
        "person_instances": len(selected),
        "instances_per_image": len(selected) / max(1, len(values)),
        "visibility": dict(sorted(Counter(str(row.get("visibility_level")) for row in selected if row.get("visibility_level") is not None).items())),
        "pose": dict(sorted(Counter(str(row.get("pose")) for row in selected if row.get("pose") is not None).items())),
    }


def assert_images_readable(root: Path, rows: Iterable[dict[str, Any]]) -> None:
    missing = [str(row["file_name"]) for row in rows if not (root / "images" / str(row["file_name"])).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing training images: {missing[:3]}")
