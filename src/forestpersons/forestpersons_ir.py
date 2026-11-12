"""Utilities for the bounded ETRI ForestPersonsIR thermal-only pilot."""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image


THERMAL_CATEGORY = re.compile(r"^(standing|lying|sitting)_(20|40|70|100)$")


def thermal_to_rgb(image: Image.Image) -> Image.Image:
    """Apply the locked thermal preprocessing: intensity channel repeated to RGB."""

    return image.convert("L").convert("RGB")


def repository_image_path(file_name: str) -> str:
    normalized = str(file_name).replace("\\", "/").lstrip("/")
    return normalized if normalized.startswith("images/") else f"images/{normalized}"


def local_image_name(file_name: str) -> str:
    return repository_image_path(file_name).removeprefix("images/")


def sequence_name(file_name: str) -> str:
    return Path(local_image_name(file_name)).parent.name


def parse_person_category(name: str) -> tuple[str, int] | None:
    match = THERMAL_CATEGORY.fullmatch(str(name).strip().lower())
    if not match:
        return None
    return match.group(1), int(match.group(2))


def deterministic_sample(rows: Iterable[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: (str(row["file_name"]), int(row["id"])))
    if count > len(ordered):
        raise ValueError(f"Requested {count} rows from only {len(ordered)} available")
    generator = random.Random(seed)
    selected = generator.sample(ordered, count)
    return sorted(selected, key=lambda row: (str(row["file_name"]), int(row["id"])))


def clean_coco_subset(
    source: dict[str, Any], selected_images: list[dict[str, Any]], split_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a one-person-class COCO subset while preserving pose/visibility."""

    selected_ids = {image["id"] for image in selected_images}
    categories = {category["id"]: category for category in source.get("categories", [])}
    cleaned_annotations: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for annotation in source.get("annotations", []):
        if annotation.get("image_id") not in selected_ids:
            continue
        category_id = annotation.get("category_id")
        category = categories.get(category_id)
        parsed = parse_person_category(category.get("name", "")) if category else None
        bbox = annotation.get("bbox", [])
        reason = None
        if category_id == "face" or str(category_id).lower() == "face":
            reason = "undeclared_face_category"
        elif parsed is None:
            reason = "non_person_or_unknown_category"
        elif len(bbox) != 4 or float(bbox[2]) <= 0 or float(bbox[3]) <= 0:
            reason = "non_positive_bbox"
        if reason:
            excluded.append({
                "annotation_id": annotation.get("id"),
                "image_id": annotation.get("image_id"),
                "category_id": category_id,
                "bbox": bbox,
                "reason": reason,
            })
            continue
        pose, visibility = parsed
        cleaned_annotations.append({
            **annotation,
            "category_id": 1,
            "pose": pose,
            "visibility_level": visibility,
            "original_category_id": category_id,
            "original_category_name": category["name"],
        })

    images = []
    for image in selected_images:
        normalized = dict(image)
        normalized["source_file_name"] = image["file_name"]
        normalized["file_name"] = local_image_name(image["file_name"])
        normalized["source_split"] = split_name
        normalized["sequence_id"] = sequence_name(image["file_name"])
        normalized["modality"] = "thermal"
        images.append(normalized)

    clean = {
        "info": {
            "description": "ForestPersonsIR bounded thermal-only one-class subset",
            "source_split": split_name,
            "excluded_annotations": len(excluded),
        },
        "licenses": source.get("licenses", []),
        "images": images,
        "annotations": cleaned_annotations,
        "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
    }
    return clean, {
        "selected_images": len(images),
        "kept_person_annotations": len(cleaned_annotations),
        "excluded_annotations": excluded,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def duplicate_digest_groups(paths: Iterable[Path]) -> list[list[str]]:
    by_digest: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        by_digest[sha256_file(path)].append(str(path))
    return [values for values in by_digest.values() if len(values) > 1]
