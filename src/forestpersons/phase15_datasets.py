"""Dataset validation helpers for Phase 15 cross-domain benchmarks."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image


POP_FILE = re.compile(r"^(?P<scene>[FT]\d+)_(?P<frame>\d+)_(?P<altitude>\d+(?:\.\d+)?)\.jpe?g$", re.I)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pop_filename_metadata(file_name: str) -> dict[str, Any]:
    """Parse the scene, frame and recorded altitude encoded by POP filenames."""

    match = POP_FILE.fullmatch(Path(file_name).name)
    if not match:
        raise ValueError(f"Unexpected POP filename: {file_name!r}")
    return {
        "scene_id": match.group("scene").upper(),
        "frame_index": int(match.group("frame")),
        "altitude_m": float(match.group("altitude")),
    }


def validate_pop_coco(
    coco: dict[str, Any], image_dir: Path, *, expected_scenes: set[str] | None = None,
) -> dict[str, Any]:
    """Validate one POP split without trusting its incorrect stored ``area`` field."""

    categories = {int(row["id"]): str(row["name"]) for row in coco.get("categories", [])}
    if categories != {1: "person"}:
        raise ValueError(f"Expected exactly person category 1, got {categories}")

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    image_ids = [int(row["id"]) for row in images]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Duplicate POP image IDs")
    by_id = {int(row["id"]): row for row in images}
    names = [str(row["file_name"]) for row in images]
    if len(names) != len(set(name.lower() for name in names)):
        raise ValueError("Duplicate POP filenames")

    scenes: Counter[str] = Counter()
    altitudes: Counter[int] = Counter()
    missing: list[str] = []
    unreadable: list[str] = []
    dimension_mismatches: list[str] = []
    digests: defaultdict[str, list[str]] = defaultdict(list)
    modes: Counter[str] = Counter()
    ranges: list[tuple[int, int]] = []
    for row in images:
        metadata = pop_filename_metadata(str(row["file_name"]))
        scenes[metadata["scene_id"]] += 1
        altitudes[round(metadata["altitude_m"])] += 1
        path = image_dir / str(row["file_name"])
        if not path.is_file():
            missing.append(str(row["file_name"]))
            continue
        digests[sha256_file(path)].append(str(row["file_name"]))
        try:
            with Image.open(path) as image:
                image.load()
                modes[image.mode] += 1
                if image.size != (int(row["width"]), int(row["height"])):
                    dimension_mismatches.append(str(row["file_name"]))
                extrema = image.convert("L").getextrema()
                ranges.append((int(extrema[0]), int(extrema[1])))
        except Exception:
            unreadable.append(str(row["file_name"]))

    if expected_scenes is not None and set(scenes) != set(expected_scenes):
        raise ValueError(f"Unexpected scenes: {sorted(scenes)} != {sorted(expected_scenes)}")

    invalid_boxes: list[int] = []
    out_of_bounds: list[int] = []
    missing_image_refs: list[int] = []
    recomputed_area_differs = 0
    annotation_ids: set[int] = set()
    for annotation in annotations:
        annotation_id = int(annotation["id"])
        if annotation_id in annotation_ids:
            raise ValueError(f"Duplicate POP annotation ID {annotation_id}")
        annotation_ids.add(annotation_id)
        image_id = int(annotation["image_id"])
        if image_id not in by_id:
            missing_image_refs.append(annotation_id)
            continue
        if int(annotation["category_id"]) != 1:
            raise ValueError(f"Unexpected category on annotation {annotation_id}")
        bbox = [float(value) for value in annotation.get("bbox", [])]
        if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            invalid_boxes.append(annotation_id)
            continue
        width, height = int(by_id[image_id]["width"]), int(by_id[image_id]["height"])
        if bbox[0] < 0 or bbox[1] < 0 or bbox[0] + bbox[2] > width or bbox[1] + bbox[3] > height:
            out_of_bounds.append(annotation_id)
        if abs(float(annotation.get("area", -1)) - bbox[2] * bbox[3]) > 1e-6:
            recomputed_area_differs += 1

    duplicate_files = [rows for rows in digests.values() if len(rows) > 1]
    valid = not any((missing, unreadable, dimension_mismatches, invalid_boxes, out_of_bounds, missing_image_refs, duplicate_files))
    return {
        "valid": valid,
        "images": len(images),
        "annotations": len(annotations),
        "scenes": dict(sorted(scenes.items())),
        "rounded_altitude_counts": dict(sorted(altitudes.items())),
        "image_modes": dict(sorted(modes.items())),
        "intensity_min": min((low for low, _ in ranges), default=None),
        "intensity_max": max((high for _, high in ranges), default=None),
        "missing_images": missing,
        "unreadable_images": unreadable,
        "dimension_mismatches": dimension_mismatches,
        "invalid_boxes": invalid_boxes,
        "out_of_bounds_boxes": out_of_bounds,
        "missing_image_references": missing_image_refs,
        "exact_duplicate_groups": duplicate_files,
        "stored_area_recomputed": recomputed_area_differs,
        "annotation_area_policy": "bbox width*height; source area field is not trusted",
    }


def assert_disjoint_scenes(*scene_groups: Iterable[str]) -> None:
    seen: set[str] = set()
    for group in scene_groups:
        current = set(group)
        overlap = seen & current
        if overlap:
            raise ValueError(f"Scene leakage detected: {sorted(overlap)}")
        seen.update(current)
