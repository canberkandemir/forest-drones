"""NOMAD dataset parsing and deterministic bounded-subset utilities."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


NOMAD_NAME = re.compile(
    r"^Actor(?P<actor>\d{3})_a(?P<distance>10|30|50|70|90)_f(?P<frame>\d{4})\.jpg$",
    re.IGNORECASE,
)
VISIBILITY_LEVELS = tuple(range(10, 101, 10))


def parse_nomad_name(file_name: str) -> dict[str, int]:
    match = NOMAD_NAME.fullmatch(Path(file_name).name)
    if match is None:
        raise ValueError(f"Invalid NOMAD image name: {file_name!r}")
    return {key: int(value) for key, value in match.groupdict().items()}


def parse_nomad_annotation(row: dict[str, Any]) -> dict[str, Any]:
    metadata = parse_nomad_name(str(row["file_name"]))
    if int(row["width"]) != 5472 or int(row["height"]) != 3078:
        raise ValueError(f"Unexpected NOMAD canvas for {row['file_name']}")
    annotations = row.get("annotations", [])
    if not annotations:
        raise ValueError(f"Expected at least one actor box in {row['file_name']}")
    boxes = []
    for annotation in annotations:
        if int(annotation.get("bbox_mode", -1)) != 1:
            raise ValueError("NOMAD bbox_mode must be Detectron2 XYWH_ABS (1)")
        x, y, width, height = (float(value) for value in annotation["bbox"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid NOMAD box in {row['file_name']}")
        if x < 0 or y < 0 or x + width > 5472 or y + height > 3078:
            raise ValueError(f"Out-of-bounds NOMAD box in {row['file_name']}")
        visibility = int(annotation["visibility"])
        if visibility not in VISIBILITY_LEVELS:
            raise ValueError(f"Invalid NOMAD visibility {visibility}")
        boxes.append({
            "bbox_xyxy": [x, y, x + width, y + height],
            "bbox_xywh": [x, y, width, height],
            "visibility": visibility,
        })
    return {
        "file_name": str(row["file_name"]),
        "image_id": str(row["image_id"]),
        "width": 5472,
        "height": 3078,
        "actor_id": metadata["actor"],
        "distance_m": metadata["distance"],
        "frame_index": metadata["frame"],
        # The first source annotation is the named routine actor and is used
        # only for stratified sampling. All released person boxes are retained
        # for evaluation, including additional consented actors.
        "visibility": boxes[0]["visibility"],
        "annotations": boxes,
    }


def _stable_key(seed: int, file_name: str) -> str:
    return hashlib.sha256(f"{seed}:{file_name}".encode()).hexdigest()


def select_balanced_actor_rows(
    rows: Iterable[dict[str, Any]], *, actor_id: int, count: int, seed: int,
) -> list[dict[str, Any]]:
    """Select an actor subset balanced over distance, then visibility.

    The routine inspects annotations only. It never uses model predictions or
    image pixels, making it suitable for predeclared cross-domain evaluation.
    """

    actor_source_rows = [
        row for row in rows if parse_nomad_name(str(row["file_name"]))["actor"] == actor_id
    ]
    parsed = [parse_nomad_annotation(row) for row in actor_source_rows]
    if not parsed or count % 5:
        raise ValueError("Actor selection requires data and a count divisible by five")
    per_distance = count // 5
    selected: list[dict[str, Any]] = []
    for distance in (10, 30, 50, 70, 90):
        candidates = [row for row in parsed if row["distance_m"] == distance]
        by_visibility: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in candidates:
            by_visibility[row["visibility"]].append(row)
        for values in by_visibility.values():
            values.sort(key=lambda row: _stable_key(seed, row["file_name"]))
        distance_rows: list[dict[str, Any]] = []
        while len(distance_rows) < per_distance:
            progressed = False
            for visibility in VISIBILITY_LEVELS:
                values = by_visibility[visibility]
                if values and len(distance_rows) < per_distance:
                    distance_rows.append(values.pop(0))
                    progressed = True
            if not progressed:
                raise ValueError(f"Actor {actor_id} lacks {per_distance} rows at {distance}m")
        selected.extend(distance_rows)
    return sorted(selected, key=lambda row: row["file_name"])


def validate_nomad_split(rows: list[dict[str, Any]], image_root: Path) -> dict[str, Any]:
    names = [str(row["file_name"]) for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate NOMAD filenames")
    missing = [name for name in names if not (image_root / name).is_file()]
    return {
        "images": len(rows),
        "actors": sorted({int(row["actor_id"]) for row in rows}),
        "distances": dict(sorted(Counter(int(row["distance_m"]) for row in rows).items())),
        "visibility": dict(sorted(Counter(int(row["visibility"]) for row in rows).items())),
        "missing_images": missing,
        "valid": not missing,
    }


def assert_nomad_isolation(calibration: list[dict[str, Any]], evaluation: list[dict[str, Any]]) -> None:
    cal_names = {str(row["file_name"]) for row in calibration}
    eval_names = {str(row["file_name"]) for row in evaluation}
    if cal_names & eval_names:
        raise ValueError("NOMAD image overlap between calibration and evaluation")
    cal_actors = {int(row["actor_id"]) for row in calibration}
    eval_actors = {int(row["actor_id"]) for row in evaluation}
    if cal_actors & eval_actors:
        raise ValueError("NOMAD actor overlap between calibration and evaluation")


def activity_for_frame(
    activity_rows: list[dict[str, Any]], *, actor_id: int, distance_m: int, frame_index: int,
) -> str | None:
    """Resolve a released activity interval without inferring an activity."""

    actor = next((row for row in activity_rows if int(row["id"]) == actor_id), None)
    if actor is None:
        return None
    labels = actor["labels"].get(str(distance_m), {})
    matches = []
    for label, intervals in labels.items():
        for start, end in intervals:
            if int(start) <= frame_index <= int(end):
                matches.append((int(start), int(end), str(label)))
    if not matches:
        return None
    # Adjacent source intervals share boundary frames. Prefer the interval that
    # starts at the boundary, matching a half-open trajectory convention.
    matches.sort(key=lambda item: (item[0] == frame_index, item[0]), reverse=True)
    return matches[0][2]
