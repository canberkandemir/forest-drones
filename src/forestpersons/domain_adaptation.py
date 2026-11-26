"""Leakage-safe helpers for bounded cross-domain adaptation experiments."""

from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from typing import Any, Iterable

from torch.utils.data import Dataset

from forestpersons.phase15_datasets import pop_filename_metadata


def _scene_seed(seed: int, scene: str) -> int:
    digest = hashlib.sha256(scene.encode("utf-8")).digest()
    return seed + int.from_bytes(digest[:4], "big")


def nested_scene_balanced_rows(
    rows: Iterable[dict[str, Any]], sizes: tuple[int, ...], seed: int,
) -> dict[int, list[dict[str, Any]]]:
    """Select deterministic nested budgets by round-robin scene sampling."""

    if not sizes or tuple(sorted(set(sizes))) != sizes or sizes[0] <= 0:
        raise ValueError("sizes must be positive, strictly increasing and unique")
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[int] = set()
    for row in rows:
        image_id = int(row["id"])
        if image_id in seen_ids:
            raise ValueError(f"Duplicate image ID {image_id}")
        seen_ids.add(image_id)
        scene = pop_filename_metadata(str(row["file_name"]))["scene_id"]
        by_scene[scene].append(row)
    if sum(map(len, by_scene.values())) < sizes[-1]:
        raise ValueError("Insufficient rows for largest budget")
    for scene, scene_rows in by_scene.items():
        scene_rows.sort(key=lambda row: (str(row["file_name"]), int(row["id"])))
        random.Random(_scene_seed(seed, scene)).shuffle(scene_rows)
    ordered: list[dict[str, Any]] = []
    offsets = {scene: 0 for scene in by_scene}
    scenes = sorted(by_scene)
    while len(ordered) < sizes[-1]:
        progressed = False
        for scene in scenes:
            offset = offsets[scene]
            if offset >= len(by_scene[scene]):
                continue
            ordered.append(by_scene[scene][offset])
            offsets[scene] += 1
            progressed = True
            if len(ordered) == sizes[-1]:
                break
        if not progressed:
            raise RuntimeError("Scene sampler stopped before reaching requested budget")
    result = {size: ordered[:size] for size in sizes}
    for smaller, larger in zip(sizes, sizes[1:]):
        small_ids = {int(row["id"]) for row in result[smaller]}
        large_ids = {int(row["id"]) for row in result[larger]}
        if not small_ids < large_ids:
            raise RuntimeError("Nested budget invariant failed")
    return result


def select_scene_rows(
    rows: Iterable[dict[str, Any]], scenes: set[str], count: int, seed: int,
) -> list[dict[str, Any]]:
    eligible = [
        row for row in rows
        if pop_filename_metadata(str(row["file_name"]))["scene_id"] in scenes
    ]
    return nested_scene_balanced_rows(eligible, (count,), seed)[count]


def assert_role_isolation(roles: dict[str, Iterable[dict[str, Any]]]) -> None:
    """Reject filename or scene reuse across protocol roles.

    COCO image IDs are split-local in POP and therefore may legitimately be
    reused by official train/val/test annotation files.
    """

    seen_names: set[str] = set()
    seen_scenes: set[str] = set()
    for role, values in roles.items():
        rows = list(values)
        ids = {int(row["id"]) for row in rows}
        names = {str(row["file_name"]).lower() for row in rows}
        scenes = {pop_filename_metadata(str(row["file_name"]))["scene_id"] for row in rows}
        if len(ids) != len(rows) or len(names) != len(rows):
            raise ValueError(f"Duplicate samples within {role}")
        if seen_names & names:
            raise ValueError(f"Filename leakage into {role}")
        if seen_scenes & scenes:
            raise ValueError(f"Scene leakage into {role}")
        seen_names.update(names); seen_scenes.update(scenes)


def subset_coco(coco: dict[str, Any], selected: Iterable[dict[str, Any]]) -> dict[str, Any]:
    selected_rows = list(selected)
    ids = {int(row["id"]) for row in selected_rows}
    annotations = []
    for row in coco["annotations"]:
        if int(row["image_id"]) not in ids:
            continue
        copied = dict(row)
        x, y, width, height = map(float, copied["bbox"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid box {copied.get('id')}")
        copied["area"] = width * height
        annotations.append(copied)
    return {
        **{key: value for key, value in coco.items() if key not in {"images", "annotations"}},
        "images": sorted(selected_rows, key=lambda row: int(row["id"])),
        "annotations": sorted(annotations, key=lambda row: int(row["id"])),
    }


def annotation_distribution(coco: dict[str, Any]) -> dict[str, Any]:
    images = {int(row["id"]): row for row in coco["images"]}
    widths, heights, areas, aspects = [], [], [], []
    counts: Counter[int] = Counter()
    for row in coco["annotations"]:
        width, height = float(row["bbox"][2]), float(row["bbox"][3])
        image = images[int(row["image_id"])]
        widths.append(width); heights.append(height)
        areas.append(width * height / (float(image["width"]) * float(image["height"])))
        aspects.append(width / height)
        counts[int(row["image_id"])] += 1
    def median(values: list[float]) -> float | None:
        if not values:
            return None
        ordered = sorted(values); midpoint = len(ordered) // 2
        return ordered[midpoint] if len(ordered) % 2 else (ordered[midpoint - 1] + ordered[midpoint]) / 2
    return {
        "images": len(images), "people": len(coco["annotations"]),
        "median_box_width": median(widths), "median_box_height": median(heights),
        "median_normalized_area": median(areas), "median_aspect_ratio": median(aspects),
        "mean_people_per_image": len(coco["annotations"]) / max(len(images), 1),
    }


class MixedDomainDataset(Dataset):
    """Deterministic concatenation that records each sample's training domain."""

    def __init__(self, source: Dataset, target: Dataset) -> None:
        if len(source) <= 0 or len(target) <= 0:
            raise ValueError("Mixed training requires non-empty source and target datasets")
        self.source = source
        self.target = target

    def __len__(self) -> int:
        return len(self.source) + len(self.target)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index < len(self.source):
            item = dict(self.source[index])
            item["domain"] = "source"
            return item
        item = dict(self.target[index - len(self.source)])
        item["domain"] = "target"
        return item


def deterministic_replay_rows(
    manifest_rows: Iterable[dict[str, Any]],
    annotations: Iterable[dict[str, Any]],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select sequence-diverse replay rows while preserving pose/visibility variety."""

    rows = list(manifest_rows)
    if count <= 0 or count > len(rows):
        raise ValueError("Replay count must fit the eligible manifest")
    labels: dict[int, set[tuple[str, int]]] = defaultdict(set)
    for annotation in annotations:
        visibility = annotation.get("visibility_level")
        pose = annotation.get("pose")
        if visibility is not None and pose is not None:
            labels[int(annotation["image_id"])].add((str(pose), int(visibility)))
    by_sequence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        sequence = str(row["file_name"]).split("/", 1)[0]
        enriched = dict(row)
        enriched["_labels"] = sorted(labels.get(int(row["image_id"]), set()))
        by_sequence[sequence].append(enriched)
    for sequence, sequence_rows in by_sequence.items():
        sequence_rows.sort(key=lambda row: (len(row["_labels"]), str(row["file_name"])), reverse=True)
        random.Random(_scene_seed(seed, sequence)).shuffle(sequence_rows)
    selected: list[dict[str, Any]] = []
    offsets = {sequence: 0 for sequence in by_sequence}
    sequences = sorted(by_sequence)
    while len(selected) < count:
        progressed = False
        for sequence in sequences:
            offset = offsets[sequence]
            if offset >= len(by_sequence[sequence]):
                continue
            row = dict(by_sequence[sequence][offset])
            row.pop("_labels", None)
            selected.append(row)
            offsets[sequence] += 1
            progressed = True
            if len(selected) == count:
                break
        if not progressed:
            raise RuntimeError("Replay sampler exhausted eligible rows")
    return selected
