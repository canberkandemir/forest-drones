"""ForestBelongings metadata audit and conservative confusion attribution."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any


EXPECTED_CATEGORIES = {
    1: "person",
    2: "clothes",
    3: "hat",
    4: "gloves",
    5: "bag",
    6: "shoes",
    7: "etc",
}
BELONGING_CATEGORIES = frozenset(EXPECTED_CATEGORIES.values()) - {"person"}


def load_coco(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not all(key in payload for key in ("images", "annotations", "categories")):
        raise ValueError(f"incomplete COCO payload: {path}")
    categories = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
    if categories != EXPECTED_CATEGORIES:
        raise ValueError(f"unexpected ForestBelongings categories: {categories}")
    return payload


def sequence_id(image: Mapping[str, Any]) -> str:
    parts = Path(str(image["file_name"])).parts
    if len(parts) < 2:
        raise ValueError(f"image path lacks sequence directory: {image['file_name']}")
    return parts[0]


def acquisition_group(sequence: str) -> str:
    """Return a conservative scene/acquisition descriptor from a sequence ID.

    Recent ETRI names expose date, terrain, time, team and spot.  A final
    repetition suffix is removed.  Legacy FPV names do not expose a spot, so
    all sequences from the same date and terrain are kept in one conservative
    group rather than claiming scene independence.
    """

    descriptor = re.sub(r"^\d+_", "", sequence)
    if descriptor.startswith("FPV_"):
        match = re.search(r"_(20\d{6})_([^_]+)$", descriptor)
        if not match:
            raise ValueError(f"cannot parse legacy acquisition: {sequence}")
        return f"legacy_{match.group(1)}_{match.group(2).lower()}"
    descriptor = re.sub(r"_(\d+)$", "", descriptor)
    return descriptor.lower()


def _valid_xywh(box: Sequence[Any], width: int, height: int) -> bool:
    if len(box) != 4:
        return False
    try:
        x, y, w, h = (float(value) for value in box)
    except (TypeError, ValueError):
        return False
    return (
        all(math.isfinite(value) for value in (x, y, w, h))
        and w > 0
        and h > 0
        and x >= 0
        and y >= 0
        and x + w <= width + 1e-6
        and y + h <= height + 1e-6
    )


def audit_coco(payload: Mapping[str, Any]) -> dict[str, Any]:
    images = payload["images"]
    annotations = payload["annotations"]
    image_by_id = {int(item["id"]): item for item in images}
    if len(image_by_id) != len(images):
        raise ValueError("duplicate image IDs")
    filenames = [str(item["file_name"]) for item in images]
    categories = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
    counts: Counter[str] = Counter()
    scored: Counter[str] = Counter()
    crowd: Counter[str] = Counter()
    category_image_ids: defaultdict[str, set[int]] = defaultdict(set)
    areas: defaultdict[str, list[float]] = defaultdict(list)
    invalid_boxes = 0
    missing_image_references = 0
    annotated_images: set[int] = set()
    for annotation in annotations:
        image = image_by_id.get(int(annotation["image_id"]))
        if image is None:
            missing_image_references += 1
            continue
        category = categories.get(int(annotation["category_id"]))
        if category is None:
            raise ValueError(f"unknown category ID: {annotation['category_id']}")
        counts[category] += 1
        annotated_images.add(int(annotation["image_id"]))
        category_image_ids[category].add(int(annotation["image_id"]))
        if not _valid_xywh(annotation["bbox"], int(image["width"]), int(image["height"])):
            invalid_boxes += 1
            continue
        if int(annotation.get("iscrowd", 0)):
            crowd[category] += 1
        else:
            scored[category] += 1
            areas[category].append(float(annotation["bbox"][2]) * float(annotation["bbox"][3]))
    return {
        "images": len(images),
        "annotations": len(annotations),
        "sequences": len({sequence_id(item) for item in images}),
        "acquisition_groups": len({acquisition_group(sequence_id(item)) for item in images}),
        "dimensions": dict(Counter(f"{item['width']}x{item['height']}" for item in images)),
        "category_boxes_all": dict(counts),
        "category_boxes_scored": dict(scored),
        "category_boxes_crowd": dict(crowd),
        "category_images": {
            category: len(image_ids)
            for category, image_ids in sorted(category_image_ids.items())
        },
        "category_median_area_px2": {
            category: median(values) for category, values in sorted(areas.items()) if values
        },
        "images_without_any_annotation": len(images) - len(annotated_images),
        "duplicate_filenames": len(filenames) - len(set(filenames)),
        "missing_image_references": missing_image_references,
        "invalid_boxes": invalid_boxes,
    }


def build_evaluation_manifest(
    train: Mapping[str, Any], validation: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a frozen validation manifest and mark conservative group overlap."""

    train_groups = {acquisition_group(sequence_id(item)) for item in train["images"]}
    records: list[dict[str, Any]] = []
    overlapping_groups: set[str] = set()
    for image in sorted(validation["images"], key=lambda item: str(item["file_name"])):
        sequence = sequence_id(image)
        group = acquisition_group(sequence)
        overlaps_train = group in train_groups
        if overlaps_train:
            overlapping_groups.add(group)
        records.append(
            {
                "image_id": int(image["id"]),
                "file_name": str(image["file_name"]),
                "width": int(image["width"]),
                "height": int(image["height"]),
                "official_split": "val",
                "sequence_id": sequence,
                "acquisition_group": group,
                "primary_evaluation_eligible": not overlaps_train,
                "exclusion_reason": "acquisition_group_overlaps_train" if overlaps_train else None,
            }
        )
    summary = {
        "records": len(records),
        "eligible_records": sum(item["primary_evaluation_eligible"] for item in records),
        "excluded_records": sum(not item["primary_evaluation_eligible"] for item in records),
        "validation_sequences": len({item["sequence_id"] for item in records}),
        "validation_acquisition_groups": len({item["acquisition_group"] for item in records}),
        "overlapping_acquisition_groups": sorted(overlapping_groups),
    }
    return records, summary


def _xyxy(box: Sequence[Any]) -> list[float]:
    values = [float(value) for value in box]
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError("box must contain four finite xyxy coordinates")
    if values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError("box must have positive area")
    return values


def box_iou(first: Sequence[Any], second: Sequence[Any]) -> float:
    a, b = _xyxy(first), _xyxy(second)
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def attribute_person_predictions(
    predictions: Iterable[Mapping[str, Any]],
    person_boxes: Iterable[Sequence[Any]],
    belongings: Iterable[Mapping[str, Any]],
    ignore_boxes: Iterable[Sequence[Any]],
    *,
    person_iou: float = 0.5,
    belonging_iou: float = 0.3,
    ignore_iou: float = 0.5,
) -> list[dict[str, Any]]:
    """Conservatively attribute one image's person predictions.

    Belonging overlaps remain review candidates.  They are never promoted to
    confirmed false positives without an explicit external review label.
    """

    persons = [_xyxy(box) for box in person_boxes]
    ignores = [_xyxy(box) for box in ignore_boxes]
    belonging_rows = [
        {**item, "box": _xyxy(item["box"]), "category": str(item["category"])}
        for item in belongings
    ]
    if any(item["category"] not in BELONGING_CATEGORIES for item in belonging_rows):
        raise ValueError("belonging attribution received a non-belonging category")
    ordered = sorted(
        ({**item, "box": _xyxy(item["box"]), "score": float(item["score"])} for item in predictions),
        key=lambda item: item["score"],
        reverse=True,
    )
    if any(not 0.0 <= item["score"] <= 1.0 for item in ordered):
        raise ValueError("prediction scores must be in [0, 1]")
    matched_people: set[int] = set()
    result: list[dict[str, Any]] = []
    for prediction in ordered:
        person_candidates = [
            (box_iou(prediction["box"], box), index)
            for index, box in enumerate(persons)
            if index not in matched_people
        ]
        best_person = max(person_candidates, default=(0.0, -1))
        if best_person[0] >= person_iou:
            matched_people.add(best_person[1])
            result.append({**prediction, "outcome": "person_tp", "overlap_iou": best_person[0]})
            continue
        best_ignore = max((box_iou(prediction["box"], box) for box in ignores), default=0.0)
        if best_ignore >= ignore_iou:
            result.append({**prediction, "outcome": "ignored_region", "overlap_iou": best_ignore})
            continue
        candidates = [
            (box_iou(prediction["box"], item["box"]), item)
            for item in belonging_rows
        ]
        best_iou, best_belonging = max(candidates, key=lambda row: row[0], default=(0.0, {}))
        if best_iou >= belonging_iou:
            width = best_belonging["box"][2] - best_belonging["box"][0]
            height = best_belonging["box"][3] - best_belonging["box"][1]
            result.append(
                {
                    **prediction,
                    "outcome": "belonging_overlap_requires_review",
                    "belonging_category": best_belonging["category"],
                    "belonging_annotation_id": best_belonging.get("annotation_id"),
                    "belonging_area_px2": width * height,
                    "overlap_iou": best_iou,
                }
            )
        else:
            result.append({**prediction, "outcome": "ambiguous_or_other", "overlap_iou": 0.0})
    return result


def hard_negative_labels(attributions: Iterable[Mapping[str, Any]]) -> list[int]:
    """Create labels only after explicit manual review resolved ambiguity."""

    labels: list[int] = []
    for item in attributions:
        review = item.get("review_status")
        if item.get("outcome") == "person_tp":
            labels.append(1)
        elif item.get("outcome") == "belonging_overlap_requires_review":
            if review != "confirmed_belonging_no_person":
                raise ValueError("unreviewed belonging overlap cannot become a hard negative")
            labels.append(0)
    return labels


def summarize_attributions(
    rows: Iterable[Mapping[str, Any]], *, images: int, person_ground_truth: int,
    belonging_object_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Summarize conservative outcomes without relabeling candidates as FPs."""

    records = list(rows)
    outcomes = Counter(str(item["outcome"]) for item in records)
    categories: dict[str, dict[str, Any]] = {}
    for category in sorted(BELONGING_CATEGORIES):
        selected = [
            item
            for item in records
            if item.get("outcome") == "belonging_overlap_requires_review"
            and item.get("belonging_category") == category
        ]
        scores = [float(item["score"]) for item in selected]
        object_ids = {
            int(item["belonging_annotation_id"])
            for item in selected if item.get("belonging_annotation_id") is not None
        }
        evaluated_objects = (
            int(belonging_object_counts.get(category, 0)) if belonging_object_counts else None
        )
        size_counts = Counter()
        for item in selected:
            area = float(item.get("belonging_area_px2", 0.0))
            size_counts["small" if area < 32**2 else "medium" if area < 96**2 else "large"] += 1
        categories[category] = {
            "evaluated_objects": evaluated_objects,
            "candidate_overlaps": len(selected),
            "unique_overlapped_objects": len(object_ids) if object_ids else None,
            "unique_object_overlap_fraction": (
                len(object_ids) / evaluated_objects if object_ids and evaluated_objects else None
            ),
            "mean_confidence": sum(scores) / len(scores) if scores else None,
            "median_confidence": median(scores) if scores else None,
            "maximum_confidence": max(scores) if scores else None,
            "candidate_overlaps_by_object_size": dict(size_counts),
        }
    true_positives = outcomes.get("person_tp", 0)
    return {
        "images": int(images),
        "person_ground_truth": int(person_ground_truth),
        "person_true_positives": true_positives,
        "person_false_negatives": max(0, int(person_ground_truth) - true_positives),
        "person_recall": true_positives / person_ground_truth if person_ground_truth else None,
        "outcomes": dict(outcomes),
        "belonging_overlap_candidates_by_class": categories,
        "confirmed_belonging_false_positives": None,
        "confirmed_fp_note": "requires manual person/ambiguity review",
    }
