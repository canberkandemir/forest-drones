"""Helpers for attribute-stratified detector robustness analysis."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    """Return a two-sided Wilson score interval for a binomial proportion."""

    if total < 0 or successes < 0 or successes > total:
        raise ValueError("Expected 0 <= successes <= total")
    if total == 0:
        return None
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def aggregate_binary_recall(
    rows: Iterable[dict[str, Any]], group_key: str, model_keys: Iterable[str]
) -> dict[str, dict[str, Any]]:
    """Aggregate per-ground-truth detection outcomes by a verified attribute."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(group_key)
        if value is None or str(value).strip() in {"", "unknown", "<missing>"}:
            continue
        grouped[str(value)].append(row)
    output: dict[str, dict[str, Any]] = {}
    for value, members in sorted(grouped.items()):
        item: dict[str, Any] = {"ground_truth": len(members), "models": {}}
        for model in model_keys:
            true_positives = sum(bool(row[model]) for row in members)
            item["models"][model] = {
                "true_positives": true_positives,
                "false_negatives": len(members) - true_positives,
                "recall": true_positives / len(members),
                "recall_wilson95": wilson_interval(true_positives, len(members)),
            }
        output[value] = item
    return output


def annotation_metadata(
    annotation: dict[str, Any], image: dict[str, Any], category_name: str
) -> dict[str, Any]:
    """Extract only attributes genuinely present in released annotations."""

    attributes = annotation.get("attributes") or {}
    image_metadata = image.get("metadata") or {}
    pose = annotation.get("pose") or attributes.get("pose")
    visibility = annotation.get("visibility_level") or attributes.get("visibility_level")
    if (pose is None or visibility is None) and "_" in category_name:
        candidate_pose, candidate_visibility = category_name.rsplit("_", 1)
        if pose is None and candidate_pose != "unknown":
            pose = candidate_pose
        if visibility is None and candidate_visibility.isdigit() and candidate_visibility != "0":
            visibility = int(candidate_visibility)
    file_name = str(image.get("file_name", ""))
    return {
        "pose": pose,
        "visibility": visibility,
        "season": attributes.get("season") or image_metadata.get("season"),
        "weather": attributes.get("weather") or image_metadata.get("weather"),
        "place": attributes.get("place") or image_metadata.get("place"),
        "camera": attributes.get("camera") or image_metadata.get("camera"),
        "sequence": file_name.split("/", 1)[0] if file_name else None,
    }
