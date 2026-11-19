from __future__ import annotations

import pytest

from forestpersons.robustness import (
    aggregate_binary_recall,
    annotation_metadata,
    wilson_interval,
)


def test_wilson_interval_and_invalid_counts() -> None:
    interval = wilson_interval(8, 10)
    assert interval is not None
    assert interval[0] < 0.8 < interval[1]
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_aggregate_binary_recall_uses_supported_groups_only() -> None:
    rows = [
        {"pose": "lying", "a": True, "b": False},
        {"pose": "lying", "a": False, "b": True},
        {"pose": "unknown", "a": True, "b": True},
    ]
    result = aggregate_binary_recall(rows, "pose", ("a", "b"))
    assert set(result) == {"lying"}
    assert result["lying"]["ground_truth"] == 2
    assert result["lying"]["models"]["a"]["recall"] == 0.5
    assert result["lying"]["models"]["b"]["true_positives"] == 1


def test_annotation_metadata_prefers_explicit_values_and_falls_back_to_category() -> None:
    explicit = annotation_metadata(
        {"pose": "lying", "visibility_level": 20},
        {"file_name": "055_scene/frame.jpg", "metadata": {"season": "summer"}},
        "standing_100",
    )
    assert explicit["pose"] == "lying"
    assert explicit["visibility"] == 20
    assert explicit["season"] == "summer"
    assert explicit["sequence"] == "055_scene"
    fallback = annotation_metadata(
        {"attributes": {"camera": "See3CAM"}},
        {"file_name": "009_scene/frame.jpg"},
        "sitting_70",
    )
    assert fallback["pose"] == "sitting"
    assert fallback["visibility"] == 70
    assert fallback["camera"] == "See3CAM"
