from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from forestpersons.training_sampling import (
    deterministic_epoch_indices,
    exposure_statistics,
    load_sampling_plan,
    visibility_sampling_weight,
)


def annotation(visibility: int | None) -> dict:
    return {"metadata": {"visibility_level": visibility}} if visibility is not None else {}


def sample(image_id: int, visibilities: list[int | None]) -> SimpleNamespace:
    return SimpleNamespace(
        image_id=image_id,
        file_name=f"scene/{image_id}.jpg",
        annotations=[annotation(value) for value in visibilities],
    )


def test_mixed_visibility_uses_maximum_not_sum() -> None:
    weights = {20: 2.0, 40: 1.5, 70: 1.0, 100: 1.0}
    assert visibility_sampling_weight([annotation(20), annotation(100)], weights) == 2.0
    assert visibility_sampling_weight([annotation(40), annotation(40)], weights) == 1.5


def test_missing_visibility_uses_documented_fallback() -> None:
    assert visibility_sampling_weight([annotation(None)], {20: 2.0}, 1.25) == 1.25
    assert visibility_sampling_weight([], {20: 2.0}, 1.25) == 1.25


def test_weighted_sampling_is_reproducible_and_changes_exposure(tmp_path) -> None:
    samples = [sample(1, [20]), sample(2, [100])]
    config = tmp_path / "visibility.json"
    config.write_text(json.dumps({
        "strategy": "visibility", "draws_per_epoch": 200,
        "visibility_weights": {"20": 4.0, "40": 1.0, "70": 1.0, "100": 1.0},
    }))
    plan = load_sampling_plan(config, samples, tmp_path)
    first = deterministic_epoch_indices(2, 17, 1, plan)
    second = deterministic_epoch_indices(2, 17, 1, plan)
    assert first.tolist() == second.tolist()
    assert first.tolist().count(0) > first.tolist().count(1)
    exposure = exposure_statistics(samples, first.tolist())
    assert exposure["draws"] == 200
    assert exposure["image_exposures_by_visibility"]["20"] > exposure["image_exposures_by_visibility"]["100"]


def test_hard_scores_must_exactly_match_training_manifest(tmp_path) -> None:
    samples = [sample(1, [20]), sample(2, [100])]
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"images": [
        {"image_id": 1, "file_name": "scene/1.jpg", "sampling_weight": 2.0},
        {"image_id": 99, "file_name": "val/99.jpg", "sampling_weight": 3.0},
    ]}))
    config = tmp_path / "hard.json"
    config.write_text(json.dumps({
        "strategy": "hard", "draws_per_epoch": 2, "hard_scores": "scores.json",
    }))
    with pytest.raises(ValueError, match="exactly match training manifest"):
        load_sampling_plan(config, samples, tmp_path)
