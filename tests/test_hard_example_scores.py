from __future__ import annotations

import pytest

from scripts.build_mvr_hard_example_scores import image_difficulty


def score(gt, predictions):
    return image_difficulty(
        gt, predictions, match_iou=0.50, positive_confidence=0.55,
        negative_confidence=0.30,
        miss_weight=1.25, localization_weight=0.50, negative_weight=0.50,
        negative_cap=3, maximum_weight=3.0,
    )


def test_missed_positive_receives_more_weight_than_easy_match() -> None:
    gt = [[0.0, 0.0, 10.0, 10.0]]
    easy = score(gt, [{"box": [0.0, 0.0, 10.0, 10.0], "score": 0.9}])
    missed = score(gt, [])
    assert easy["matched"] == 1
    assert missed["missed"] == 1
    assert missed["sampling_weight"] > easy["sampling_weight"]


def test_difficult_negative_weight_is_capped() -> None:
    predictions = [
        {"box": [float(index), 20.0, float(index + 1), 21.0], "score": 0.9}
        for index in range(20)
    ]
    result = score([], predictions)
    assert result["difficult_negatives"] == 20
    assert result["sampling_weight"] <= 3.0


def test_localization_deficit_is_finite_for_partial_overlap() -> None:
    result = score(
        [[0.0, 0.0, 10.0, 10.0]],
        [{"box": [5.0, 0.0, 15.0, 10.0], "score": 0.8}],
    )
    assert result["mean_best_iou"] == pytest.approx(1.0 / 3.0)
    assert 1.0 < result["sampling_weight"] <= 3.0


def test_low_confidence_person_candidate_remains_a_miss_not_a_negative() -> None:
    result = score(
        [[0.0, 0.0, 10.0, 10.0]],
        [{"box": [0.0, 0.0, 10.0, 10.0], "score": 0.40}],
    )
    assert result["missed"] == 1
    assert result["difficult_negatives"] == 0
