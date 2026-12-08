from __future__ import annotations

import pytest

from forestpersons.error_decomposition import (
    Detection,
    GroundTruth,
    binary_auroc,
    candidate_stage_retention,
    exclusive_prediction_taxonomy,
    ground_truth_coverage,
    score_independent_error_labels,
)


def gt(annotation_id: int, box=(0.0, 0.0, 10.0, 10.0)) -> GroundTruth:
    return GroundTruth(1, annotation_id, box, visibility=20)


def det(index: int, box, score: float) -> Detection:
    return Detection(1, box, score, source_index=index)


def test_exclusive_taxonomy_separates_duplicate_localization_and_background() -> None:
    result = exclusive_prediction_taxonomy(
        [
            det(0, (0, 0, 10, 10), 0.9),
            det(1, (0, 0, 10, 10), 0.8),
            det(2, (5, 0, 15, 10), 0.7),
            det(3, (20, 20, 30, 30), 0.6),
        ],
        [gt(10)],
    )
    assert result["counts"] == {
        "correct": 1,
        "duplicate": 1,
        "localization": 1,
        "background": 1,
        "missed_ground_truth": 0,
    }


def test_confidence_ties_use_stable_source_order() -> None:
    detections = [
        det(5, (0, 0, 10, 10), 0.5),
        det(2, (0, 0, 10, 10), 0.5),
    ]
    rows = exclusive_prediction_taxonomy(detections, [gt(1)])["prediction_rows"]
    assert [(row["source_index"], row["category"]) for row in rows] == [
        (2, "correct"),
        (5, "duplicate"),
    ]


def test_missing_candidate_and_iou_boundary() -> None:
    half_iou = det(0, (0, 0, 5, 10), 0.4)
    rows = ground_truth_coverage([half_iou], [gt(1), GroundTruth(1, 2, (0, 0, 4, 4))])
    assert rows[0]["iou50"] is True
    assert rows[0]["iou75"] is False
    assert rows[1]["best_iou"] == pytest.approx(0.32)
    empty = ground_truth_coverage([], [gt(1)])[0]
    assert empty["best_iou"] == 0.0
    assert empty["width_ratio"] is None


def test_candidate_stage_retention_rejects_non_nested_stages() -> None:
    rows = candidate_stage_retention(
        {"raw": [1, 2, 3], "topk": [1, 3], "nms": [1]},
        ground_truth_ids=[1, 2, 3, 4],
    )
    assert rows[1]["conditional_retention"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        candidate_stage_retention(
            {"raw": [1], "topk": [1, 2]}, ground_truth_ids=[1, 2]
        )


def test_score_independent_labels_and_tie_safe_auroc() -> None:
    detections = [
        det(0, (0, 0, 10, 10), 0.8),
        det(1, (20, 20, 30, 30), 0.8),
        det(2, (30, 30, 40, 40), 0.1),
    ]
    labels = score_independent_error_labels(detections, [gt(1)])
    assert labels == [0, 1, 1]
    assert binary_auroc(labels, [0.2, 0.9, 0.9]) == 1.0
    assert binary_auroc([0, 1], [0.5, 0.5]) == 0.5


def test_single_class_taxonomy_rejects_invalid_iou_configuration() -> None:
    with pytest.raises(ValueError):
        exclusive_prediction_taxonomy([], [], match_iou=0.5, localization_floor=0.5)
