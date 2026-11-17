from __future__ import annotations

import numpy as np
import pytest
import torch

from forestpersons.mvr_postprocessing import (
    PostprocessConfig,
    gaussian_soft_nms,
    postprocess_candidate_scores,
)
from forestpersons.thermal_nms import (
    covered_annotation_ids,
    hard_nms_with_suppressors,
    oracle_hard_nms_indices,
    trace_ground_truth_lifecycle,
)


def test_hard_nms_tracks_the_actual_suppressor() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=np.float32)
    scores = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    kept, suppressors = hard_nms_with_suppressors(boxes, scores, 0.5)
    assert kept.tolist() == [0, 2]
    assert suppressors.tolist() == [-1, 0, -1]


def test_gaussian_soft_nms_decays_overlap_and_is_deterministic() -> None:
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8, 0.7], dtype=torch.float32)
    first = gaussian_soft_nms(boxes, scores, sigma=0.5, minimum_score=0.001)
    second = gaussian_soft_nms(boxes, scores, sigma=0.5, minimum_score=0.001)
    assert torch.equal(first[0], second[0])
    assert torch.allclose(first[1], second[1])
    assert first[1][2] < scores[1]


def test_gaussian_postprocessing_preserves_indices_and_rejects_sigma_zero() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
    scores = np.asarray([0.9, 0.8], dtype=np.float32)
    output = postprocess_candidate_scores(
        boxes, scores, PostprocessConfig("gaussian", nms_kind="gaussian_soft", soft_sigma=0.5)
    )
    assert set(output["indices"].tolist()) == {0, 1}
    with pytest.raises(ValueError, match="sigma"):
        postprocess_candidate_scores(
            boxes, scores, PostprocessConfig("bad", nms_kind="gaussian_soft", soft_sigma=0.0)
        )


def test_lifecycle_separates_nms_from_threshold_loss() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [1, 1, 9, 9], [30, 30, 40, 40]], dtype=np.float32)
    scores = np.asarray([0.8, 0.9, 0.4], dtype=np.float32)
    rows = trace_ground_truth_lifecycle(
        boxes,
        scores,
        np.asarray([1, 0, 2]),
        np.asarray([1, 2]),
        [
            {"annotation_id": 1, "visibility": 20, "box": [0, 0, 10, 10]},
            {"annotation_id": 2, "visibility": 40, "box": [30, 30, 40, 40]},
        ],
        nms_iou=0.5,
        operating_threshold=0.5,
    )
    assert rows[0]["stage"] == "hard_nms"
    assert rows[0]["localization_relation"] == "better_localized_candidate_suppressed"
    assert rows[1]["stage"] == "final_threshold"


def test_oracle_is_explicitly_box_selection_only() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=np.float32)
    scores = np.asarray([0.9, 0.8], dtype=np.float32)
    selected = oracle_hard_nms_indices(
        boxes, scores, np.asarray([[1, 1, 9, 9]], dtype=np.float32), np.asarray([0, 1]),
    )
    assert selected.tolist() == [1]
    gt = [{"annotation_id": 7, "box": [1, 1, 9, 9]}]
    assert covered_annotation_ids(boxes[selected], gt, 0.75) == {7}


def test_oracle_uses_explicit_nms_coordinate_boxes() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=np.float32)
    selection_boxes = np.asarray([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    selected = oracle_hard_nms_indices(
        boxes,
        np.asarray([0.9, 0.8], dtype=np.float32),
        np.asarray([[1, 1, 9, 9]], dtype=np.float32),
        np.asarray([0, 1]),
        selection_boxes=selection_boxes,
    )
    assert selected.tolist() == [1, 0]
