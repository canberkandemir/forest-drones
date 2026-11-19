from __future__ import annotations

import torch

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.phase12_pretraining import (
    aggregate_representation_statistics,
    patch_center_foreground_mask,
    pose_recall,
    representation_statistics,
)


def test_patch_center_mask_uses_original_coordinate_scale() -> None:
    mask = patch_center_foreground_mask(2, 3, 16, 2.0, [[3.0, 3.0, 13.0, 6.0]])
    assert mask.tolist() == [[True, True, False], [False, False, False]]


def test_representation_statistics_handles_different_patch_populations() -> None:
    features = torch.tensor([
        [[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]],
        [[[1.0, 0.0], [0.0, 1.0]], [[-1.0, 0.0], [0.0, -1.0]]],
    ])
    mask = torch.tensor([[True, True], [False, False]])
    rows = representation_statistics(features, mask)
    assert len(rows) == 2
    assert rows[0]["foreground_patches"] == 2
    assert rows[0]["background_patches"] == 2
    aggregate = aggregate_representation_statistics([rows, rows[:1]])
    assert aggregate["1"]["images"] == 2
    assert aggregate["2"]["images"] == 1


def test_pose_recall_uses_one_to_one_matching() -> None:
    ground_truth = {1: [
        EvaluationGroundTruth(1, 1, [0, 0, 10, 10], 20, "standing"),
        EvaluationGroundTruth(1, 2, [20, 20, 30, 30], 40, "lying"),
    ]}
    predictions = {1: [
        EvaluationPrediction(1, [0, 0, 10, 10], 0.9),
        EvaluationPrediction(1, [0, 0, 10, 10], 0.8),
    ]}
    result = pose_recall(ground_truth, predictions, [1], 0.5)
    assert result["standing"]["true_positives"] == 1
    assert result["lying"]["true_positives"] == 0
