from __future__ import annotations

import numpy as np
import torch

from forestpersons.thermal_quality_prediction import (
    FEATURE_NAMES,
    FeatureStandardizer,
    LinearQualityPredictor,
    MLPQualityPredictor,
    binary_auc,
    candidate_features,
    combine_quality_score,
    maximum_iou_targets,
    pairwise_inversion_accuracy,
    select_balanced_rows,
)
from scripts.prepare_forestpersons_ir_phase8b_quality_data import choose_evenly, sequence
from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from scripts.run_forestpersons_ir_phase8b_quality import (
    CandidateRows,
    false_positive_attribution,
    predictor_diagnostics,
)


def test_candidate_features_are_finite_and_inference_only() -> None:
    boxes = np.asarray([[0, 0, 10, 20], [1, 1, 11, 21], [30, 20, 40, 40]], dtype=np.float32)
    features = candidate_features(
        boxes,
        np.asarray([0.81, 0.64, 0.25], dtype=np.float32),
        np.asarray([1.0, 0.81, 1.0], dtype=np.float32),
        40,
        40,
    )
    assert features.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert features[0, FEATURE_NAMES.index("maximum_neighbor_iou")] > 0.7
    assert features[2, FEATURE_NAMES.index("neighbor_count_iou50")] == 0.0


def test_iou_targets_and_background_balancing_are_deterministic() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [5, 5, 15, 15], [30, 30, 40, 40]], dtype=np.float32)
    targets = maximum_iou_targets(boxes, np.asarray([[0, 0, 10, 10]], dtype=np.float32))
    assert np.allclose(targets, [1.0, 25.0 / 175.0, 0.0])
    scores = np.asarray([0.8, 0.7, 0.9], dtype=np.float32)
    first = select_balanced_rows(targets, scores)
    second = select_balanced_rows(targets, scores)
    assert np.array_equal(first, second)
    assert set(first.tolist()) == {0, 1, 2}
    assert np.array_equal(maximum_iou_targets(boxes, np.empty((0, 4))), np.zeros(3))


def test_predictors_train_and_checkpoint_without_changing_output_range(tmp_path) -> None:
    features = torch.randn(12, len(FEATURE_NAMES))
    targets = torch.linspace(0.0, 1.0, 12)
    standardizer = FeatureStandardizer.fit(features)
    for model in (LinearQualityPredictor(), MLPQualityPredictor(hidden_dim=8)):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(standardizer.transform(features)), targets,
        )
        loss.backward()
        assert torch.isfinite(loss)
        assert all(parameter.grad is not None for parameter in model.parameters())
        path = tmp_path / f"{type(model).__name__}.pt"
        torch.save(model.state_dict(), path)
        clone = type(model)() if isinstance(model, LinearQualityPredictor) else MLPQualityPredictor(hidden_dim=8)
        clone.load_state_dict(torch.load(path, weights_only=True))
        probability = torch.sigmoid(clone(standardizer.transform(features)))
        assert torch.all((probability >= 0.0) & (probability <= 1.0))


def test_quality_score_and_pairwise_ranking_prefer_better_localized_box() -> None:
    base = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    quality = np.asarray([0.2, 0.9, 0.8], dtype=np.float32)
    combined = combine_quality_score(base, quality, 0.5)
    assert combined[1] > combined[0]
    boxes = [np.asarray([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=np.float32)]
    result = pairwise_inversion_accuracy(
        boxes,
        [base],
        [np.asarray([0.5, 0.9, 0.0], dtype=np.float32)],
        [quality],
    )
    assert result == {"pairs": 1, "correct": 1, "ties": 0, "accuracy": 1.0}
    assert binary_auc(np.asarray([False, True]), np.asarray([0.1, 0.9])) == 1.0


def test_diagnostics_preserve_variable_per_image_candidate_boundaries() -> None:
    rows = CandidateRows(
        features=torch.zeros((5, len(FEATURE_NAMES))),
        targets=torch.tensor([0.2, 0.8, 0.0, 0.9, 0.1]),
        selected_features=torch.zeros((5, len(FEATURE_NAMES))),
        selected_targets=torch.tensor([0.2, 0.8, 0.0, 0.9, 0.1]),
        boxes_by_image=[
            np.asarray([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32),
            np.asarray([[20, 20, 30, 30], [21, 21, 31, 31], [50, 50, 60, 60]], dtype=np.float32),
        ],
        base_by_image=[np.asarray([0.9, 0.8]), np.asarray([0.9, 0.8, 0.1])],
        targets_by_image=[np.asarray([0.2, 0.8]), np.asarray([0.0, 0.9, 0.1])],
        candidate_counts=[2, 3],
        image_ids=[1, 2],
        statistics={},
    )
    diagnostics = predictor_diagnostics(rows, np.asarray([0.1, 0.9, 0.1, 0.9, 0.1]))
    assert diagnostics["pairwise_inversion"]["pairs"] == 2
    assert diagnostics["pairwise_inversion"]["accuracy"] == 1.0


def test_quality_split_selection_is_sequence_balanced_and_deterministic() -> None:
    rows = [
        {"image_id": index, "file_name": f"{seq}_thermal/frame_{index:03d}.jpg"}
        for index, seq in enumerate(("045", "045", "046", "046", "059", "059"), 1)
    ]
    first = choose_evenly(rows, {"045", "046"}, 4)
    second = choose_evenly(rows, {"045", "046"}, 4)
    assert first == second
    assert {sequence(row["file_name"]) for row in first} == {"045", "046"}
    assert not ({int(row["image_id"]) for row in first} & {5, 6})


def test_false_positive_attribution_separates_duplicates_from_background() -> None:
    gt = {1: [EvaluationGroundTruth(1, 1, [0, 0, 10, 10], 40, "standing")]}
    predictions = {1: [
        EvaluationPrediction(1, [0, 0, 10, 10], 0.9),
        EvaluationPrediction(1, [0, 0, 10, 10], 0.8),
        EvaluationPrediction(1, [30, 30, 40, 40], 0.7),
    ]}
    assert false_positive_attribution(gt, predictions, [1], 0.5) == {
        "duplicate_false_positives": 1,
        "background_false_positives": 1,
    }
