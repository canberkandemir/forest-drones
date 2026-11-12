import numpy as np
import torch

from forestpersons.thermal_quality import (
    ThermalProposalQualityPredictor,
    combine_quality_score,
    quality_features,
    quality_nms,
)
from scripts.run_rgbtdroneperson_thermal_quality_pilot import (
    _arm_indices_scores,
    _iou_matrix,
    _select_training_rows,
)


def test_quality_features_follow_raw_flat_indices() -> None:
    fused = torch.arange(1 * 2 * 2 * 2, dtype=torch.float32).reshape(1, 2, 2, 2)
    raw = {
        "flat_indices": np.array([3, 0], dtype=np.int32),
        "boxes": np.array([[0, 0, 10, 10], [10, 10, 20, 20]], dtype=np.float32),
        "class_scores": np.array([0.81, 0.25], dtype=np.float32),
        "centerness_scores": np.array([1.0, 1.0], dtype=np.float32),
    }
    features = quality_features(fused, raw, np.array([0, 1]), 20, 20)
    assert features.shape == (2, 9)
    assert torch.allclose(features[:, -5], torch.tensor([0.9, 0.5]))
    assert torch.allclose(features[0, :2], fused[0, :, 1, 1])
    assert torch.allclose(features[1, :2], fused[0, :, 0, 0])


def test_quality_features_support_empty_proposals() -> None:
    fused = torch.zeros((1, 160, 4, 4))
    raw = {"flat_indices": np.array([], dtype=np.int32), "boxes": np.empty((0, 4), np.float32), "class_scores": np.array([], np.float32), "centerness_scores": np.array([], np.float32)}
    assert quality_features(fused, raw, np.array([], dtype=np.int64), 640, 512).shape == (0, 167)


def test_quality_score_and_nms_use_quality_order() -> None:
    base = torch.tensor([0.8, 0.8, 0.7])
    quality = torch.tensor([0.2, 0.9, 0.8])
    scores = combine_quality_score(base, quality)
    assert scores[1] > scores[2] > scores[0]
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=torch.float32)
    keep = quality_nms(boxes, scores, nms_iou=0.5, max_detections=100)
    assert keep.tolist() == [1, 2]


def test_quality_predictor_has_finite_gradients() -> None:
    predictor = ThermalProposalQualityPredictor(input_dim=9, hidden_dim=4)
    features = torch.randn(5, 9)
    targets = torch.linspace(0, 1, 5)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(predictor(features), targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in predictor.parameters())


def test_quality_iou_targets_and_training_selection_are_deterministic() -> None:
    boxes = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [30, 30, 40, 40]], dtype=np.float32)
    matrix = _iou_matrix(boxes, [[0, 0, 10, 10]])
    assert np.allclose(matrix[:, 0], [1.0, 25 / 175, 0.0])
    features = torch.arange(27, dtype=torch.float32).reshape(3, 9)
    selected_a = _select_training_rows(features, matrix[:, 0], np.zeros(3, dtype=bool), seed=7)
    selected_b = _select_training_rows(features, matrix[:, 0], np.zeros(3, dtype=bool), seed=7)
    assert torch.equal(selected_a[0], selected_b[0])
    assert torch.equal(selected_a[1], selected_b[1])


def test_arm_scoring_preserves_boxes_and_changes_only_order() -> None:
    raw = {
        "boxes": np.array([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=np.float32),
        "class_scores": np.array([0.81, 0.64, 0.49], dtype=np.float32),
        "centerness_scores": np.ones(3, dtype=np.float32),
    }
    top = np.array([0, 1, 2])
    original = np.array([0, 2])
    quality = np.array([0.2, 0.95, 0.8], dtype=np.float32)
    original_indices, _ = _arm_indices_scores("original", raw, top, original, quality)
    rerank_indices, _ = _arm_indices_scores("quality_rerank", raw, top, original, quality)
    quality_nms_indices, _ = _arm_indices_scores("quality_nms", raw, top, original, quality)
    assert original_indices.tolist() == [0, 2]
    assert rerank_indices.tolist() == [2, 0]
    assert quality_nms_indices.tolist() == [1, 2]
