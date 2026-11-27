from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F

from forestpersons.dinov3_detector import PreprocessInfo, build_fcos_targets_with_visibility
from forestpersons.visibility_training import (
    load_visibility_loss_plan,
    normalized_positive_weights,
    visibility_weighted_sigmoid_focal_loss,
)


def plan(tmp_path):
    path = tmp_path / "visibility_loss.json"
    path.write_text(json.dumps({
        "visibility_weights": {"20": 2.0, "40": 1.5, "70": 1.0, "100": 1.0},
        "missing_visibility_weight": 1.0,
    }))
    return load_visibility_loss_plan(path)


def test_fcos_visibility_follows_final_smallest_area_owner() -> None:
    info = PreprocessInfo(64, 64, 64, 64, 1.0, 4, 4)
    ground_truth = [
        {"box": [0.0, 0.0, 64.0, 64.0], "visibility_level": 100},
        {"box": [20.0, 20.0, 44.0, 44.0], "visibility_level": 20},
    ]
    classification, _, _, positive, visibility, stats = build_fcos_targets_with_visibility(
        ground_truth, info
    )
    assert torch.equal(classification.bool(), positive)
    assert stats["multi_gt_overwrites"] == 4
    assert torch.all(visibility[1:3, 1:3] == 20)
    assert torch.all(visibility[positive & (visibility != 20)] == 100)
    assert torch.all(visibility[~positive] == -1)


@pytest.mark.parametrize("shape", [(2, 3), (4, 5)])
def test_positive_weights_normalize_across_different_grid_sizes(tmp_path, shape) -> None:
    targets = torch.zeros(shape)
    targets.reshape(-1)[:3] = 1
    visibility = torch.full(shape, -1, dtype=torch.int16)
    visibility.reshape(-1)[:3] = torch.tensor([20, 40, 100], dtype=torch.int16)
    weights, stats = normalized_positive_weights(
        targets, visibility, plan(tmp_path), positive_normalizer=1.5
    )
    assert weights[targets == 0].eq(1).all()
    assert weights[targets == 1].mean().item() == pytest.approx(1.0)
    assert stats["raw_positive_mean"] == pytest.approx(1.5)
    assert stats["effective_positive_mean"] == pytest.approx(1.0)


def test_global_normalizer_does_not_cancel_single_visibility_image(tmp_path) -> None:
    targets = torch.tensor([1.0, 1.0, 0.0])
    visibility = torch.tensor([20, 20, -1], dtype=torch.int16)
    weights, _ = normalized_positive_weights(
        targets, visibility, plan(tmp_path), positive_normalizer=1.375
    )
    assert weights[targets == 1].mean().item() == pytest.approx(2.0 / 1.375)


def test_weighted_focal_preserves_background_and_has_finite_gradients(tmp_path) -> None:
    logits = torch.tensor([0.2, -0.4, 0.7, -1.0], requires_grad=True)
    targets = torch.tensor([1.0, 1.0, 0.0, 0.0])
    visibility = torch.tensor([20, 100, -1, -1], dtype=torch.int16)
    weighted, unweighted, _ = visibility_weighted_sigmoid_focal_loss(
        logits, targets, visibility, plan(tmp_path), alpha=0.75, gamma=2.0
    )
    weighted.backward()
    assert torch.isfinite(weighted) and torch.isfinite(unweighted)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    weights, _ = normalized_positive_weights(targets, visibility, plan(tmp_path))
    assert weights[2:].tolist() == [1.0, 1.0]


def test_missing_visibility_uses_fallback_and_disabled_plan_is_identity(tmp_path) -> None:
    targets = torch.tensor([1.0, 1.0, 0.0])
    visibility = torch.tensor([-1, 20, -1], dtype=torch.int16)
    weights, _ = normalized_positive_weights(targets, visibility, plan(tmp_path))
    assert weights[0] < weights[1]
    disabled = load_visibility_loss_plan(None)
    identity, _ = normalized_positive_weights(targets, visibility, disabled)
    assert identity.eq(1).all()


def test_disabled_weighting_exactly_preserves_canonical_focal_loss() -> None:
    logits = torch.tensor([0.3, -0.8, 1.2])
    targets = torch.tensor([1.0, 0.0, 1.0])
    visibility = torch.tensor([20, -1, 100], dtype=torch.int16)
    weighted, unweighted, _ = visibility_weighted_sigmoid_focal_loss(
        logits,
        targets,
        visibility,
        load_visibility_loss_plan(None),
        alpha=0.75,
        gamma=2.0,
    )
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    p_t = probabilities * targets + (1 - probabilities) * (1 - targets)
    alpha_t = 0.75 * targets + 0.25 * (1 - targets)
    canonical = (alpha_t * (1 - p_t).pow(2.0) * bce).mean()
    assert torch.equal(weighted, canonical)
    assert torch.equal(unweighted, canonical)
