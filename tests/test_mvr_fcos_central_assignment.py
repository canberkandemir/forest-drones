from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from forestpersons.dinov3_detector import (
    PreprocessInfo,
    build_fcos_targets,
    build_fcos_targets_with_regression_mask,
)
from scripts.train_dinov3_detector_head import fcos_box_loss


def info64() -> PreprocessInfo:
    return PreprocessInfo(64, 64, 64, 64, 1.0, 4, 4)


def gt(box: list[float]) -> dict:
    return {"box": box, "visibility_level": 20, "pose": "standing"}


def test_central_top4_preserves_classification_and_selects_nearest_cells() -> None:
    ground_truth = [gt([0.0, 0.0, 64.0, 64.0])]
    original = build_fcos_targets(ground_truth, info64())
    classification, boxes, centerness, positive, regression, stats = (
        build_fcos_targets_with_regression_mask(
            ground_truth, info64(), regression_topk_per_gt=4
        )
    )

    assert torch.equal(classification, original[0])
    assert torch.equal(boxes, original[1])
    assert torch.equal(centerness, original[2])
    assert torch.equal(positive, original[3])
    assert positive.sum().item() == 9
    assert regression.sum().item() == 4
    assert stats["regression_positive_cells"] == 4
    expected = torch.zeros((4, 4), dtype=torch.bool)
    expected[1:3, 1:3] = True
    assert torch.equal(regression, expected)


def test_central_top4_uses_final_smallest_area_ownership() -> None:
    ground_truth = [
        gt([0.0, 0.0, 64.0, 64.0]),
        gt([20.0, 20.0, 44.0, 44.0]),
    ]
    _, _, _, positive, regression, stats = build_fcos_targets_with_regression_mask(
        ground_truth, info64(), regression_topk_per_gt=4
    )

    assert stats["multi_gt_overwrites"] == 4
    assert regression.sum().item() == 8
    assert torch.all(regression <= positive)


def test_central_top4_preserves_all_locations_when_gt_has_fewer_than_four() -> None:
    _, _, _, positive, regression, stats = build_fcos_targets_with_regression_mask(
        [gt([1.0, 1.0, 5.0, 5.0])], info64(), regression_topk_per_gt=4
    )
    assert stats["center_fallbacks"] == 1
    assert positive.sum().item() == regression.sum().item() == 1
    assert torch.equal(positive, regression)


def test_regression_mask_limits_box_and_centerness_gradients() -> None:
    _, targets, centerness, positive, regression, _ = (
        build_fcos_targets_with_regression_mask(
            [gt([0.0, 0.0, 64.0, 64.0])], info64(), regression_topk_per_gt=4
        )
    )
    raw_box = torch.zeros((4, 4, 4), requires_grad=True)
    center_logits = torch.zeros((4, 4), requires_grad=True)
    loss = fcos_box_loss(raw_box, targets, regression) + F.binary_cross_entropy_with_logits(
        center_logits[regression], centerness[regression]
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert raw_box.grad is not None and center_logits.grad is not None
    assert raw_box.grad[regression].abs().sum() > 0
    assert center_logits.grad[regression].abs().sum() > 0
    assert raw_box.grad[positive & ~regression].abs().sum() == 0
    assert center_logits.grad[positive & ~regression].abs().sum() == 0


def test_central_topk_rejects_nonpositive_k() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        build_fcos_targets_with_regression_mask(
            [gt([0.0, 0.0, 64.0, 64.0])], info64(), regression_topk_per_gt=0
        )
