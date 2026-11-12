from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from scripts.train_dinov3_detector_head import (
    aligned_iou_from_ltrb,
    fcos_centerness_loss,
)
from scripts.evaluate_mvr_sampling_experiment import raw_candidate_diagnostics, spearman


def test_aligned_iou_targets_identical_partial_and_disjoint() -> None:
    target = torch.tensor(
        [[2.0, 3.0, 4.0, 5.0], [2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 1.0, 1.0]]
    )
    pred = torch.tensor(
        [[2.0, 3.0, 4.0, 5.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]]
    )
    iou = aligned_iou_from_ltrb(pred, target)
    assert torch.allclose(iou[0], torch.tensor(1.0))
    assert torch.allclose(iou[1], torch.tensor(0.25))
    assert torch.allclose(iou[2], torch.tensor(0.0))


def test_geometry_mode_is_exact_historical_bce() -> None:
    logits = torch.tensor([[0.2, -0.5], [1.0, 0.0]], requires_grad=True)
    geometric = torch.tensor([[0.3, 0.8], [0.6, 0.1]])
    mask = torch.tensor([[True, False], [True, True]])
    raw_box = torch.zeros((2, 2, 4), requires_grad=True)
    box_targets = torch.ones((2, 2, 4))

    loss, stats = fcos_centerness_loss(
        logits, geometric, raw_box, box_targets, mask, target_type="geometry"
    )
    expected = F.binary_cross_entropy_with_logits(logits[mask], geometric[mask])
    assert torch.equal(loss, expected)
    assert stats["count"] == 3


def test_predicted_iou_target_is_detached_and_updates_only_centerness() -> None:
    logits = torch.zeros((2, 2), requires_grad=True)
    raw_box = torch.zeros((2, 2, 4), requires_grad=True)
    box_targets = torch.ones((2, 2, 4))
    geometric = torch.full((2, 2), 0.25)
    mask = torch.tensor([[True, False], [False, True]])

    loss, stats = fcos_centerness_loss(
        logits, geometric, raw_box, box_targets, mask, target_type="predicted_iou"
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert stats["count"] == 2
    assert 0.0 <= float(stats["mean"]) <= 1.0
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert raw_box.grad is None


def test_centerness_quality_target_is_zero_safe_and_validated() -> None:
    logits = torch.randn((2, 3), requires_grad=True)
    raw_box = torch.zeros((2, 3, 4), requires_grad=True)
    targets = torch.ones((2, 3, 4))
    geometric = torch.zeros((2, 3))
    empty = torch.zeros((2, 3), dtype=torch.bool)
    loss, stats = fcos_centerness_loss(
        logits, geometric, raw_box, targets, empty, target_type="predicted_iou"
    )
    loss.backward()
    assert float(loss.detach()) == 0.0
    assert stats == {"mean": 0.0, "min": 0.0, "max": 0.0, "count": 0}
    assert logits.grad is not None and torch.count_nonzero(logits.grad) == 0

    with pytest.raises(ValueError, match="Unsupported centerness target"):
        fcos_centerness_loss(
            logits, geometric, raw_box, targets, ~empty, target_type="unknown"
        )


def test_raw_diagnostics_separate_fixed_box_coverage_from_score_ranking() -> None:
    class Annotation:
        box = [0.0, 0.0, 10.0, 10.0]

    raw = {
        "boxes": torch.tensor(
            [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 5.0, 5.0], [20.0, 20.0, 30.0, 30.0]]
        ).numpy(),
        "class_scores": torch.tensor([0.2, 0.9, 0.8]).numpy(),
        "centerness_scores": torch.tensor([0.2, 0.9, 0.8]).numpy(),
    }
    result = raw_candidate_diagnostics(raw, [Annotation()], topk=2)
    assert result["best_gt_ious"] == [1.0]
    assert result["topk_best_gt_ious"] == [0.25]
    assert result["topk_ious"] == [0.25, 0.0]
    assert spearman(result["topk_scores"], result["topk_ious"]) == pytest.approx(1.0)
