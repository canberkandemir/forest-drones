from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from scripts.train_dinov3_detector_head import (
    fcos_box_loss,
    generalized_iou_loss_from_ltrb,
)
from scripts.train_dinov3_mvr_fcos import measure_box_loss_gradient_norm
from scripts.analyze_mvr_giou_loss_pilot import error_type, geometry


def test_giou_is_zero_for_identical_boxes() -> None:
    boxes = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 0.75, 1.5, 2.5]])
    assert torch.allclose(generalized_iou_loss_from_ltrb(boxes, boxes), torch.tensor(0.0))


def test_giou_matches_centered_nested_box_geometry() -> None:
    prediction = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    target = torch.tensor([[2.0, 2.0, 2.0, 2.0]])
    # The prediction is nested at the same center: IoU=4/16 and GIoU=IoU.
    assert torch.allclose(
        generalized_iou_loss_from_ltrb(prediction, target), torch.tensor(0.75)
    )


def test_default_loss_is_exact_historical_smooth_l1() -> None:
    raw = torch.tensor([[[0.2, -0.3, 0.5, 1.0], [0.0, 0.0, 0.0, 0.0]]])
    targets = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0]]])
    mask = torch.tensor([[True, False]])
    expected = F.smooth_l1_loss(
        torch.log1p(F.softplus(raw[mask])), torch.log1p(targets[mask]), beta=0.25
    )
    assert torch.equal(fcos_box_loss(raw, targets, mask), expected)
    assert torch.equal(fcos_box_loss(raw, targets, mask, "smooth_l1_log"), expected)


def test_pure_giou_has_finite_nonzero_raw_gradients() -> None:
    raw = torch.tensor([[[0.1, -0.4, 0.7, 1.2]]], requires_grad=True)
    targets = torch.tensor([[[1.5, 0.8, 3.0, 2.0]]])
    mask = torch.tensor([[True]])
    loss = fcos_box_loss(raw, targets, mask, "giou")
    loss.backward()
    assert torch.isfinite(loss)
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert torch.count_nonzero(raw.grad) == 4


def test_zero_positive_giou_remains_differentiable() -> None:
    raw = torch.randn(2, 3, 4, requires_grad=True)
    targets = torch.ones_like(raw)
    loss = fcos_box_loss(raw, targets, torch.zeros(2, 3, dtype=torch.bool), "giou")
    loss.backward()
    assert loss.item() == 0.0
    assert raw.grad is not None and torch.count_nonzero(raw.grad) == 0


class _TinyFCOS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.box = nn.Linear(3, 4)


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fcos = _TinyFCOS()

    def forward(self, features: torch.Tensor):
        raw = self.fcos.box(features)
        shape = raw.shape[:-1]
        return torch.zeros(shape), raw, torch.zeros(shape)


def test_training_only_gradient_measurement_is_deterministic() -> None:
    torch.manual_seed(3)
    model = _TinyModel()
    dataset = [
        {
            "features": torch.tensor(
                [[[0.2, 0.4, 0.6], [0.1, 0.3, 0.5]], [[0.7, 0.2, 0.9], [0.4, 0.8, 0.1]]]
            ),
            "boxes": torch.full((2, 2, 4), 2.0 + index),
            "positive": torch.tensor([[True, False], [True, True]]),
        }
        for index in range(2)
    ]
    first = measure_box_loss_gradient_norm(model, dataset, [1, 0], torch.device("cpu"), "giou")
    second = measure_box_loss_gradient_norm(model, dataset, [1, 0], torch.device("cpu"), "giou")
    assert first > 0.0
    assert first == second
    assert all(parameter.grad is None for parameter in model.parameters())


def test_box_scale_diagnostic_uses_declared_rules() -> None:
    values = geometry([0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 7.0, 9.0])
    assert values["width_ratio"] == 0.6
    assert values["height_ratio"] == 0.8
    assert error_type(0.45, values) == "scale_dominant"


def test_box_scale_diagnostic_separates_mixed_error() -> None:
    values = geometry([0.0, 0.0, 10.0, 10.0], [8.0, 8.0, 13.0, 13.0])
    assert values["center_error_gt_diagonal"] > 0.15
    assert error_type(0.15, values) == "mixed_center_scale"
