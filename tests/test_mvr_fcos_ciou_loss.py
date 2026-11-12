from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from scripts.train_dinov3_detector_head import (
    complete_iou_loss_from_ltrb,
    fcos_box_loss,
)
from scripts.train_dinov3_mvr_fcos import measure_box_loss_gradient_norm


def test_ciou_is_zero_for_identical_boxes() -> None:
    boxes = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 0.75, 1.5, 2.5]])
    assert torch.allclose(
        complete_iou_loss_from_ltrb(boxes, boxes), torch.tensor(0.0), atol=1e-7
    )


def test_ciou_penalizes_aspect_ratio_mismatch() -> None:
    prediction = torch.tensor([[1.0, 2.0, 1.0, 2.0]])
    target = torch.tensor([[2.0, 1.0, 2.0, 1.0]])
    # Intersection=4, union=12, and the centers coincide. CIoU must add a
    # positive aspect-ratio penalty to the plain IoU loss of 2/3.
    assert complete_iou_loss_from_ltrb(prediction, target) > 2.0 / 3.0


def test_ciou_penalizes_center_displacement() -> None:
    prediction = torch.tensor([[0.5, 1.0, 1.5, 1.0]])
    target = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    # Equal-size boxes have IoU 0.6, but their centers differ by 0.5 pixels.
    assert complete_iou_loss_from_ltrb(prediction, target) > 0.4


def test_ciou_degenerate_targets_have_finite_gradients() -> None:
    raw = torch.tensor([[[0.1, -20.0, 0.7, -20.0]]], requires_grad=True)
    targets = torch.zeros_like(raw)
    mask = torch.tensor([[True]])
    loss = fcos_box_loss(raw, targets, mask, "ciou")
    loss.backward()
    assert torch.isfinite(loss)
    assert raw.grad is not None and torch.isfinite(raw.grad).all()


def test_ciou_zero_positive_is_differentiable() -> None:
    raw = torch.randn(2, 3, 4, requires_grad=True)
    targets = torch.ones_like(raw)
    loss = fcos_box_loss(raw, targets, torch.zeros(2, 3, dtype=torch.bool), "ciou")
    loss.backward()
    assert loss.item() == 0.0
    assert raw.grad is not None and torch.count_nonzero(raw.grad) == 0


def test_ciou_option_does_not_change_default_loss() -> None:
    raw = torch.tensor([[[0.2, -0.3, 0.5, 1.0]]])
    targets = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    mask = torch.tensor([[True]])
    expected = F.smooth_l1_loss(
        torch.log1p(F.softplus(raw[mask])), torch.log1p(targets[mask]), beta=0.25
    )
    assert torch.equal(fcos_box_loss(raw, targets, mask), expected)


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


def test_ciou_gradient_scale_measurement_is_deterministic() -> None:
    torch.manual_seed(7)
    model = _TinyModel()
    dataset = [
        {
            "features": torch.tensor(
                [[[0.2, 0.4, 0.6], [0.1, 0.3, 0.5]], [[0.7, 0.2, 0.9], [0.4, 0.8, 0.1]]]
            ),
            "boxes": torch.full((2, 2, 4), 1.5 + index),
            "positive": torch.tensor([[True, False], [True, True]]),
        }
        for index in range(2)
    ]
    first = measure_box_loss_gradient_norm(
        model, dataset, [1, 0], torch.device("cpu"), "ciou"
    )
    second = measure_box_loss_gradient_norm(
        model, dataset, [1, 0], torch.device("cpu"), "ciou"
    )
    assert first > 0.0
    assert first == second
    assert all(parameter.grad is None for parameter in model.parameters())
