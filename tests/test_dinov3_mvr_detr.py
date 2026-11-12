from __future__ import annotations

import torch

from forestpersons.dinov3_detector import PreprocessInfo
from forestpersons.dinov3_mvr_detr import (
    DETRLoss,
    HungarianMatcher,
    MVRDETRHead,
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    decode_detr_predictions,
    normalized_targets,
    sine_position_encoding,
)


def info() -> PreprocessInfo:
    return PreprocessInfo(1000, 500, 672, 336, 0.672, 42, 21)


def test_box_round_trip_and_independent_coordinate_scaling() -> None:
    boxes = torch.tensor([[0.1, 0.2, 0.7, 0.9]])
    assert torch.allclose(box_cxcywh_to_xyxy(box_xyxy_to_cxcywh(boxes)), boxes)
    target = normalized_targets([{"box": [100.0, 50.0, 300.0, 150.0]}], info())
    assert torch.allclose(target, torch.tensor([[0.2, 0.2, 0.2, 0.2]]), atol=1e-6)


def test_position_encoding_shape_and_determinism() -> None:
    first = sine_position_encoding(3, 5, 192, torch.device("cpu"))
    second = sine_position_encoding(3, 5, 192, torch.device("cpu"))
    assert first.shape == (15, 192)
    assert torch.equal(first, second)
    assert torch.isfinite(first).all()


def test_hungarian_matching_is_one_to_one_and_handles_empty_targets() -> None:
    matcher = HungarianMatcher()
    logits = torch.tensor([[8.0, -8.0], [7.0, -7.0], [-5.0, 5.0]])
    boxes = torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]])
    targets = torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.2, 0.2]])
    queries, matched = matcher(logits, boxes, targets)
    assert len(queries) == len(matched) == 2
    assert len(set(queries.tolist())) == 2
    assert set(matched.tolist()) == {0, 1}
    empty_queries, empty_targets = matcher(logits, boxes, torch.empty((0, 4)))
    assert empty_queries.numel() == empty_targets.numel() == 0


def test_detr_losses_are_finite_and_have_box_gradients() -> None:
    logits = torch.randn(6, 2, requires_grad=True)
    raw_boxes = torch.randn(6, 4, requires_grad=True)
    boxes = raw_boxes.sigmoid()
    output = {"pred_logits": logits, "pred_boxes": boxes, "aux_outputs": []}
    targets = torch.tensor([[0.4, 0.5, 0.2, 0.3]])
    losses = DETRLoss()(output, targets)
    losses["total"].backward()
    assert torch.isfinite(losses["total"])
    assert raw_boxes.grad is not None and torch.isfinite(raw_boxes.grad).all()
    assert float(raw_boxes.grad.abs().sum()) > 0


def test_empty_target_loss_is_classification_only_and_finite() -> None:
    logits = torch.randn(4, 2, requires_grad=True)
    boxes = torch.rand(4, 4, requires_grad=True)
    losses = DETRLoss()({"pred_logits": logits, "pred_boxes": boxes, "aux_outputs": []}, torch.empty((0, 4)))
    losses["total"].backward()
    assert torch.isfinite(losses["total"])
    assert float(losses["l1"].detach()) == 0.0 and float(losses["giou"].detach()) == 0.0
    assert logits.grad is not None


def test_model_shapes_gradients_and_frozen_readout() -> None:
    torch.manual_seed(3)
    model = MVRDETRHead()
    model.freeze_readout()
    features = torch.randn(4, 3, 5, 384)
    output = model(features)
    assert output["pred_logits"].shape == (100, 2)
    assert output["pred_boxes"].shape == (100, 4)
    assert len(output["aux_outputs"]) == 2
    loss = DETRLoss()(output, torch.tensor([[0.4, 0.5, 0.2, 0.2]]))["total"]
    loss.backward()
    assert all(parameter.grad is None for parameter in model.readout.parameters())
    assert model.token_projection.weight.grad is not None
    assert model.query_embedding.weight.grad is not None


def test_decode_is_clipped_and_nms_free() -> None:
    output = {
        "pred_logits": torch.tensor([[8.0, -8.0], [7.0, -7.0]]),
        "pred_boxes": torch.tensor([[0.5, 0.5, 1.2, 1.2], [0.5, 0.5, 1.2, 1.2]]),
        "aux_outputs": [],
    }
    predictions = decode_detr_predictions(output, info(), confidence_threshold=0.1)
    assert len(predictions) == 2
    for prediction in predictions:
        x1, y1, x2, y2 = prediction["box"]
        assert 0 <= x1 < x2 <= 999
        assert 0 <= y1 < y2 <= 499
