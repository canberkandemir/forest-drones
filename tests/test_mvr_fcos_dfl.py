import pytest
import torch

from forestpersons.dinov3_detector import DINOv3FCOSHead, PreprocessInfo
from forestpersons.dinov3_dfl import (
    DINOv3MVRDFLFCOSHead,
    decode_dfl_fcos_predictions,
    dfl_expected_distances,
    distribution_focal_loss,
)


def _logits_for_bins(indices: list[int], reg_max: int = 32) -> torch.Tensor:
    logits = torch.full((1, 1, 4, reg_max + 1), -20.0)
    for side, index in enumerate(indices):
        logits[0, 0, side, index] = 20.0
    return logits


def test_probability_expectation_and_exact_boundaries() -> None:
    logits = _logits_for_bins([0, 1, 16, 32])
    distances = dfl_expected_distances(logits, 32)
    assert torch.allclose(distances[0, 0], torch.tensor([0.0, 1.0, 16.0, 32.0]), atol=1e-5)

    mask = torch.ones((1, 1), dtype=torch.bool)
    targets = torch.tensor([[[0.0, 1.0, 16.0, 32.0]]])
    loss = distribution_focal_loss(logits, targets, mask, 32)
    assert torch.isfinite(loss)
    assert float(loss) < 1e-5


def test_interpolated_two_bin_target() -> None:
    logits = torch.zeros((1, 1, 4, 33), requires_grad=True)
    targets = torch.full((1, 1, 4), 1.25)
    mask = torch.ones((1, 1), dtype=torch.bool)
    loss = distribution_focal_loss(logits, targets, mask, 32)
    expected = torch.log(torch.tensor(33.0))
    assert torch.allclose(loss, expected)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


@pytest.mark.parametrize("target", [-0.001, 32.001])
def test_out_of_range_target_raises_instead_of_clipping(target: float) -> None:
    logits = torch.zeros((1, 1, 4, 33))
    targets = torch.full((1, 1, 4), target)
    with pytest.raises(ValueError, match="outside"):
        distribution_focal_loss(logits, targets, torch.ones((1, 1), dtype=torch.bool), 32)


def test_coordinate_decode_uses_independent_xy_scales() -> None:
    logits = _logits_for_bins([1, 1, 1, 1])
    class_logits = torch.tensor([[20.0]])
    center_logits = torch.tensor([[20.0]])
    info = PreprocessInfo(100, 50, 200, 200, 2.0, 1, 1)
    predictions = decode_dfl_fcos_predictions(
        class_logits, logits, center_logits, info, reg_max=32, conf_threshold=0.0
    )
    assert len(predictions) == 1
    # Resized center is (8,8), so the clipped resized box is [0,0,24,24].
    # Independent scale_x=2 and scale_y=4 gives [0,0,12,6].
    assert predictions[0]["box"] == pytest.approx([0.0, 0.0, 12.0, 6.0], abs=1e-5)


def test_head_shape_gradients_and_historical_head_compatibility() -> None:
    torch.manual_seed(5)
    head = DINOv3MVRDFLFCOSHead(input_dim=8, branch_dim=4, hidden_dim=16, reg_max=32)
    features = torch.randn(4, 3, 5, 8, requires_grad=True)
    classification, boxes, centerness = head(features)
    assert classification.shape == (3, 5)
    assert boxes.shape == (3, 5, 4, 33)
    assert centerness.shape == (3, 5)
    (classification.mean() + boxes.mean() + centerness.mean()).backward()
    assert head.fcos.box.weight.grad is not None
    assert torch.isfinite(head.fcos.box.weight.grad).all()

    historical = DINOv3FCOSHead(input_dim=8, hidden_dim=16)
    old_output = historical(torch.randn(3, 5, 8))
    assert old_output[1].shape == (3, 5, 4)
