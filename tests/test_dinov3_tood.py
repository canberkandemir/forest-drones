import torch

from forestpersons.dinov3_detector import DINOv3FCOSHead
from forestpersons.dinov3_tood import DynamicTaskMixer, LightweightTOODHead


def test_dynamic_mixer_is_exact_reference_at_initialization_with_different_sizes():
    mixer = DynamicTaskMixer(8)
    for height, width in ((3, 5), (7, 4)):
        stages = [torch.randn(1, 8, height, width) for _ in range(3)]
        torch.testing.assert_close(mixer(stages), stages[-1], rtol=0, atol=0)


def test_tood_head_exactly_matches_source_fcos_at_initialization():
    torch.manual_seed(7)
    source = DINOv3FCOSHead(input_dim=16, hidden_dim=16)
    tood = LightweightTOODHead.from_fcos(source)
    features = torch.randn(5, 7, 16)
    source.eval(); tood.eval()
    for actual, expected in zip(tood(features), source(features)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_tood_shapes_finite_gradients_and_task_specific_parameters():
    torch.manual_seed(11)
    model = LightweightTOODHead(input_dim=16, hidden_dim=16)
    features = torch.randn(6, 9, 16, requires_grad=True)
    classification, boxes, centerness = model(features)
    assert classification.shape == (6, 9)
    assert boxes.shape == (6, 9, 4)
    assert centerness.shape == (6, 9)
    loss = classification.square().mean() + boxes.square().mean() + centerness.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert features.grad is not None and torch.isfinite(features.grad).all()
    for name in (
        "class_mixer.coefficients.weight",
        "regression_mixer.coefficients.weight",
        "class_adapter.weight",
        "regression_adapter.weight",
        "alignment_residual.weight",
    ):
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


def test_invalid_feature_rank_and_stage_count_are_rejected():
    model = LightweightTOODHead(input_dim=16, hidden_dim=16)
    try:
        model(torch.randn(1, 3, 4, 16))
    except ValueError as error:
        assert "height, width, channels" in str(error)
    else:
        raise AssertionError("Expected invalid rank to fail")
    mixer = DynamicTaskMixer(8)
    try:
        mixer([torch.randn(1, 8, 3, 3)] * 2)
    except ValueError as error:
        assert "Expected 3 stages" in str(error)
    else:
        raise AssertionError("Expected invalid stage count to fail")
