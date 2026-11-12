import pytest
import torch

from forestpersons.dinov3_depth import (
    DepthMVR3FCOS,
    DepthMVR3ThermalFCOS,
    relative_mvr_layers,
    truncate_dinov3,
)


def test_relative_layer_policy() -> None:
    assert relative_mvr_layers(12) == (4, 8, 12)
    assert relative_mvr_layers(9) == (3, 6, 9)
    with pytest.raises(ValueError):
        relative_mvr_layers(10)


def test_truncation_preserves_prefix() -> None:
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layer = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(12)])
    model.config = type("Config", (), {"num_hidden_layers": 12})()
    first = model.model.layer[0]
    truncate_dinov3(model, 9)
    assert len(model.model.layer) == 9
    assert model.model.layer[0] is first
    assert model.config.num_hidden_layers == 9


def test_mvr3_forest_shapes_and_gradients() -> None:
    model = DepthMVR3FCOS()
    features = torch.randn(3, 4, 5, 384)
    outputs = model(features)
    assert [tuple(value.shape) for value in outputs] == [(4, 5), (4, 5, 4), (4, 5)]
    sum(value.float().sum() for value in outputs).backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_mvr3_thermal_shapes_and_gradients() -> None:
    model = DepthMVR3ThermalFCOS()
    image = torch.randn(1, 3, 64, 80)
    features = torch.randn(3, 4, 5, 384)
    outputs = model(image, features)
    assert [tuple(value.shape) for value in outputs] == [(8, 10), (8, 10, 4), (8, 10)]
    sum(value.float().sum() for value in outputs).backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
