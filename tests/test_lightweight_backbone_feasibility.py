import pytest
import torch

from scripts.profile_lightweight_backbone_feasibility import parameter_count, truncate_encoder


class _ToyEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layer = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(4)])
        self.config = type("Config", (), {"num_hidden_layers": 4})()


def test_truncate_encoder_preserves_prefix_and_updates_count() -> None:
    model = _ToyEncoder()
    expected_first = model.model.layer[0]
    truncate_encoder(model, 2)
    assert len(model.model.layer) == 2
    assert model.model.layer[0] is expected_first
    assert model.config.num_hidden_layers == 2
    assert parameter_count(model) == 12


def test_truncate_encoder_rejects_invalid_depth() -> None:
    model = _ToyEncoder()
    with pytest.raises(ValueError):
        truncate_encoder(model, 0)
    with pytest.raises(ValueError):
        truncate_encoder(model, 5)
