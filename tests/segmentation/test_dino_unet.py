from types import SimpleNamespace

import pytest
import torch
from torch import nn

from forestpersons.segmentation import BinarySegmentationLoss, DinoUNetInspired, FAPM


class FakeDINOv3(nn.Module):
    def __init__(self, hidden_size: int = 24, layers: int = 12) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.layers = layers
        self.patch = nn.Conv2d(3, hidden_size, 16, stride=16)
        self.offsets = nn.Parameter(torch.linspace(0.0, 0.12, layers + 1))

    def forward(self, pixel_values, output_hidden_states=False):
        patches = self.patch(pixel_values).flatten(2).transpose(1, 2)
        special = patches.new_zeros((patches.shape[0], 5, patches.shape[-1]))
        tokens = torch.cat((special, patches), dim=1)
        hidden_states = tuple(tokens + self.offsets[index] for index in range(self.layers + 1))
        return SimpleNamespace(hidden_states=hidden_states, last_hidden_state=hidden_states[-1])


def build_model() -> DinoUNetInspired:
    torch.manual_seed(7)
    return DinoUNetInspired(
        FakeDINOv3(),
        hidden_size=24,
        adapter_dim=16,
        fapm_rank=8,
        decoder_channels=(8, 16, 24, 32),
    )


def test_dino_unet_feature_shapes_and_output_resolution() -> None:
    model = build_model()
    inputs = torch.rand(2, 3, 64, 96)
    features = model.encode(inputs)
    assert [tuple(feature.shape) for feature in features] == [
        (2, 8, 16, 24),
        (2, 16, 8, 12),
        (2, 24, 4, 6),
        (2, 32, 2, 3),
    ]
    assert model(inputs).shape == (2, 1, 64, 96)


def test_fapm_supports_different_tensor_sizes() -> None:
    module = FAPM(16, 8, (8, 12, 16, 20))
    features = [
        torch.rand(1, 16, 16, 20),
        torch.rand(1, 16, 8, 10),
        torch.rand(1, 16, 4, 5),
        torch.rand(1, 16, 2, 3),
    ]
    outputs = module(features)
    assert [tuple(output.shape) for output in outputs] == [
        (1, 8, 16, 20),
        (1, 12, 8, 10),
        (1, 16, 4, 5),
        (1, 20, 2, 3),
    ]


def test_backward_updates_adaptation_but_not_backbone() -> None:
    model = build_model().train()
    inputs = torch.rand(2, 3, 64, 64)
    targets = torch.zeros(2, 1, 64, 64)
    targets[:, :, 12:42, 18:47] = 1.0
    values = BinarySegmentationLoss()(model(inputs), targets)
    values["loss"].backward()
    assert torch.isfinite(values["loss"])
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    assert all(parameter.grad is None for parameter in model.backbone.parameters())
    trainable_gradients = [
        parameter.grad
        for name, parameter in model.named_parameters()
        if not name.startswith("backbone.") and parameter.requires_grad
    ]
    assert all(gradient is not None for gradient in trainable_gradients)
    assert any(torch.count_nonzero(gradient) for gradient in trainable_gradients)


def test_train_mode_keeps_backbone_in_eval_mode() -> None:
    model = build_model()
    model.train()
    assert model.training
    assert not model.backbone.training


def test_checkpoint_round_trip_and_deterministic_inference() -> None:
    model = build_model().eval()
    inputs = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        expected = model(inputs)
        repeated = model(inputs)
    restored = build_model().eval()
    restored.load_trainable_state_dict(model.trainable_state_dict())
    with torch.inference_mode():
        actual = restored(inputs)
    assert torch.equal(expected, repeated)
    assert torch.allclose(expected, actual, atol=0, rtol=0)


def test_invalid_patch_grid_is_rejected() -> None:
    with pytest.raises(ValueError, match="divisible by 16"):
        build_model()(torch.rand(1, 3, 63, 64))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_dino_unet_components_mps_forward_backward() -> None:
    device = torch.device("mps")
    model = build_model().to(device).train()
    inputs = torch.rand(2, 3, 64, 64, device=device)
    targets = torch.zeros(2, 1, 64, 64, device=device)
    loss = BinarySegmentationLoss()(model(inputs), targets)["loss"]
    loss.backward()
    torch.mps.synchronize()
    assert torch.isfinite(loss)
