from __future__ import annotations

import torch

from forestpersons.rgbt_fusion import (
    local_window_reference_fusion,
    window_covers_offset,
)


def test_five_by_five_window_covers_audited_p95_at_stride16() -> None:
    assert window_covers_offset(radius=2, stride=16, offset_pixels=30.59)
    assert not window_covers_offset(radius=1, stride=16, offset_pixels=30.59)


def test_local_window_recovers_shifted_rgb_feature() -> None:
    thermal = torch.zeros(3, 4, 3)
    rgb = torch.zeros_like(thermal)
    thermal[1, 1] = torch.tensor([1.0, 0.0, 0.0])
    rgb[1, 3] = torch.tensor([1.0, 0.0, 0.0])
    fused, diagnostics = local_window_reference_fusion(rgb, thermal, radius=2)
    assert diagnostics["best_similarity"][1, 1].item() == 1.0
    assert diagnostics["rgb_weight"][1, 1].item() == 0.5
    assert torch.allclose(fused[1, 1], torch.tensor([1.0, 0.0, 0.0]))


def test_nonpositive_similarity_falls_back_to_thermal() -> None:
    thermal = torch.tensor([[[1.0, 0.0]]])
    rgb = torch.tensor([[[-1.0, 0.0]]])
    fused, diagnostics = local_window_reference_fusion(rgb, thermal, radius=0)
    assert diagnostics["rgb_weight"].item() == 0.0
    assert torch.allclose(fused, thermal)


def test_stacked_layers_preserve_shape_and_finite_gradients() -> None:
    rgb = torch.randn(4, 5, 6, 8, requires_grad=True)
    thermal = torch.randn(4, 5, 6, 8, requires_grad=True)
    fused, diagnostics = local_window_reference_fusion(rgb, thermal, radius=2)
    assert fused.shape == rgb.shape
    assert diagnostics["rgb_weight"].shape == rgb.shape[:-1]
    fused.square().mean().backward()
    assert rgb.grad is not None and torch.isfinite(rgb.grad).all()
    assert thermal.grad is not None and torch.isfinite(thermal.grad).all()
