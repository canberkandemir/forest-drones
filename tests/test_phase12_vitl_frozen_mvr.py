from __future__ import annotations

import torch

from forestpersons.dinov3_detector import DINOv3MVRFCOSHead
from scripts.run_phase12_vitl_frozen_mvr import MODELS, MVR_LAYERS, validate_architecture


def test_phase12_models_and_quarter_depth_layers_are_matched() -> None:
    assert MODELS == {
        "web": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "satellite": "facebook/dinov3-vitl16-pretrain-sat493m",
    }
    assert MVR_LAYERS == (6, 12, 18, 24)


def test_vitl_full_mvr_head_shapes_and_gradients() -> None:
    torch.manual_seed(7)
    head = DINOv3MVRFCOSHead(input_dim=1024)
    features = torch.randn(4, 3, 5, 1024)
    logits, boxes, center = head(features)
    assert logits.shape == (3, 5)
    assert boxes.shape == (3, 5, 4)
    assert center.shape == (3, 5)
    (logits.mean() + boxes.mean() + center.mean()).backward()
    assert all(parameter.grad is not None for parameter in head.parameters())


def test_cloned_inference_features_can_feed_trainable_head() -> None:
    head = DINOv3MVRFCOSHead(input_dim=1024)
    with torch.inference_mode():
        frozen = torch.randn(4, 2, 3, 1024)
    features = frozen.clone()
    logits, boxes, center = head(features)
    (logits.mean() + boxes.mean() + center.mean()).backward()
    assert all(parameter.grad is not None for parameter in head.parameters())


def test_validate_architecture_rejects_non_vitl() -> None:
    class Config:
        hidden_size = 384
        num_hidden_layers = 12
        num_attention_heads = 6
        patch_size = 16
        num_register_tokens = 4

    class Model:
        config = Config()

    try:
        validate_architecture(Model())
    except ValueError as exc:
        assert "ViT-L/16" in str(exc)
    else:
        raise AssertionError("ViT-S must be rejected")
