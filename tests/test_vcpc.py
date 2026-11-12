from __future__ import annotations

import torch

from forestpersons.dinov3_detector import PreprocessInfo
from forestpersons.vcpc import (
    VCPCLossConfig,
    box_patch_mask,
    low_visibility_bags,
    safe_background_mask,
    vcpc_loss,
)


def info(height: int = 64, width: int = 80) -> PreprocessInfo:
    return PreprocessInfo(40, 32, width, height, 2.0, width // 16, height // 16)


def test_box_mapping_and_tiny_box_fallback() -> None:
    mapped = box_patch_mask([8, 8, 24, 24], info())
    assert mapped.shape == (4, 5)
    assert mapped.sum().item() == 4
    tiny = box_patch_mask([0, 0, 1, 1], info())
    assert tiny.sum().item() == 1
    assert tiny[0, 0]


def test_safe_background_never_overlaps_expanded_people() -> None:
    gt = [{"box": [8, 8, 24, 24], "visibility_level": 20, "pose": "sitting"}]
    person = box_patch_mask(gt[0]["box"], info())
    safe = safe_background_mask(gt, info(), safety_margin_resized_px=16)
    assert not bool((person & safe).any())
    assert int(safe.sum()) < safe.numel()


def test_pose_and_visibility_filtering() -> None:
    gt = [
        {"box": [8, 8, 24, 24], "visibility_level": 20, "pose": "Sitting"},
        {"box": [8, 8, 24, 24], "visibility_level": 70, "pose": "sitting"},
        {"box": [8, 8, 24, 24], "visibility_level": 40, "pose": "unknown"},
    ]
    bags = low_visibility_bags(gt, info())
    assert len(bags) == 1 and bags[0][0] == "sitting"


def test_contrastive_loss_is_finite_and_backpropagates_for_different_grids() -> None:
    for height, width in ((4, 5), (6, 7)):
        local_info = PreprocessInfo(width * 8, height * 8, width * 16, height * 16, 2.0, width, height)
        features = torch.randn(height, width, 8, requires_grad=True)
        gt = [{"box": [4, 4, 16, 20], "visibility_level": 20, "pose": "lying"}]
        prototype = {"lying": torch.randn(8)}
        loss, diagnostics = vcpc_loss(
            features,
            gt,
            local_info,
            prototype,
            VCPCLossConfig(safety_margin_resized_px=0, max_background_patches=5),
        )
        assert torch.isfinite(loss)
        assert diagnostics["usable_bags"] == 1
        loss.backward()
        assert features.grad is not None
        assert torch.count_nonzero(features.grad).item() > 0
