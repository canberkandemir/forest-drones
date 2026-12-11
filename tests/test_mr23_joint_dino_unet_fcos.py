from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from forestpersons.dinov3_detector import build_fcos_targets, decode_fcos_predictions
from forestpersons.joint_dino_unet_fcos import (
    ArmAFullMVRFCOS,
    DinoUNetJointFCOS,
    JointDetectionSegmentationLoss,
    apply_seg_assisted_box_refinement,
    apply_seg_assisted_fcos_confidence,
    assert_mr23_split_allowed,
    extract_frozen_dinov3_grids,
    fuse_fcos_and_seg_detections,
    preprocess_info_for_size,
)
from forestpersons.segmentation.thermal_pseudo_masks import build_thermal_box_or_pseudo_mask


class _TinyDINOv3Backbone(nn.Module):
    """Lightweight deterministic stride-16 ViT stub for fast unit testing."""

    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.patch = nn.Conv2d(3, hidden_size, kernel_size=16, stride=16)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True):
        grid = self.patch(pixel_values)
        b, c, gh, gw = grid.shape
        tokens = grid.flatten(2).transpose(1, 2)
        hidden_states = tuple(tokens * (1.0 + 0.02 * i) for i in range(13))
        return SimpleNamespace(hidden_states=hidden_states, last_hidden_state=hidden_states[-1])


def test_four_arm_shapes_cached_equivalence_and_frozen_backbone() -> None:
    """Verify Arms A-D shapes, exact cached-vs-online equivalence, and frozen backbone."""

    torch.manual_seed(123)
    backbone = _TinyDINOv3Backbone(hidden_size=32)
    x = torch.rand(2, 3, 64, 80)

    arm_a = ArmAFullMVRFCOS(backbone, hidden_size=32, branch_dim=16, fcos_hidden_dim=32)
    arm_b = DinoUNetJointFCOS(backbone, enable_fcos_head=True, enable_seg_head=False, hidden_size=32, adapter_dim=16, fapm_rank=16, decoder_channels=(16, 16, 32, 32), fcos_hidden_dim=32)
    arm_c = DinoUNetJointFCOS(backbone, enable_fcos_head=False, enable_seg_head=True, hidden_size=32, adapter_dim=16, fapm_rank=16, decoder_channels=(16, 16, 32, 32), fcos_hidden_dim=32)
    arm_d = DinoUNetJointFCOS(backbone, enable_fcos_head=True, enable_seg_head=True, hidden_size=32, adapter_dim=16, fapm_rank=16, decoder_channels=(16, 16, 32, 32), fcos_hidden_dim=32)

    for m in (arm_a, arm_b, arm_c, arm_d):
        assert all(not p.requires_grad for p in m.backbone.parameters())

    raw_g, mvr_g = extract_frozen_dinov3_grids(
        backbone, x, image_mean=arm_d.image_mean, image_std=arm_d.image_std, hidden_size=32
    )
    assert raw_g.shape == (2, 4, 32, 4, 5)
    assert mvr_g.shape == (2, 4, 4, 5, 32)

    # Arm A: stride-16 (4x5) and exact cached-vs-online parity
    out_a_live = arm_a(x)
    out_a_cache = arm_a(x, mvr_norm_grids=mvr_g)
    assert out_a_live["class_logits"].shape == (2, 4, 5)
    assert out_a_live["box_raw"].shape == (2, 4, 5, 4)
    assert torch.allclose(out_a_live["class_logits"], out_a_cache["class_logits"], atol=1e-5)

    # Arm B (FCOS only, stride-8 -> 8x10), Arm C (Seg only, 64x80), Arm D (Joint)
    out_b = arm_b(x)
    assert out_b["class_logits"].shape == (2, 8, 10) and "seg_logits" not in out_b
    out_c = arm_c(x)
    assert out_c["seg_logits"].shape == (2, 1, 64, 80) and "class_logits" not in out_c

    out_d_live = arm_d(x)
    out_d_cache = arm_d(x, raw_semantic_grids=raw_g)
    assert out_d_live["class_logits"].shape == (2, 8, 10)
    assert out_d_live["seg_logits"].shape == (2, 1, 64, 80)
    assert torch.allclose(out_d_live["class_logits"], out_d_cache["class_logits"], atol=1e-5)
    assert torch.allclose(out_d_live["seg_logits"], out_d_cache["seg_logits"], atol=1e-5)


def test_joint_gradient_propagation_and_lambda_zero_matches_arm_b() -> None:
    """Verify both heads backprop into ALL shared decoder blocks and lambda_seg=0 matches Arm B."""

    torch.manual_seed(7)
    backbone = _TinyDINOv3Backbone(hidden_size=32)
    x = torch.rand(1, 3, 64, 80)
    info = preprocess_info_for_size(160, 128, 64, 80)
    gt = [{"box": [40.0, 32.0, 100.0, 96.0]}]
    cls_t, box_t, ctr_t, pos_m, _ = build_fcos_targets(gt, info, stride=8)
    seg_t = torch.zeros(1, 1, 64, 80)
    seg_t[:, :, 16:48, 20:50] = 1.0

    arm_d = DinoUNetJointFCOS(backbone, enable_fcos_head=True, enable_seg_head=True, hidden_size=32, adapter_dim=16, fapm_rank=16, decoder_channels=(16, 16, 32, 32), fcos_hidden_dim=32)
    init_state = {k: v.clone() for k, v in arm_d.trainable_state_dict().items()}

    # 1. Verify FCOS loss alone reaches decode4, decode8, decode16, fapm, spatial_prior
    out = arm_d(x)
    crit_joint = JointDetectionSegmentationLoss(lambda_seg=0.5)
    losses = crit_joint(
        out,
        cls_targets=cls_t.unsqueeze(0),
        box_targets=box_t.unsqueeze(0),
        center_targets=ctr_t.unsqueeze(0),
        pos_mask=pos_m.unsqueeze(0),
        seg_targets=seg_t,
    )
    assert torch.isclose(losses["loss"], losses["fcos_loss"] + 0.5 * losses["seg_loss"], atol=1e-6)

    # Check FCOS-only gradients flow into decode4
    arm_d.zero_grad()
    losses["fcos_loss"].backward(retain_graph=True)
    for mod_name in ("spatial_prior", "fapm", "decode16", "decode8", "decode4", "fcos_head"):
        grad_norm = sum(p.grad.abs().sum().item() for p in getattr(arm_d, mod_name).parameters() if p.grad is not None)
        assert grad_norm > 0.0, f"FCOS gradient failed to reach {mod_name}"
    assert all(p.grad is None for p in arm_d.backbone.parameters())

    # Check Seg-only gradients flow into shared decoder + full_resolution
    arm_d.zero_grad()
    losses["seg_loss"].backward()
    for mod_name in ("spatial_prior", "fapm", "decode16", "decode8", "decode4", "full_resolution"):
        grad_norm = sum(p.grad.abs().sum().item() for p in getattr(arm_d, mod_name).parameters() if p.grad is not None)
        assert grad_norm > 0.0, f"Seg gradient failed to reach {mod_name}"

    # 2. Verify Arm D (lambda_seg=0) produces identical gradient step to Arm B
    arm_b = DinoUNetJointFCOS(backbone, enable_fcos_head=True, enable_seg_head=False, hidden_size=32, adapter_dim=16, fapm_rank=16, decoder_channels=(16, 16, 32, 32), fcos_hidden_dim=32)
    arm_b.load_shared_init_from(init_state)
    arm_d.load_shared_init_from(init_state)

    crit_b = JointDetectionSegmentationLoss(lambda_seg=0.0)
    arm_b.zero_grad()
    lb = crit_b(arm_b(x), cls_targets=cls_t.unsqueeze(0), box_targets=box_t.unsqueeze(0), center_targets=ctr_t.unsqueeze(0), pos_mask=pos_m.unsqueeze(0))["loss"]
    lb.backward()

    arm_d.zero_grad()
    ld = crit_b(arm_d(x), cls_targets=cls_t.unsqueeze(0), box_targets=box_t.unsqueeze(0), center_targets=ctr_t.unsqueeze(0), pos_mask=pos_m.unsqueeze(0), seg_targets=seg_t)["loss"]
    ld.backward()

    assert torch.allclose(lb, ld, atol=1e-6)
    for name, pb in arm_b.named_parameters():
        if pb.requires_grad:
            pd = dict(arm_d.named_parameters())[name]
            assert torch.allclose(pb.grad, pd.grad, atol=1e-5), f"Grad mismatch on {name}"


def test_fcos_stride8_coordinate_preservation_pseudo_mask_and_joint_postproc() -> None:
    """Verify stride-8 coordinate round-trip, Otsu thermal pseudo-mask, 5 inference modes, and split guard."""

    # Split guard refuses protected test splits
    for allowed in ("train", "calibration", "val"):
        assert_mr23_split_allowed(allowed)
    for forbidden in ("test", "test1376", "official_test_1376"):
        with pytest.raises(ValueError):
            assert_mr23_split_allowed(forbidden)

    # Coordinate round-trip at stride=8
    info = preprocess_info_for_size(640, 480, 256, 320)
    gt_box = [160.0, 120.0, 240.0, 240.0]
    cls_t, box_t, ctr_t, pos_m, _ = build_fcos_targets([{"box": gt_box}], info, stride=8)
    assert pos_m.any()
    # Construct exact logits that decode back to gt_box
    cls_logits = torch.where(pos_m, torch.full_like(cls_t, 8.0), torch.full_like(cls_t, -8.0))
    ctr_logits = torch.where(pos_m, torch.logit(ctr_t.clamp(0.01, 0.99)), torch.full_like(ctr_t, -8.0))
    # Inverse softplus: log(exp(y) - 1)
    box_raw = torch.log(torch.expm1(box_t.clamp(min=1e-3)))
    dets = decode_fcos_predictions(cls_logits, box_raw, ctr_logits, info, conf_threshold=0.5, nms_threshold=0.5, stride=8)
    assert len(dets) == 1
    assert np.allclose(dets[0]["box"], gt_box, atol=2.0)

    # Deterministic thermal pseudo-mask on warm blob inside box
    gray = np.full((64, 80), 0.15, dtype=np.float32)
    gray[20:40, 30:45] = 0.92
    anns = [{"bbox": [200.0, 120.0, 180.0, 200.0]}]
    mask, stats = build_thermal_box_or_pseudo_mask(gray, anns, (640, 480), mode="thermal_pseudo_mask")
    assert 0.05 < stats["fill_ratio"] < 0.85
    assert mask.shape == (64, 80)

    # Joint inference modes 3, 4, 5
    prob = np.zeros((64, 80), dtype=np.float32)
    prob[18:42, 26:46] = 0.95
    fcos_dets = [{"box": [190.0, 120.0, 380.0, 330.0], "confidence": 0.70}, {"box": [10.0, 10.0, 50.0, 50.0], "confidence": 0.65}]
    m3 = apply_seg_assisted_fcos_confidence(fcos_dets, prob, source_size=(640, 480), beta=0.40, seg_agg="p90")
    assert m3[0]["confidence"] > m3[1]["confidence"] * 5.0  # cold FP heavily suppressed

    m4 = apply_seg_assisted_box_refinement(fcos_dets[:1], prob, source_size=(640, 480), mask_threshold=0.5, blend_alpha=1.0)
    assert abs(m4[0]["box"][0] - 26 * 8.0) <= 1.0

    seg_dets = [{"box": [208.0, 135.0, 368.0, 315.0], "confidence": 0.94}]
    m5 = fuse_fcos_and_seg_detections(fcos_dets, seg_dets, fcos_weight=0.5, seg_weight=0.5, iou_match=0.35)
    assert m5[0]["source"] == "fused" and m5[0]["confidence"] == pytest.approx(0.82, abs=1e-4)
