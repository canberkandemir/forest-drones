"""Offline CPU-safe regression tests for Stage 11.5 (ViT-S/16 Web vs. ConvNeXt-Tiny Web)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from forestpersons.segmentation.convnext_dino_unet import (
    CONVNEXT_BACKBONE_SPECS,
    CONVNEXT_TINY_EXPECTED_SHA256,
    CONVNEXT_TINY_REFERENCE_TRAINABLE_PARAMS,
    DinoUNetConvNeXtInspired,
    count_convnext_parameters,
    get_convnext_backbone_spec,
    load_convnext_dino_unet_checkpoint,
    save_convnext_dino_unet_checkpoint,
    validate_convnext_checkpoint_compatibility,
)
from forestpersons.segmentation.vitl_dino_unet import VITS_REFERENCE_TRAINABLE_PARAMS

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_5"
CONFIG_DIR = ROOT / "configs/publication"


class _MockConvNeXtBackbone(nn.Module):
    """Lightweight deterministic mock matching DINOv3ConvNextModel hidden_states layout."""

    def __init__(self, *, stage_channels: tuple[int, int, int, int] = (96, 192, 384, 768)) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_sizes=list(stage_channels),
            depths=[3, 3, 9, 3],
        )
        self.s1 = nn.Conv2d(3, stage_channels[0], kernel_size=4, stride=4)
        self.s2 = nn.Conv2d(stage_channels[0], stage_channels[1], kernel_size=2, stride=2)
        self.s3 = nn.Conv2d(stage_channels[1], stage_channels[2], kernel_size=2, stride=2)
        self.s4 = nn.Conv2d(stage_channels[2], stage_channels[3], kernel_size=2, stride=2)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True) -> SimpleNamespace:
        h1 = self.s1(pixel_values)
        h2 = self.s2(h1)
        h3 = self.s3(h2)
        h4 = self.s4(h3)
        return SimpleNamespace(hidden_states=(pixel_values, h1, h2, h3, h4))


def test_convnext_spec_and_configs() -> None:
    assert "convnext_tiny_lvd1689m" in CONVNEXT_BACKBONE_SPECS
    spec = get_convnext_backbone_spec("convnext_tiny_lvd1689m")
    assert spec.model_id == "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
    assert spec.stage_channels == (96, 192, 384, 768)
    assert spec.stage_strides == (4, 8, 16, 32)
    assert spec.stage_indices == (1, 2, 3, 4)
    assert spec.image_mean == (0.485, 0.456, 0.406)
    assert spec.image_std == (0.229, 0.224, 0.225)
    assert spec.expected_safetensors_sha256 == CONVNEXT_TINY_EXPECTED_SHA256

    for name in ("stage_11_5_convnext_tiny_dino_unet.json", "stage_11_5_cuda_cluster_template.sh"):
        p = CONFIG_DIR / name
        assert p.is_file(), name
        assert "/Users/" not in p.read_text(encoding="utf-8"), name

    cfg = json.loads((CONFIG_DIR / "stage_11_5_convnext_tiny_dino_unet.json").read_text(encoding="utf-8"))
    assert cfg["expected_convnext_tiny_sha256"] == CONVNEXT_TINY_EXPECTED_SHA256
    assert cfg["training"]["epochs"] == 10
    assert cfg["training"]["seed"] == 20261210
    assert len(cfg["datasets"]["protected_splits_locked"]) == 2


def test_convnext_hierarchical_shapes_param_count_and_parity() -> None:
    spec = get_convnext_backbone_spec("convnext_tiny_lvd1689m")
    bb = _MockConvNeXtBackbone(stage_channels=spec.stage_channels)
    model = DinoUNetConvNeXtInspired(
        bb,
        stage_channels=spec.stage_channels,
        stage_indices=spec.stage_indices,
        stage_strides=spec.stage_strides,
        image_mean=spec.image_mean,
        image_std=spec.image_std,
    ).eval()

    counts = count_convnext_parameters(model)
    assert counts["trainable_params"] == CONVNEXT_TINY_REFERENCE_TRAINABLE_PARAMS == 2_911_993
    assert counts["trainable_delta_vs_vits"] == -12_288
    assert counts["trainable_params"] - counts["trainable_delta_vs_vits"] == VITS_REFERENCE_TRAINABLE_PARAMS

    x = torch.rand(2, 3, 256, 320, dtype=torch.float32)
    with torch.inference_mode():
        grids = model.extract_semantic_grids(x)
        assert [tuple(g.shape) for g in grids] == [
            (2, 96, 64, 80),
            (2, 192, 32, 40),
            (2, 384, 16, 20),
            (2, 768, 8, 10),
        ]
        y_on = model(x)
        y_ca = model.forward_from_semantic_grids(x, grids)
    assert tuple(y_on.shape) == (2, 1, 256, 320)
    assert torch.allclose(y_on, y_ca, atol=1e-6)

    # Non-divisible-by-32 input must fail cleanly
    with pytest.raises(ValueError, match="divisible by 32"):
        model.extract_semantic_grids(torch.rand(1, 3, 240, 320))


def test_convnext_checkpoint_roundtrip_and_vit_rejection(tmp_path: Path) -> None:
    spec = get_convnext_backbone_spec("convnext_tiny_lvd1689m")
    bb = _MockConvNeXtBackbone(stage_channels=spec.stage_channels)
    model = DinoUNetConvNeXtInspired(bb, stage_channels=spec.stage_channels).eval()

    ckpt = tmp_path / "convnext_test.pt"
    sha = save_convnext_dino_unet_checkpoint(
        ckpt, model, spec=spec, backbone_safetensors_sha256="deadbeef", extra_meta={"test": True}
    )
    assert len(sha) == 64

    reloaded, meta = load_convnext_dino_unet_checkpoint(ckpt, device="cpu", backbone=bb, verify_cache=False)
    assert meta["checkpoint_payload_meta"]["backbone_spec_key"] == "convnext_tiny_lvd1689m"
    x = torch.rand(1, 3, 256, 320)
    with torch.inference_mode():
        assert torch.allclose(model(x), reloaded(x), atol=1e-6)

    # Refuse ViT-formatted checkpoint payload loudly
    with pytest.raises(ValueError, match="Incompatible checkpoint format"):
        validate_convnext_checkpoint_compatibility(
            {"format": "logxy_publication_dino_unet_v1", "hidden_size": 384}, model
        )


def test_stage_11_5_exports_report_and_preservation() -> None:
    summary = json.loads((STAGE_DIR / "stage_11_5_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "11.5"
    assert summary["status"] == "completed_awaiting_approval"
    assert summary["convnext_tiny_backbone_sha256"] == CONVNEXT_TINY_EXPECTED_SHA256
    assert summary["vits_trainable_params"] == VITS_REFERENCE_TRAINABLE_PARAMS
    assert summary["convnext_trainable_params"] == CONVNEXT_TINY_REFERENCE_TRAINABLE_PARAMS
    assert summary["protected_ir_test_accessed"] is False
    assert summary["protected_aos_test_accessed"] is False
    assert summary["stage_11_6_executed"] is False
    assert summary["preserved_116sheet_workbook_sha256"].startswith("0d78e120")
    assert summary["preserved_stage11_2_workbook_sha256"].startswith("8d1543c8")
    assert summary["preserved_stage11_3_workbook_sha256"].startswith("e1de0e68")
    assert summary["preserved_stage11_4_workbook_sha256"].startswith("a23421c9")
    assert summary["cumulative_workbook_sheets"] == 39

    expected_csvs = [
        "checkpoint_and_efficiency_inventory.csv",
        "ir_training_history_convnext.csv",
        "ir_val600_comparison.csv",
        "ir_val600_visibility_pose_seq.csv",
        "ir_val600_small_target_quartiles.csv",
        "aos_summary.csv",
        "aos_all_arms.csv",
        "aos_loso.csv",
        "aos_per_scene.csv",
        "paired_bootstrap_ci.csv",
        "feature_person_bg_separation.csv",
        "feature_linear_cka.csv",
        "feature_target_activation.csv",
        "empty_forest_vegetation_fp.csv",
    ]
    for name in expected_csvs:
        p = STAGE_DIR / name
        assert p.is_file(), name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {name}"
        assert "/Users/" not in raw.decode("utf-8"), name
        with p.open(encoding="utf-8", newline="") as f:
            assert len(list(csv.DictReader(f))) >= 1, name

    report = ROOT / "docs/publication/stage_11_5_vit_vs_convnext_report.md"
    assert report.is_file()
    rtext = report.read_text(encoding="utf-8")
    assert "/Users/" not in rtext
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", rtext):
        target = match.group(1).split("#")[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        assert (report.parent / target).resolve().exists(), target

    for ext in ("*.pdf", "*.zip", "*.pt", "*.pth", "*.npz", "*.xlsx", "*.png"):
        assert not list(STAGE_DIR.rglob(ext))
