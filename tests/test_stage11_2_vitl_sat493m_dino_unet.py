"""Offline CPU-safe regression tests for Stage 11.2 (DINOv3 ViT-L/16 SAT-493M + Dino U-Net)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from forestpersons.segmentation.dino_unet import DinoUNetInspired
from forestpersons.segmentation.vitl_dino_unet import (
    BACKBONE_SPECS,
    VITS_REFERENCE_TRAINABLE_PARAMS,
    count_model_parameters,
    get_backbone_spec,
    load_publication_dino_unet_checkpoint,
    save_publication_dino_unet_checkpoint,
    validate_checkpoint_compatibility,
)

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_2"
CONFIG_DIR = ROOT / "configs/publication"


class _MockViTBackbone(nn.Module):
    """Lightweight deterministic mock matching DINOv3 hidden-state + register-token layout."""

    def __init__(self, *, hidden_size: int, num_layers: int, num_register_tokens: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_register_tokens = num_register_tokens
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            patch_size=16,
            num_register_tokens=num_register_tokens,
        )
        self.proj = nn.Conv2d(3, hidden_size, kernel_size=16, stride=16)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True) -> SimpleNamespace:
        b = pixel_values.shape[0]
        patches = self.proj(pixel_values).flatten(2).transpose(1, 2)  # (B, H*W, C)
        cls_and_reg = torch.zeros(
            b, 1 + self.num_register_tokens, self.hidden_size,
            device=pixel_values.device, dtype=patches.dtype,
        )
        seq = torch.cat([cls_and_reg, patches], dim=1)
        hidden_states = tuple(seq * (1.0 + 0.01 * i) for i in range(self.num_layers + 1))
        return SimpleNamespace(hidden_states=hidden_states)


def test_backbone_specs_separate_sat_and_web_normalization() -> None:
    sat = get_backbone_spec("vitl16_sat493m")
    web_l = get_backbone_spec("vitl16_lvd1689m")
    web_s = get_backbone_spec("vits16_lvd1689m")

    assert sat.layer_indices == (6, 12, 18, 24)
    assert web_l.layer_indices == (6, 12, 18, 24)
    assert web_s.layer_indices == (3, 6, 9, 12)
    assert sat.image_mean == (0.43, 0.411, 0.296)
    assert sat.image_std == (0.213, 0.156, 0.143)
    assert web_l.image_mean == (0.485, 0.456, 0.406)
    assert web_l.image_std == (0.229, 0.224, 0.225)
    assert sat.image_mean != web_l.image_mean
    assert sat.expected_safetensors_sha256 != web_l.expected_safetensors_sha256
    assert {"vits16_lvd1689m", "vitl16_sat493m", "vitl16_lvd1689m"}.issubset(BACKBONE_SPECS)


def test_vitl_register_token_slicing_param_counts_and_cached_equivalence() -> None:
    spec = get_backbone_spec("vitl16_sat493m")
    backbone = _MockViTBackbone(hidden_size=1024, num_layers=24, num_register_tokens=4)
    model = DinoUNetInspired(
        backbone,
        hidden_size=spec.hidden_size,
        layer_indices=spec.layer_indices,
        image_mean=spec.image_mean,
        image_std=spec.image_std,
    ).eval()

    counts = count_model_parameters(model)
    assert counts["trainable_params"] == 3_251_961
    assert counts["trainable_delta_vs_vits"] == 327_680
    assert counts["trainable_params"] - counts["trainable_delta_vs_vits"] == VITS_REFERENCE_TRAINABLE_PARAMS

    x = torch.rand(2, 3, 256, 320, dtype=torch.float32)
    with torch.inference_mode():
        grids = model.extract_semantic_grids(x)
        assert len(grids) == 4
        assert all(tuple(g.shape) == (2, 1024, 16, 20) for g in grids)
        logits_online = model(x)
        logits_cached = model.forward_from_semantic_grids(x, grids)

    assert tuple(logits_online.shape) == (2, 1, 256, 320)
    assert torch.allclose(logits_online, logits_cached, atol=1e-6)


def test_checkpoint_roundtrip_and_incompatible_vits_vitl_guard(tmp_path: Path) -> None:
    sat = get_backbone_spec("vitl16_sat493m")
    bb_l = _MockViTBackbone(hidden_size=1024, num_layers=24, num_register_tokens=4)
    model_l = DinoUNetInspired(
        bb_l,
        hidden_size=sat.hidden_size,
        layer_indices=sat.layer_indices,
        image_mean=sat.image_mean,
        image_std=sat.image_std,
    ).eval()

    ckpt = tmp_path / "vitl_test.pt"
    sha = save_publication_dino_unet_checkpoint(
        ckpt, model_l, spec=sat, backbone_safetensors_sha256="abc123", extra_meta={"test": True}
    )
    assert len(sha) == 64

    reloaded, meta = load_publication_dino_unet_checkpoint(
        ckpt, device="cpu", backbone=bb_l, verify_cache=False
    )
    assert meta["checkpoint_payload_meta"]["backbone_spec_key"] == "vitl16_sat493m"

    x = torch.rand(1, 3, 256, 320)
    with torch.inference_mode():
        assert torch.allclose(model_l(x), reloaded(x), atol=1e-6)

    # Refuse loading ViT-L checkpoint into ViT-S model
    bb_s = _MockViTBackbone(hidden_size=384, num_layers=12, num_register_tokens=4)
    model_s = DinoUNetInspired(bb_s, hidden_size=384, layer_indices=(3, 6, 9, 12))
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    with pytest.raises(ValueError, match="Incompatible checkpoint hidden_size"):
        validate_checkpoint_compatibility(payload, model_s)


def test_stage_11_2_configs_and_hygiene() -> None:
    for name in (
        "stage_11_2_vitl_sat493m_dino_unet.json",
        "stage_11_3_vitl_web_dino_unet.json",
        "stage_11_2_cuda_cluster_template.sh",
    ):
        p = CONFIG_DIR / name
        assert p.is_file(), name
        text = p.read_text(encoding="utf-8")
        assert "/Users/" not in text, name

    cfg_11_2 = json.loads((CONFIG_DIR / "stage_11_2_vitl_sat493m_dino_unet.json").read_text(encoding="utf-8"))
    cfg_11_3 = json.loads((CONFIG_DIR / "stage_11_3_vitl_web_dino_unet.json").read_text(encoding="utf-8"))
    assert cfg_11_2["backbone_spec"] == "vitl16_sat493m"
    assert cfg_11_3["backbone_spec"] == "vitl16_lvd1689m"
    assert cfg_11_3["status"] in (
        "prepared_not_executed_in_stage_11_2",
        "active",
        "completed_awaiting_approval",
    )
    assert cfg_11_2["training"] == cfg_11_3["training"]


def test_stage_11_2_report_exports_and_guardrails() -> None:
    summary = json.loads((STAGE_DIR / "stage_11_2_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "11.2"
    assert summary["status"] == "completed_awaiting_approval"
    assert summary["protected_ir_test_accessed"] is False
    assert summary["protected_aos_test_accessed"] is False
    assert summary["stage_11_3_executed"] is False
    assert len(summary["backbone_safetensors_sha256"]) == 64
    assert len(summary["trainable_checkpoint_sha256"]) == 64
    assert summary["preserved_internship_workbook_sha256"].startswith("0d78e120")

    expected_csvs = [
        "ir_training_history.csv",
        "ir_val600_comparison.csv",
        "ir_val600_visibility_pose.csv",
        "aos_overall_comparison.csv",
        "aos_all_arms_metrics.csv",
        "aos_loso_comparison.csv",
        "aos_per_scene.csv",
        "checkpoint_and_efficiency_inventory.csv",
    ]
    for name in expected_csvs:
        p = STAGE_DIR / name
        assert p.is_file(), name
        text = p.read_text(encoding="utf-8")
        assert "/Users/" not in text, name
        with p.open(encoding="utf-8", newline="") as f:
            assert len(list(csv.DictReader(f))) >= 1, name

    report = ROOT / "docs/publication/stage_11_2_vitl_sat493m_dino_unet_report.md"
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
