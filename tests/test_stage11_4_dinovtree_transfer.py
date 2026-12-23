"""Offline CPU-safe regression tests for Stage 11.4 (DINOvTree audit & transfer)."""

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
from forestpersons.segmentation.dinovtree_transfer import (
    DINOVTREE_BACKBONE_PREFIX,
    DINOVTREE_TASK_HEAD_PREFIX,
    DinoUNetWithQueryAdapter,
    EXPECTED_QUEBECTREES_SHA256,
    GlobalQueryCollapseAdapter,
    NativeDINOvTreeAttentionProbe,
    PositionEmbeddingSine2D,
    SpatialQueryCrossAttentionAdapter,
    inspect_dinovtree_checkpoint,
    map_dinovtree_backbone_state_to_hf,
)
from forestpersons.segmentation.vitl_dino_unet import BACKBONE_SPECS, get_backbone_spec

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_4"
CONFIG_DIR = ROOT / "configs/publication"


class _TinyHFViT(nn.Module):
    """Minimal mock HF DINOv3 ViT-B/16 module for offline weight-mapping & adapter tests."""

    def __init__(self, *, hidden_size: int = 32, num_layers: int = 12, num_heads: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            patch_size=16,
            num_register_tokens=4,
        )
        self.embeddings = nn.Module()
        self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.embeddings.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.embeddings.register_tokens = nn.Parameter(torch.zeros(1, 4, hidden_size))
        self.embeddings.patch_embeddings = nn.Conv2d(3, hidden_size, kernel_size=16, stride=16)

        self.model = nn.Module()
        layers = []
        for _ in range(num_layers):
            blk = nn.Module()
            blk.norm1 = nn.LayerNorm(hidden_size)
            attn = nn.Module()
            attn.q_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            attn.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            attn.v_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            attn.o_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            blk.attention = attn
            ls1 = nn.Module()
            ls1.lambda1 = nn.Parameter(torch.ones(hidden_size))
            blk.layer_scale1 = ls1
            blk.norm2 = nn.LayerNorm(hidden_size)
            mlp = nn.Module()
            mlp.up_proj = nn.Linear(hidden_size, hidden_size * 4, bias=True)
            mlp.down_proj = nn.Linear(hidden_size * 4, hidden_size, bias=True)
            blk.mlp = mlp
            ls2 = nn.Module()
            ls2.lambda1 = nn.Parameter(torch.ones(hidden_size))
            blk.layer_scale2 = ls2
            layers.append(blk)
        self.model.layer = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True) -> SimpleNamespace:
        b = pixel_values.shape[0]
        patches = self.embeddings.patch_embeddings(pixel_values).flatten(2).transpose(1, 2)
        prefix = torch.cat([self.embeddings.cls_token, self.embeddings.register_tokens], dim=1).expand(b, -1, -1)
        seq = torch.cat([prefix, patches], dim=1)
        hidden_states = tuple(seq * (1.0 + 0.01 * i) for i in range(self.num_layers + 1))
        return SimpleNamespace(hidden_states=hidden_states)


def _synthetic_dinovtree_state(*, hidden_size: int = 32, num_layers: int = 12, k_bias_val: float = 0.0) -> dict[str, torch.Tensor]:
    p = DINOVTREE_BACKBONE_PREFIX
    hp = DINOVTREE_TASK_HEAD_PREFIX
    gen = torch.Generator().manual_seed(20261223)

    def _r(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen) * 0.02

    sd: dict[str, torch.Tensor] = {
        f"{p}cls_token": _r(1, 1, hidden_size),
        # Meta DINOvTree stores mask_token as [1, C] while HF expects [1, 1, C]
        f"{p}mask_token": _r(1, hidden_size),
        f"{p}storage_tokens": _r(1, 4, hidden_size),
        f"{p}patch_embed.proj.weight": _r(hidden_size, 3, 16, 16),
        f"{p}patch_embed.proj.bias": _r(hidden_size),
        f"{p}norm.weight": torch.ones(hidden_size),
        f"{p}norm.bias": torch.zeros(hidden_size),
    }
    for i in range(num_layers):
        bp = f"{p}blocks.{i}."
        qkv_b = torch.zeros(3 * hidden_size)
        qkv_b[hidden_size : 2 * hidden_size] = k_bias_val
        sd.update({
            f"{bp}norm1.weight": torch.ones(hidden_size),
            f"{bp}norm1.bias": torch.zeros(hidden_size),
            f"{bp}attn.qkv.weight": _r(3 * hidden_size, hidden_size),
            f"{bp}attn.qkv.bias": qkv_b,
            f"{bp}attn.proj.weight": _r(hidden_size, hidden_size),
            f"{bp}attn.proj.bias": _r(hidden_size),
            f"{bp}ls1.gamma": torch.ones(hidden_size),
            f"{bp}norm2.weight": torch.ones(hidden_size),
            f"{bp}norm2.bias": torch.zeros(hidden_size),
            f"{bp}mlp.fc1.weight": _r(hidden_size * 4, hidden_size),
            f"{bp}mlp.fc1.bias": _r(hidden_size * 4),
            f"{bp}mlp.fc2.weight": _r(hidden_size, hidden_size * 4),
            f"{bp}mlp.fc2.bias": _r(hidden_size),
            f"{bp}ls2.gamma": torch.ones(hidden_size),
        })
    sd.update({
        f"{hp}norm1.weight": torch.ones(hidden_size),
        f"{hp}norm1.bias": torch.zeros(hidden_size),
        f"{hp}norm2.weight": torch.ones(hidden_size),
        f"{hp}norm2.bias": torch.zeros(hidden_size),
        f"{hp}mlp_cls.fc1.weight": _r(hidden_size * 4, hidden_size),
        f"{hp}mlp_cls.fc1.bias": torch.zeros(hidden_size * 4),
        f"{hp}mlp_cls.fc2.weight": _r(hidden_size, hidden_size * 4),
        f"{hp}mlp_cls.fc2.bias": torch.zeros(hidden_size),
        f"{hp}mlp_height.fc1.weight": _r(hidden_size * 4, hidden_size),
        f"{hp}mlp_height.fc1.bias": torch.zeros(hidden_size * 4),
        f"{hp}mlp_height.fc2.weight": _r(hidden_size, hidden_size * 4),
        f"{hp}mlp_height.fc2.bias": torch.zeros(hidden_size),
        f"{hp}query_token_cls": _r(1, 1, hidden_size),
        f"{hp}query_token_height": _r(1, 1, hidden_size),
        f"{hp}cross_attn_cls.q_proj.weight": _r(hidden_size, hidden_size),
        f"{hp}cross_attn_cls.q_proj.bias": torch.zeros(hidden_size),
        f"{hp}cross_attn_cls.k_proj.weight": _r(hidden_size, hidden_size),
        f"{hp}cross_attn_cls.k_proj.bias": torch.zeros(hidden_size),
        f"{hp}cross_attn_height.q_proj.weight": _r(hidden_size, hidden_size),
        f"{hp}cross_attn_height.q_proj.bias": torch.zeros(hidden_size),
        f"{hp}cross_attn_height.k_proj.weight": _r(hidden_size, hidden_size),
        f"{hp}cross_attn_height.k_proj.bias": torch.zeros(hidden_size),
    })
    return sd


def test_stage_11_4_backbone_specs_and_configs() -> None:
    assert {"vits16_lvd1689m", "vitl16_sat493m", "vitl16_lvd1689m", "vitb16_lvd1689m", "vitb16_dinovtree_qt"}.issubset(BACKBONE_SPECS)
    b_web = get_backbone_spec("vitb16_lvd1689m")
    b_dt = get_backbone_spec("vitb16_dinovtree_qt")
    assert b_web.hidden_size == b_dt.hidden_size == 768
    assert b_web.layer_indices == b_dt.layer_indices == (3, 6, 9, 12)
    assert b_web.image_mean == b_dt.image_mean == (0.485, 0.456, 0.406)
    assert len(EXPECTED_QUEBECTREES_SHA256) == 64

    for name in ("stage_11_4_dinovtree_transfer.json", "stage_11_4_cuda_cluster_template.sh"):
        p = CONFIG_DIR / name
        assert p.is_file(), name
        assert "/Users/" not in p.read_text(encoding="utf-8"), name

    cfg = json.loads((CONFIG_DIR / "stage_11_4_dinovtree_transfer.json").read_text(encoding="utf-8"))
    assert cfg["expected_dinovtree_qt_sha256"] == EXPECTED_QUEBECTREES_SHA256
    assert cfg["training"]["epochs"] == 10
    assert len(cfg["datasets"]["protected_splits_locked"]) == 3


def test_dinovtree_inspection_mapping_and_k_bias_guard() -> None:
    sd = _synthetic_dinovtree_state(hidden_size=32, num_layers=12, k_bias_val=0.0)
    audit = inspect_dinovtree_checkpoint(sd, file_sha256="a" * 64, file_size_bytes=1234)
    assert audit["transferable_backbone_params"] > 0
    assert audit["non_transferable_head_params"] > 0

    hf = _TinyHFViT(hidden_size=32, num_layers=12)
    info = map_dinovtree_backbone_state_to_hf(sd, hf, num_layers=12, hidden_size=32, load_into_model=True)
    assert info["missing_non_rope"] == []
    assert info["unexpected"] == []
    assert info["max_k_bias_abs"] == 0.0
    assert len(info["block_rel_l2_pct"]) == 12
    assert torch.allclose(hf.embeddings.mask_token, sd[f"{DINOVTREE_BACKBONE_PREFIX}mask_token"].reshape(1, 1, 32))

    # Non-zero k_proj bias must be rejected loudly
    sd_bad = _synthetic_dinovtree_state(hidden_size=32, num_layers=12, k_bias_val=0.1)
    with pytest.raises(ValueError, match="non-zero k_proj bias"):
        map_dinovtree_backbone_state_to_hf(sd_bad, hf, num_layers=12, hidden_size=32, load_into_model=True)


def test_spatial_query_adapter_probe_and_global_collapse() -> None:
    pe = PositionEmbeddingSine2D(16)
    pos = pe(torch.zeros(2, 16 * 20, 32), 16, 20)
    assert tuple(pos.shape) == (2, 320, 32)

    adapter = SpatialQueryCrossAttentionAdapter(16, num_queries=4, num_heads=4)
    fmap = torch.randn(2, 16, 8, 10)
    out, attn = adapter(fmap)
    assert tuple(out.shape) == (2, 16, 8, 10)
    assert tuple(attn.shape) == (2, 4, 4, 8, 10)
    # Zero-initialized tanh(alpha) means initial output matches input identically
    assert torch.allclose(out, fmap, atol=1e-6)

    collapse = GlobalQueryCollapseAdapter(16, num_heads=4)
    c_out, c_attn = collapse(fmap)
    assert tuple(c_out.shape) == (2, 16, 8, 10)
    assert tuple(c_attn.shape) == (2, 4, 1, 8, 10)
    # Every spatial cell in global collapse receives the identical vector
    assert torch.allclose(c_out[:, :, 0, 0], c_out[:, :, -1, -1], atol=1e-6)

    # Native probe reconstructs normalized spatial attention maps summing to 1
    sd = _synthetic_dinovtree_state(hidden_size=32, num_layers=12)
    probe = NativeDINOvTreeAttentionProbe.from_dinovtree_state(sd, dim=32, num_heads=4)
    p_out = probe(torch.randn(1, 32, 8, 10))
    assert tuple(p_out["attn_cls"].shape) == (1, 8, 10)
    assert tuple(p_out["attn_height"].shape) == (1, 8, 10)
    assert torch.isclose(p_out["attn_cls"].sum(), torch.tensor(1.0), atol=1e-5)

    # Full DinoUNetWithQueryAdapter online vs cached equivalence + trainable roundtrip
    hf = _TinyHFViT(hidden_size=32, num_layers=12)
    base = DinoUNetInspired(hf, hidden_size=32, layer_indices=(3, 6, 9, 12)).eval()
    wrapped = DinoUNetWithQueryAdapter(base, mode="spatial_query", num_queries=4, num_heads=4).eval()
    x = torch.rand(1, 3, 128, 160)
    with torch.inference_mode():
        grids = base.extract_semantic_grids(x)
        y_on = wrapped(x)
        y_ca = wrapped.forward_from_semantic_grids(x, grids)
    assert tuple(y_on.shape) == (1, 1, 128, 160)
    assert torch.allclose(y_on, y_ca, atol=1e-6)
    wrapped.load_trainable_state_dict(wrapped.trainable_state_dict())


def test_stage_11_4_exports_report_and_preservation() -> None:
    summary = json.loads((STAGE_DIR / "stage_11_4_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "11.4"
    assert summary["status"] == "completed_awaiting_approval"
    assert summary["dinovtree_quebectrees_sha256"] == EXPECTED_QUEBECTREES_SHA256
    assert summary["mapping_missing_non_rope"] == []
    assert summary["mapping_max_k_bias_abs"] == 0.0
    assert summary["protected_rgb_test_accessed"] is False
    assert summary["protected_ir_test_accessed"] is False
    assert summary["protected_aos_test_accessed"] is False
    assert summary["stage_11_5_executed"] is False
    assert summary["preserved_116sheet_workbook_sha256"].startswith("0d78e120")
    assert summary["preserved_stage11_2_workbook_sha256"].startswith("8d1543c8")
    assert summary["preserved_stage11_3_workbook_sha256"].startswith("e1de0e68")
    assert summary["cumulative_workbook_sheets"] == 29

    expected_csvs = [
        "checkpoint_transfer_inventory.csv",
        "compatibility_matrix.csv",
        "backbone_weight_drift.csv",
        "training_history.csv",
        "rgb_4arm_results.csv",
        "ir_4arm_results.csv",
        "ir_spatial_collapse_diagnostic.csv",
        "aos_4arm_mr25_summary.csv",
        "aos_4arm_loso.csv",
        "paired_bootstrap_ci.csv",
        "feature_person_bg_separation.csv",
        "feature_linear_cka.csv",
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

    report = ROOT / "docs/publication/stage_11_4_dinovtree_investigation_report.md"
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
