"""CPU-safe offline unit & artifact verification tests for Stage 11.12D."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from forestpersons.segmentation.sat_cross_modal_distillation import (
    CrossDimDistillationBridge,
    ForegroundAwareCrossDimDistillationLoss,
    verify_fold_disjointness,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/publication/stage_11_12d_sat_cross_modal_distill.json"
DOC_DIR = ROOT / "docs/publication/stage_11_12d"
REPORT_PATH = ROOT / "docs/publication/stage_11_12d_sat_cross_modal_distill_report.md"


def test_cross_dim_bridge_shapes_and_exact_param_count() -> None:
    bridge = CrossDimDistillationBridge(
        pyramid_channels=(32, 64, 128, 256),
        adapter_dim=128,
        teacher_embed_dim=1024,
        use_semantic_bridge=True,
    )
    info = bridge.param_breakdown()
    assert info["pyramid_proj_params"] == 87_520
    assert info["semantic_proj_params"] == 532_480
    assert info["total_bridge_params"] == 620_000
    assert info["inference_overhead_params"] == 0

    fapm = [torch.randn(2, c, h, w) for c, h, w in ((32, 64, 80), (64, 32, 40), (128, 16, 20), (256, 8, 10))]
    fused = [torch.randn(2, 128, h, w) for h, w in ((64, 80), (32, 40), (16, 20), (8, 10))]
    p_out = bridge.project_pyramid(fapm)
    s_out = bridge.project_semantic(fused, (16, 20))
    assert [tuple(t.shape) for t in p_out] == [tuple(t.shape) for t in fapm]
    assert [tuple(t.shape) for t in s_out] == [(2, 1024, 16, 20)] * 4


def test_fg_aware_loss_detach_finite_and_uniform_equivalence() -> None:
    torch.manual_seed(0)
    sf = [torch.randn(2, c, h, w, requires_grad=True) for c, h, w in ((32, 16, 20), (64, 8, 10), (128, 4, 5), (256, 2, 3))]
    tf = [torch.randn(2, c, h, w, requires_grad=True) for c, h, w in ((32, 16, 20), (64, 8, 10), (128, 4, 5), (256, 2, 3))]
    ss = [torch.randn(2, 1024, 8, 10, requires_grad=True) for _ in range(4)]
    ts = [torch.randn(2, 1024, 8, 10, requires_grad=True) for _ in range(4)]
    tp = torch.rand(2, 1, 16, 20)

    crit_fg = ForegroundAwareCrossDimDistillationLoss(
        lambda_feat=0.5, lambda_sem=0.2, lambda_ctr=0.1, lambda_sem_ctr=0.05,
        alpha_fg=4.0, anchors_per_scale=(16, 16, 10, 6), sem_anchors_per_scale=(16, 16, 16, 16),
    )
    out = crit_fg(sf, tf, student_sem_proj=ss, teacher_sem=ts, teacher_probs=tp)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in sf + ss)
    # Teacher must NEVER receive gradients
    assert all(x.grad is None for x in tf + ts)

    # alpha_fg = 0.0 must match teacher_probs=None identically
    crit_u = ForegroundAwareCrossDimDistillationLoss(lambda_feat=0.5, lambda_sem=0.0, lambda_ctr=0.0, alpha_fg=0.0)
    o1 = crit_u(sf, tf, teacher_probs=tp)["loss"].item()
    o2 = crit_u(sf, tf, teacher_probs=None)["loss"].item()
    assert o1 == pytest.approx(o2, abs=1e-6)


def test_fold_disjointness_and_config_invariants() -> None:
    with pytest.raises(ValueError):
        verify_fold_disjointness(["O1", "O6"], "O6")
    with pytest.raises(ValueError):
        verify_fold_disjointness(["O1", "F8"], "O6")
    with pytest.raises(ValueError):
        verify_fold_disjointness(["O1", "F0"], "O6")
    assert verify_fold_disjointness(["O1", "O2", "O3", "O4", "O5"], "O6") == ("O1", "O2", "O3", "O4", "O5")

    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["stage"] == "11.12D"
    assert cfg["frozen_winner_changed"] is False
    assert len(cfg["preserved_workbooks_sha256"]) == 13
    assert cfg["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert "SAT-493M" in cfg["teachers_and_refs"]["vitl_sat_norm"]


def test_stage_11_12d_artifacts_if_present() -> None:
    summary_path = DOC_DIR / "stage_11_12d_summary.json"
    if not summary_path.is_file():
        pytest.skip("Stage 11.12D artifacts not generated yet")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "11.12D"
    assert summary["protected_test_accessed"] is False
    assert summary["airesq_zip_reopened"] is False
    assert summary["frozen_winner_changed"] is False
    assert summary["workbook_out_sheets"] == 121
    assert len(summary["preserved_workbooks_sha256"]) == 13
    assert summary["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert summary["wandb"]["url"].startswith("https://")
    expected_csvs = [
        "architecture_and_projection_audit.csv",
        "training_and_feature_alignment.csv",
        "ir_val600_distillation_arms.csv",
        "ir_body_fragmentation_and_fp_taxonomy.csv",
        "aos_40vp_strict_oof_loso.csv",
        "aos_40vp_per_scene_and_empty_clutter.csv",
        "pop_dev200_zeroshot_transfer.csv",
        "tier2_synthetic_boundary_evaluation.csv",
        "multiseed_stability_fold_o6.csv",
        "paired_bootstrap_holm_ci.csv",
    ]
    for name in expected_csvs + ["stage_11_12d_summary.json"]:
        p = DOC_DIR / name
        assert p.is_file(), name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, name
        assert "/Users/" not in raw.decode("utf-8"), name
    assert REPORT_PATH.is_file()
    assert b"\r\n" not in REPORT_PATH.read_bytes()
    assert "/Users/" not in REPORT_PATH.read_text(encoding="utf-8")
