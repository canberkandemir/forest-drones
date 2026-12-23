"""Offline CPU-safe regression tests for Stage 11.6 (Thermal -> AOS Self-Distillation)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
import torch

from forestpersons.segmentation.self_distillation import (
    CANONICAL_AOS_DISTILL_MODES,
    EMPTY_AOS_SCENES,
    POSITIVE_AOS_SCENES,
    MultiScaleFeatureDistillationLoss,
    channel_standardize,
    compute_feature_alignment_metrics,
    verify_fold_disjointness,
)

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_6"
CONFIG_DIR = ROOT / "configs/publication"


def test_stage_11_6_configs_and_spec_freeze_hygiene() -> None:
    for p in (
        CONFIG_DIR / "stage_11_6_self_distillation.json",
        CONFIG_DIR / "stage_11_6_cuda_cluster_template.sh",
        ROOT / "docs/publication/stage_11_6_spec_freeze.md",
    ):
        assert p.is_file(), p.name
        assert "/Users/" not in p.read_text(encoding="utf-8"), p.name

    cfg = json.loads((CONFIG_DIR / "stage_11_6_self_distillation.json").read_text(encoding="utf-8"))
    assert cfg["distillation_type"] == "cross_representation_thermal_to_aos_non_contrastive"
    assert cfg["teacher"]["frozen"] is True
    assert cfg["student"]["frozen_backbone"] is True
    assert cfg["aos_distill_modes"] == list(CANONICAL_AOS_DISTILL_MODES)
    assert len(CANONICAL_AOS_DISTILL_MODES) == 10
    assert cfg["training"]["epochs"] == 10
    assert cfg["training"]["seed"] == 20261210


def test_verify_fold_disjointness_blocks_leakage() -> None:
    tr = verify_fold_disjointness([s for s in POSITIVE_AOS_SCENES if s != "O6"], "O6")
    assert tr == ("O1", "O2", "O3", "O4", "O5")

    with pytest.raises(ValueError, match="Scene leakage"):
        verify_fold_disjointness(["O1", "O2", "O6"], "O6")

    for emp in EMPTY_AOS_SCENES:
        with pytest.raises(ValueError, match="Empty-forest leakage"):
            verify_fold_disjointness(["O1", "O2", emp], "O6")

    with pytest.raises(ValueError, match="Protected TEST scene leakage"):
        verify_fold_disjointness(["O1", "F0"], "O6")

    with pytest.raises(ValueError, match="Protected TEST scene"):
        verify_fold_disjointness(["O1", "O2"], "F1")


def test_multiscale_distillation_loss_identity_and_detached_teacher() -> None:
    gen = torch.Generator().manual_seed(20261223)
    s_feats = [torch.randn(2, c, h, w, generator=gen, requires_grad=True) for c, h, w in [(8, 8, 10), (16, 4, 5)]]
    t_feats = [f.detach().clone().requires_grad_(True) for f in s_feats]
    s_logits = torch.zeros(2, 1, 16, 20, requires_grad=True)
    t_probs = torch.full((2, 1, 16, 20), 0.8, requires_grad=True)

    # Exact identity features give zero feature loss
    crit = MultiScaleFeatureDistillationLoss(lambda_feat=0.5, lambda_prob=0.0)
    out_id = crit(s_feats, t_feats)
    assert float(out_id["feat_loss"].item()) < 1e-6
    assert float(out_id["cos_loss"].item()) < 1e-6
    assert float(out_id["l2_loss"].item()) < 1e-6

    # Perturbed student sends gradients ONLY to student, never teacher
    s_pert = [torch.randn(2, c, h, w, generator=gen, requires_grad=True) for c, h, w in [(8, 8, 10), (16, 4, 5)]]
    crit_full = MultiScaleFeatureDistillationLoss(lambda_feat=0.5, lambda_prob=0.25)
    out = crit_full(s_pert, t_feats, student_logits=s_logits, teacher_probs=t_probs)
    out["loss"].backward()
    assert all(f.grad is not None and f.grad.norm() > 0 for f in s_pert)
    assert s_logits.grad is not None and s_logits.grad.norm() > 0
    assert all(f.grad is None for f in t_feats)
    assert t_probs.grad is None

    # Channel standardization is zero-mean unit-std per spatial map
    z = channel_standardize(s_pert[0].detach())
    assert float(z.mean(dim=(-2, -1)).abs().max().item()) < 1e-5

    # Alignment metrics return exact 1.0 cos / 0.0 RMSE on identical maps
    al = compute_feature_alignment_metrics(t_feats, t_feats, scale_names=("F4", "F8"))
    assert al["F4"]["cos_sim_mean"] == pytest.approx(1.0, abs=1e-5)
    assert al["F4"]["std_l2_rmse"] == pytest.approx(0.0, abs=1e-5)


def test_stage_11_6_exports_report_and_preservation() -> None:
    summary = json.loads((STAGE_DIR / "stage_11_6_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "11.6"
    assert summary["status"] == "completed_awaiting_approval"
    assert summary["distillation_type"] == "cross_representation_thermal_to_aos_non_contrastive"
    assert summary["contrastive_kd_executed"] is False
    assert summary["stage_11_7_executed"] is False
    assert summary["protected_ir_test_accessed"] is False
    assert summary["protected_aos_test_accessed"] is False
    assert summary["n_models_trained"] == 13
    assert summary["preserved_116sheet_workbook_sha256"].startswith("0d78e120")
    assert summary["preserved_stage11_2_workbook_sha256"].startswith("8d1543c8")
    assert summary["preserved_stage11_3_workbook_sha256"].startswith("e1de0e68")
    assert summary["preserved_stage11_4_workbook_sha256"].startswith("a23421c9")
    assert summary["preserved_stage11_5_workbook_sha256"].startswith("2bc6cadc")
    assert summary["cumulative_workbook_sheets"] == 49

    expected_csvs = [
        "checkpoint_inventory.csv",
        "training_history.csv",
        "feature_alignment_oof.csv",
        "ir_val600_comparison.csv",
        "ir_val600_visibility_pose_seq.csv",
        "aos_summary.csv",
        "aos_oof_families.csv",
        "aos_oof_per_scene.csv",
        "paired_bootstrap_ci.csv",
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

    report = ROOT / "docs/publication/stage_11_6_self_distillation_report.md"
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
