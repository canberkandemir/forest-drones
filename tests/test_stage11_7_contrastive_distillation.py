"""Offline CPU-safe regression tests for Stage 11.7 (Contrastive Thermal -> AOS KD)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from forestpersons.segmentation.contrastive_distillation import (
    CANONICAL_AOS_DISTILL_MODES,
    EMPTY_AOS_SCENES,
    POSITIVE_AOS_SCENES,
    SpatialContrastiveDistillationLoss,
    sample_salience_balanced_anchor_indices,
    verify_fold_disjointness,
)

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_7"
CONFIG_DIR = ROOT / "configs/publication"


def test_stage_11_7_configs_and_spec_freeze_hygiene() -> None:
    for p in (
        CONFIG_DIR / "stage_11_7_contrastive_distillation.json",
        CONFIG_DIR / "stage_11_7_cuda_cluster_template.sh",
        ROOT / "docs/publication/stage_11_7_spec_freeze.md",
    ):
        assert p.is_file(), p.name
        assert "/Users/" not in p.read_text(encoding="utf-8"), p.name

    cfg = json.loads((CONFIG_DIR / "stage_11_7_contrastive_distillation.json").read_text(encoding="utf-8"))
    assert cfg["distillation_type"] == "cross_representation_thermal_to_aos_contrastive"
    assert cfg["teacher"]["frozen"] is True
    assert cfg["student"]["frozen_backbone"] is True
    assert cfg["aos_distill_modes"] == list(CANONICAL_AOS_DISTILL_MODES)
    assert cfg["training"]["epochs"] == 10
    assert cfg["training"]["seed"] == 20261210
    assert set(cfg["arms"].keys()) == {"arm2_contrastive_kd", "arm2b_feat_contrastive_kd"}
    assert cfg["arms"]["arm2_contrastive_kd"]["folds"] == list(POSITIVE_AOS_SCENES)
    assert cfg["arms"]["arm2b_feat_contrastive_kd"]["folds"] == list(POSITIVE_AOS_SCENES)


def test_stage_11_7_fold_disjointness_guard() -> None:
    tr = verify_fold_disjointness([s for s in POSITIVE_AOS_SCENES if s != "O3"], "O3")
    assert tr == ("O1", "O2", "O4", "O5", "O6")
    with pytest.raises(ValueError, match="Scene leakage"):
        verify_fold_disjointness(["O1", "O3"], "O3")
    for emp in EMPTY_AOS_SCENES:
        with pytest.raises(ValueError, match="Empty-forest leakage"):
            verify_fold_disjointness(["O1", emp], "O3")
    with pytest.raises(ValueError, match="Protected TEST scene"):
        verify_fold_disjointness(["O1", "F2"], "O3")


def test_salience_balanced_anchor_sampling_deterministic() -> None:
    probs = np.zeros((2, 16, 20), dtype=np.float32)
    probs[0, 2:6, 4:8] = 0.9  # 16 salient pixels
    probs[1, 0:4, 0:10] = 0.8  # 40 salient pixels

    idx1 = sample_salience_balanced_anchor_indices(probs, 32, salience_thr=0.15, salient_frac=0.5, rng=np.random.default_rng(7))
    idx2 = sample_salience_balanced_anchor_indices(probs, 32, salience_thr=0.15, salient_frac=0.5, rng=np.random.default_rng(7))
    assert idx1.shape == (2, 32)
    assert np.array_equal(idx1, idx2)
    # Image 0 has exactly 16 salient pixels -> all 16 should be captured when target_sal=16
    sal_hit_0 = int((probs[0].reshape(-1)[idx1[0]] >= 0.15).sum())
    assert sal_hit_0 == 16
    # Image 1 has 40 salient pixels -> exactly 16 salient + 16 background
    sal_hit_1 = int((probs[1].reshape(-1)[idx1[1]] >= 0.15).sum())
    assert sal_hit_1 == 16
    # Unique indices per image
    assert len(set(idx1[0].tolist())) == 32
    assert len(set(idx1[1].tolist())) == 32

    # When n_anchors >= H*W, returns full grid
    full_idx = sample_salience_balanced_anchor_indices(probs, 500)
    assert full_idx.shape == (2, 320)


def test_contrastive_loss_gradients_alignment_and_fn_guard() -> None:
    gen = torch.Generator().manual_seed(20261223)
    t_feats = [torch.randn(2, c, h, w, generator=gen, requires_grad=True) for c, h, w in [(8, 8, 10), (16, 4, 5)]]
    t_probs = torch.full((2, 1, 16, 20), 0.1, requires_grad=True)

    # Identical student achieves strictly lower InfoNCE loss than random student
    crit = SpatialContrastiveDistillationLoss(
        lambda_ctr=0.10, lambda_feat=0.0, temperature=0.10,
        fn_cos_threshold=0.85, neighbor_radius=1, anchors_per_scale=(24, 20),
    )
    s_aligned = [f.detach().clone().requires_grad_(True) for f in t_feats]
    s_random = [torch.randn(2, c, h, w, generator=gen, requires_grad=True) for c, h, w in [(8, 8, 10), (16, 4, 5)]]
    out_al = crit(s_aligned, t_feats, teacher_probs=t_probs, rng=np.random.default_rng(11))
    out_rd = crit(s_random, t_feats, teacher_probs=t_probs, rng=np.random.default_rng(11))
    assert float(out_al["ctr_loss"].item()) < float(out_rd["ctr_loss"].item())
    assert out_al["pos_sim_mean"] == pytest.approx(1.0, abs=1e-5)

    # Combined Arm 2b sends finite gradients strictly to student, never teacher
    crit_comb = SpatialContrastiveDistillationLoss(
        lambda_ctr=0.10, lambda_feat=0.50, temperature=0.10,
        fn_cos_threshold=0.85, neighbor_radius=1, anchors_per_scale=(24, 20),
    )
    out_c = crit_comb(s_random, t_feats, teacher_probs=t_probs, rng=np.random.default_rng(11))
    assert torch.isfinite(out_c["loss"])
    assert float(out_c["feat_loss"].item()) > 0.0
    out_c["loss"].backward()
    assert all(f.grad is not None and torch.isfinite(f.grad).all() and f.grad.norm() > 0 for f in s_random)
    assert all(f.grad is None for f in t_feats)
    assert t_probs.grad is None

    # FN guard masks more negatives than noguard on identical-direction constant teacher maps
    t_const = [torch.ones(2, 8, 4, 5)]
    s_test = [torch.randn(2, 8, 4, 5, generator=gen)]
    c_guard = SpatialContrastiveDistillationLoss(
        lambda_ctr=0.1, temperature=0.1, fn_cos_threshold=0.85, neighbor_radius=1, anchors_per_scale=(20,),
    )
    c_noguard = SpatialContrastiveDistillationLoss(
        lambda_ctr=0.1, temperature=0.1, fn_cos_threshold=1.01, neighbor_radius=0, anchors_per_scale=(20,),
    )
    og = c_guard(s_test, t_const, rng=np.random.default_rng(0))
    ong = c_noguard(s_test, t_const, rng=np.random.default_rng(0))
    assert torch.isfinite(og["loss"])
    # Guard falls back to cross-image (~20/39) whereas noguard leaves all 39/39 unmasked
    assert og["valid_neg_frac"] < ong["valid_neg_frac"]
    assert ong["valid_neg_frac"] == pytest.approx(1.0, abs=1e-5)


def test_stage_11_7_exports_report_and_preservation() -> None:
    summary = json.loads((STAGE_DIR / "stage_11_7_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "11.7"
    assert summary["status"] == "completed_awaiting_approval"
    assert summary["distillation_type"] == "cross_representation_thermal_to_aos_contrastive"
    assert summary["protected_ir_test_accessed"] is False
    assert summary["protected_aos_test_accessed"] is False
    assert summary["stage_11_8_executed"] is False
    assert summary["n_models_trained"] == 15
    assert summary["preserved_116sheet_workbook_sha256"].startswith("0d78e120")
    assert summary["preserved_stage11_2_workbook_sha256"].startswith("8d1543c8")
    assert summary["preserved_stage11_3_workbook_sha256"].startswith("e1de0e68")
    assert summary["preserved_stage11_4_workbook_sha256"].startswith("a23421c9")
    assert summary["preserved_stage11_5_workbook_sha256"].startswith("2bc6cadc")
    assert summary["preserved_stage11_6_workbook_sha256"].startswith("e161d9c8")
    assert summary["cumulative_workbook_sheets"] == 60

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
        "o6_temperature_fn_guard_ablation.csv",
    ]
    for name in expected_csvs:
        p = STAGE_DIR / name
        assert p.is_file(), name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {name}"
        assert "/Users/" not in raw.decode("utf-8"), name
        with p.open(encoding="utf-8", newline="") as f:
            assert len(list(csv.DictReader(f))) >= 1, name

    report = ROOT / "docs/publication/stage_11_7_contrastive_distillation_report.md"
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
