"""Offline CPU-safe regression tests for Stage 11.3 (ViT-S Web vs ViT-L Web vs ViT-L SAT-493M)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from forestpersons.segmentation.stage11_3_analysis import (
    compute_binary_auroc,
    linear_cka,
    mean_cosine_similarity_matched,
    paired_f1_bootstrap_ci,
    paired_ratio_bootstrap_ci,
    patch_person_background_separation,
)
from forestpersons.segmentation.vitl_dino_unet import get_backbone_spec

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_3"
CONFIG_DIR = ROOT / "configs/publication"


def test_stage_11_3_vitl_web_spec_and_configs() -> None:
    web = get_backbone_spec("vitl16_lvd1689m")
    sat = get_backbone_spec("vitl16_sat493m")
    assert web.model_id == "facebook/dinov3-vitl16-pretrain-lvd1689m"
    assert web.layer_indices == sat.layer_indices == (6, 12, 18, 24)
    assert web.image_mean == (0.485, 0.456, 0.406)
    assert web.image_std == (0.229, 0.224, 0.225)
    assert web.expected_safetensors_sha256 == "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"

    for name in ("stage_11_3_vitl_web_dino_unet.json", "stage_11_3_cuda_cluster_template.sh"):
        p = CONFIG_DIR / name
        assert p.is_file(), name
        assert "/Users/" not in p.read_text(encoding="utf-8"), name

    cfg_11_2 = json.loads((CONFIG_DIR / "stage_11_2_vitl_sat493m_dino_unet.json").read_text(encoding="utf-8"))
    cfg_11_3 = json.loads((CONFIG_DIR / "stage_11_3_vitl_web_dino_unet.json").read_text(encoding="utf-8"))
    assert cfg_11_2["training"] == cfg_11_3["training"]
    assert cfg_11_2["decoder"] == cfg_11_3["decoder"]


def test_stage_11_3_analysis_helpers_math() -> None:
    # AUROC with perfect separation and ties
    assert compute_binary_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert compute_binary_auroc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5

    # Linear CKA self-similarity == 1.0 and orthogonal invariance
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 12))
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    assert abs(linear_cka(x, x) - 1.0) < 1e-10
    assert abs(linear_cka(x, x @ q) - 1.0) < 1e-10

    # Cosine similarity self == 1.0
    assert abs(mean_cosine_similarity_matched(x, x) - 1.0) < 1e-10

    # Patch separation perfect cluster
    fg = np.ones((10, 8)) + 0.05 * rng.normal(size=(10, 8))
    bg = -np.ones((20, 8)) + 0.05 * rng.normal(size=(20, 8))
    sep = patch_person_background_separation(
        np.vstack([fg, bg]), np.array([True] * 10 + [False] * 20)
    )
    assert sep["centroid_auroc"] == 1.0
    assert sep["fg_bg_centroid_cos_dist"] > 1.8

    # Deterministic paired bootstrap
    ta = np.array([1, 1, 0, 1, 0, 1])
    tb = np.array([1, 1, 1, 1, 1, 1])
    g = np.ones(6)
    r1 = paired_ratio_bootstrap_ci(ta, g, tb, g, num_resamples=500, seed=123)
    r2 = paired_ratio_bootstrap_ci(ta, g, tb, g, num_resamples=500, seed=123)
    assert r1 == r2
    assert r1["delta_b_minus_a"] > 0.0

    f1_res = paired_f1_bootstrap_ci(ta, np.zeros(6), g - ta, tb, np.zeros(6), g - tb, num_resamples=500, seed=123)
    assert f1_res["delta_b_minus_a"] > 0.0


def test_stage_11_3_exports_report_and_preservation() -> None:
    summary = json.loads((STAGE_DIR / "stage_11_3_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "11.3"
    assert summary["status"] == "completed_awaiting_approval"
    assert summary["protected_ir_test_accessed"] is False
    assert summary["protected_aos_test_accessed"] is False
    assert summary["stage_11_4_executed"] is False
    assert summary["sat_493m_retrained"] is False
    assert summary["preserved_internship_workbook_sha256"].startswith("0d78e120")
    assert len(summary["preserved_stage11_2_workbook_sha256"]) == 64
    assert len(summary["vitl_web_backbone_sha256"]) == 64
    assert len(summary["vitl_web_trainable_ckpt_sha256"]) == 64
    assert summary["cumulative_workbook_sheets"] == 20

    expected_csvs = [
        "ir_training_history_vitl_web.csv",
        "ir_val600_3way_comparison.csv",
        "ir_val600_visibility_pose_seq.csv",
        "aos_3way_summary.csv",
        "aos_3way_all_arms.csv",
        "aos_3way_loso.csv",
        "aos_3way_per_scene.csv",
        "paired_bootstrap_ci.csv",
        "feature_person_bg_separation.csv",
        "feature_linear_cka.csv",
        "feature_target_activation.csv",
        "empty_forest_vegetation_fp.csv",
        "efficiency_and_checkpoints.csv",
    ]
    for name in expected_csvs:
        p = STAGE_DIR / name
        assert p.is_file(), name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {name}"
        assert "/Users/" not in raw.decode("utf-8"), name
        with p.open(encoding="utf-8", newline="") as f:
            assert len(list(csv.DictReader(f))) >= 1, name

    report = ROOT / "docs/publication/stage_11_3_vitl_web_comparison_report.md"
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
