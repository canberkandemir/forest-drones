"""Offline CPU-safe regression tests for Stage 11.9 (Validation & Statistical Ablation)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from forestpersons.segmentation.statistical_ablation import (
    apply_family_holm_correction,
    compute_calibration_bootstrap_stability,
    exact_signflip_pvalue,
    holm_bonferroni_adjust,
    paired_bootstrap_with_effect_size,
    summarize_multiseed_runs,
    t_critical_975,
)

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_9"
CONFIG_PATH = ROOT / "configs/publication/stage_11_9_validation_ablation.json"
CUDA_TEMPLATE = ROOT / "configs/publication/stage_11_9_cuda_multiseed_template.sh"
SPEC_FREEZE = ROOT / "docs/publication/stage_11_9_spec_freeze.md"


def test_holm_bonferroni_exact_step_down() -> None:
    # Classic Holm example: sorted [0.01, 0.04, 0.03, 0.005] -> m=4
    # Sorted order: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone max: [0.02, 0.03, 0.06, 0.06]
    raw = [0.01, 0.04, 0.03, 0.005]
    adj = holm_bonferroni_adjust(raw)
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-9)

    assert holm_bonferroni_adjust([]) == []
    assert holm_bonferroni_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError):
        holm_bonferroni_adjust([0.01, math.nan])


def test_paired_bootstrap_effect_size_and_exact_signflip() -> None:
    # Zero difference identity
    z = np.array([0.5, 0.7, 0.9, 0.4, 0.6, 0.8])
    r0 = paired_bootstrap_with_effect_size(z, z, n_resamples=500, seed=42, unit_label="scene")
    assert r0["diff"] == pytest.approx(0.0)
    assert r0["cohens_dz"] == pytest.approx(0.0)
    assert r0["ties"] == 6 and r0["wins_a"] == 0 and r0["wins_b"] == 0
    assert r0["p_raw"] == pytest.approx(1.0)
    assert r0["p_exact_signflip"] == pytest.approx(1.0)

    # All-positive n=6 vector: theoretical minimum exact 2-sided sign-flip p = 2 / 2^6 = 0.03125
    a = np.array([0.9, 0.8, 0.95, 0.85, 0.92, 0.88])
    b = np.array([0.7, 0.6, 0.75, 0.65, 0.70, 0.68])
    r1 = paired_bootstrap_with_effect_size(a, b, n_resamples=1000, seed=7, unit_label="scene")
    assert r1["diff"] > 0.19
    assert r1["ci_low"] > 0.18
    assert r1["wins_a"] == 6 and r1["wins_b"] == 0
    assert r1["cohens_dz"] > 5.0
    assert r1["p_exact_signflip"] == pytest.approx(2.0 / 64.0, abs=1e-9)
    assert "0.03125" in r1["small_sample_note"]

    # Large n (>12) skips exact enumeration
    assert exact_signflip_pvalue(np.ones(13)) is None


def test_family_holm_correction_isolates_families() -> None:
    rows = [
        {"family": "A", "p_raw": 0.02},
        {"family": "A", "p_raw": 0.04},
        {"family": "B", "p_raw": 0.02},
    ]
    out = apply_family_holm_correction(rows, family_key="family", p_key="p_raw", alpha=0.05)
    assert out[0]["p_holm"] == pytest.approx(0.04) and out[0]["sig_holm_05"] is True
    assert out[1]["p_holm"] == pytest.approx(0.04) and out[1]["sig_holm_05"] is True
    assert out[2]["p_holm"] == pytest.approx(0.02) and out[2]["family_size"] == 1


def test_multiseed_summary_exact_student_t_ci() -> None:
    vals = [0.80, 0.85, 0.90]
    sm = summarize_multiseed_runs(vals)
    expected_sd = float(np.std(vals, ddof=1))
    expected_half = t_critical_975(2) * expected_sd / math.sqrt(3)
    assert sm["n"] == 3.0
    assert sm["mean"] == pytest.approx(0.85)
    assert sm["sd"] == pytest.approx(expected_sd)
    assert sm["t95_half_width"] == pytest.approx(expected_half, abs=1e-6)
    assert sm["range"] == pytest.approx(0.10)


def test_calibration_bootstrap_stability_synthetic() -> None:
    rng = np.random.default_rng(123)
    n_img = 40
    gt_c = np.ones(n_img, dtype=np.int32)
    # Config 0: min_area=24, high recall, right at FP budget edge (some draws exceed 0.425)
    # Config 1: min_area=64, slightly lower recall, cleanly feasible FP=0.20
    tp_m = np.vstack([
        (rng.random(n_img) < 0.92).astype(np.int32),
        (rng.random(n_img) < 0.85).astype(np.int32),
    ])
    fp_m = np.vstack([
        (rng.random(n_img) < 0.45).astype(np.int32),
        (rng.random(n_img) < 0.15).astype(np.int32),
    ])
    grid = [
        {"mask_threshold": 0.3, "min_area": 24, "score_aggregation": "mean", "score_threshold": 0.7},
        {"mask_threshold": 0.3, "min_area": 64, "score_aggregation": "p90", "score_threshold": 0.99},
    ]
    res = compute_calibration_bootstrap_stability(
        tp_m, fp_m, gt_c, grid, fp_budget=0.425, n_resamples=100, seed=99
    )
    assert res["n_configs"] == 2
    assert res["p_area_lt_64"] + res["p_area_eq_64"] + res["p_area_gt_64"] == pytest.approx(1.0)
    assert 0.0 <= res["cfg_entropy_bits"] <= 1.0001
    assert res["feasible_frac"] > 0.9


def test_stage_11_9_config_template_and_spec_hygiene() -> None:
    for p in (CONFIG_PATH, CUDA_TEMPLATE, SPEC_FREEZE):
        assert p.is_file(), p.name
        txt = p.read_text(encoding="utf-8")
        assert "/Users/" not in txt, p.name
        assert "\r\n" not in txt, p.name
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["stage"] == "11.9"
    assert len(cfg["preserved_workbooks"]) == 8
    assert cfg["bootstrap_resamples"] == 5000
    assert cfg["multiseed"]["seeds"] == [20261210, 20261211, 20261212]
    assert "test1376" in cfg["forbidden_splits"]
    assert "protected_test900" in cfg["forbidden_splits"]


def test_stage_11_9_exported_artifacts_when_present() -> None:
    summary_p = STAGE_DIR / "stage_11_9_summary.json"
    if not summary_p.is_file():
        pytest.skip("Stage 11.9 outputs not exported yet")
    s = json.loads(summary_p.read_text(encoding="utf-8"))
    assert s["stage"] == "11.9"
    assert s["protected_test_accessed"] is False
    assert s["airesq_zip_reopened"] is False
    assert s["stage_11_10_started"] is False
    assert s["manuscript_writing_started"] is False
    assert s["workbook_sheets"] == 81
    assert len(s["preserved_workbooks_sha256"]) == 8
    assert len(s["figures"]) == 7

    for csv_p in sorted(STAGE_DIR.glob("*.csv")):
        raw = csv_p.read_bytes()
        assert b"\r\n" not in raw, csv_p.name
        text = raw.decode("utf-8")
        assert "/Users/" not in text, csv_p.name

    # Verify Holm-Bonferroni monotonicity inside paired_bootstrap_holm_ci.csv
    with (STAGE_DIR / "paired_bootstrap_holm_ci.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 50
    for r in rows:
        p_raw = float(r["p_raw"])
        p_holm = float(r["p_holm"])
        # p_raw was serialized to 5 decimals and p_holm to 6 decimals (max rounding diff = 5e-6)
        assert p_holm >= p_raw - 1e-5
        assert 0.0 <= p_holm <= 1.0
