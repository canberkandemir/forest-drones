"""Focused unit tests for MR-21 Synthetic Aperture Anomaly Imaging (SAAI)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationPrediction
from forestpersons.mr21_saai import (
    apply_saai_candidate_rescue,
    apply_saai_confidence_reranking,
    assert_mr21_split_allowed,
    binarize_rx_map,
    compute_rx_map_conditioned,
    compute_saai_methods_multiview,
    evaluate_pixel_anomaly_map,
    extract_saai_proposals,
    robust_normalize_anomaly_map,
    run_synthetic_saai_benchmark_suite,
    select_saai_guided_tiles,
    verify_saai_proposals_with_supervised,
)


def test_split_isolation_guard_blocks_protected_test_splits() -> None:
    for blocked in ("test", "test1376", "test900", "aos_test", "forestbelongings_test", "TEST"):
        with pytest.raises(ValueError):
            assert_mr21_split_allowed(blocked)
    with pytest.raises(ValueError):
        assert_mr21_split_allowed("TRAIN", scene="F0")
    assert_mr21_split_allowed("TRAIN", scene="O1")
    assert_mr21_split_allowed("VALID", scene="O6")
    assert_mr21_split_allowed("pop_dev200")


def test_rx_covariance_conditioning_rgb_singular_and_thermal_1d() -> None:
    rng = np.random.default_rng(7)
    # Construct RGB image with identical channels (rank-1 singular covariance!)
    gray = rng.normal(0.4, 0.05, size=(48, 48)).clip(0.0, 1.0)
    rgb_singular = np.stack([gray, gray, gray], axis=2)
    rgb_singular[20:24, 20:24, :] = [0.95, 0.1, 0.1]

    rx_map, diag = compute_rx_map_conditioned(rgb_singular, mode="rgb_3d", reg_eps=1e-3)
    assert diag["is_genuine_multispectral_rx"] is True
    assert diag["cond_reg"] < 1e4
    assert np.isfinite(rx_map).all()
    assert float(rx_map[22, 22]) > float(np.median(rx_map)) * 5.0

    # 1D thermal hot-target mode must flag non-multispectral and suppress cold outliers
    therm = rng.normal(0.35, 0.03, size=(48, 48)).clip(0.0, 1.0)
    therm[10:14, 10:14] = 0.90  # hot target
    therm[35:39, 35:39] = 0.02  # cold anomaly
    rx_hot, diag_h = compute_rx_map_conditioned(therm, mode="thermal_1d_hot", reg_eps=1e-3)
    rx_abs, _ = compute_rx_map_conditioned(therm, mode="thermal_1d_abs", reg_eps=1e-3)
    assert diag_h["is_genuine_multispectral_rx"] is False
    assert float(rx_hot[12, 12]) > 5.0
    assert float(rx_hot[37, 37]) == 0.0
    assert float(rx_abs[37, 37]) > 2.0


def test_saai_multiview_integration_order_and_synthetic_suite() -> None:
    out = run_synthetic_saai_benchmark_suite(seed=42)
    rows = out["rows"]
    assert len(rows) == 12 * 5  # 12 scenarios x 5 methods A-E
    # On dense shaded RGB, SAAI methods C/D/E must outperform single-view RX (A) on pixel AUROC
    dense_rgb = {r["method"]: r for r in rows if r["scenario"] == "rgb_dense_shaded"}
    assert dense_rgb["C_binary_rx_then_integrate"]["pixel_auroc"] > dense_rgb["A_single_rx"]["pixel_auroc"]
    assert dense_rgb["D_continuous_rx_then_integrate"]["pixel_auroc"] > dense_rgb["A_single_rx"]["pixel_auroc"]
    assert dense_rgb["E_robust_diversity_weighted_saai"]["pixel_auroc"] > dense_rgb["A_single_rx"]["pixel_auroc"]
    # Non-person anomaly alert rate must be tracked separately and finite
    assert math.isfinite(float(dense_rgb["C_binary_rx_then_integrate"]["non_person_alert_rate"]))


def test_supervised_integration_helpers_preserve_low_saai_people() -> None:
    saai = np.zeros((64, 64), dtype=np.float32)
    saai[10:20, 10:20] = 0.9  # strong anomaly at (10..20, 10..20)
    # Base MR-25 has a valid person in a zero-SAAI region (40..50, 40..50)
    base = [EvaluationPrediction("img1", [40.0, 40.0, 50.0, 50.0], 0.92)]
    # Approach 5 (boost_only=True) must never drop or reduce the valid low-SAAI person
    reranked = apply_saai_confidence_reranking(base, saai, alpha=0.20, boost_only=True)
    assert len(reranked) == 1
    assert reranked[0].confidence >= 0.92 - 1e-6

    # Approach 6 rescues sub-threshold candidate in high-SAAI region while preserving base
    pool = [
        EvaluationPrediction("img1", [11.0, 11.0, 19.0, 19.0], 0.65),
        EvaluationPrediction("img1", [25.0, 25.0, 35.0, 35.0], 0.65),  # zero SAAI -> not rescued
    ]
    rescued = apply_saai_candidate_rescue(base, pool, saai, saai_thr=0.5, min_cand_conf=0.5)
    assert len(rescued) == 2

    # Approach 4 proposals + Approach 7 verification
    props = extract_saai_proposals(saai, image_id="img1", prob_thr=0.5, min_area=10)
    assert len(props) == 1
    ver = verify_saai_proposals_with_supervised(props, pool, match_iou=0.2)
    assert len(ver) == 1


def test_selective_sahi_tile_routing_picks_anomaly_active_tiles() -> None:
    anom = np.zeros((100, 100), dtype=np.float32)
    anom[75:85, 75:85] = 0.95  # bottom-right tile
    tiles = [(0, 0, 60, 60), (40, 0, 100, 60), (0, 40, 60, 100), (40, 40, 100, 100)]
    selected, scores = select_saai_guided_tiles(anom, tiles, top_k=1, score_agg="max")
    assert selected == [3]
    assert scores[3] > 0.9
