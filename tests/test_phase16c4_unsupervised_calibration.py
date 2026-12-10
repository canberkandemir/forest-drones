"""Unit tests for Phase 16C.4 label-free unsupervised threshold adaptation."""

from __future__ import annotations

import pytest

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.unsupervised_calibration import (
    METHODS,
    evaluate_grouped_unsupervised_calibration,
    fit_source_calibration_stats,
    select_unsupervised_threshold,
)


def _synthetic_predictions(image_ids: list[int], fg_score: float, bg_scores: list[float]) -> dict[int, list[EvaluationPrediction]]:
    out = {}
    for iid in image_ids:
        preds = [EvaluationPrediction(iid, [10.0, 10.0, 50.0, 50.0], fg_score)]
        for idx, s in enumerate(bg_scores):
            preds.append(
                EvaluationPrediction(iid, [100.0 + idx * 10, 100.0, 120.0 + idx * 10, 120.0], s)
            )
        out[iid] = preds
    return out


def test_background_shift_raises_threshold_under_positive_clutter_drift() -> None:
    cal_ids = [1, 2, 3, 4]
    cal_preds = _synthetic_predictions(cal_ids, fg_score=0.80, bg_scores=[0.30, 0.25, 0.20, 0.15])
    stats = fit_source_calibration_stats(cal_preds, cal_ids, source_threshold=0.60)
    assert stats.source_alert_rate == pytest.approx(1.0)
    assert stats.bg_q90 == pytest.approx(0.30, abs=0.02)

    # Target sequence has +0.25 upward drift on background scores
    tgt_ids = [10, 11, 12, 13]
    tgt_preds = _synthetic_predictions(tgt_ids, fg_score=0.92, bg_scores=[0.62, 0.55, 0.50, 0.45])
    thr_q = select_unsupervised_threshold(tgt_preds, tgt_ids, stats, "bg_quantile_shift")
    thr_l = select_unsupervised_threshold(tgt_preds, tgt_ids, stats, "bg_logit_shift")
    thr_r = select_unsupervised_threshold(tgt_preds, tgt_ids, stats, "rate_match")
    thr_c = select_unsupervised_threshold(tgt_preds, tgt_ids, stats, "bg_quantile_plus_rate_cap")

    assert thr_q > 0.60
    assert thr_l > 0.60
    assert thr_c >= max(thr_q, thr_r) - 1e-12


def test_grouped_evaluation_recovers_fp_control_on_drifted_sequence() -> None:
    cal_ids = [1, 2, 3, 4]
    cal_preds = _synthetic_predictions(cal_ids, fg_score=0.80, bg_scores=[0.30, 0.25, 0.20, 0.15])
    stats = fit_source_calibration_stats(cal_preds, cal_ids, source_threshold=0.60)

    gt = {
        iid: [EvaluationGroundTruth(iid, iid * 10, [10.0, 10.0, 50.0, 50.0], 40)]
        for iid in (10, 11, 12, 13)
    }
    # Fixed threshold 0.60 accepts 2 false positives per image (0.65 and 0.62)
    tgt_preds = _synthetic_predictions([10, 11, 12, 13], fg_score=0.95, bg_scores=[0.65, 0.62, 0.50, 0.40])
    groups = {"seq_drifted": [10, 11, 12, 13]}

    fixed = evaluate_grouped_unsupervised_calibration(gt, tgt_preds, groups, stats, "fixed_source")
    capped = evaluate_grouped_unsupervised_calibration(
        gt, tgt_preds, groups, stats, "bg_quantile_plus_rate_cap"
    )
    assert fixed["fp_per_image"] == pytest.approx(2.0)
    assert fixed["within_budget"] is False
    assert capped["fp_per_image"] == pytest.approx(0.0)
    assert capped["recall"] == pytest.approx(1.0)
    assert capped["within_budget"] is True
    assert set(METHODS) == {
        "fixed_source",
        "rate_match",
        "bg_quantile_shift",
        "bg_logit_shift",
        "bg_quantile_plus_rate_cap",
    }
