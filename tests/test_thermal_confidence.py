from __future__ import annotations

import numpy as np
import pytest

from forestpersons.thermal_confidence import (
    CalibrationModel,
    apply_calibration,
    apply_monotonic_mapping,
    assert_split_isolation,
    baseline_scores,
    fit_calibrators,
    pairwise_iou_numpy,
    reliability_metrics,
    spearman_correlation,
    split_calibration_images,
)


def test_pairwise_iou_and_candidate_label_geometry() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [10, 10, 20, 20]], dtype=np.float32)
    gt = np.asarray([[0, 0, 10, 10]], dtype=np.float32)
    overlap = pairwise_iou_numpy(boxes, gt)
    assert overlap.shape == (2, 1)
    assert overlap[:, 0].tolist() == pytest.approx([1.0, 0.0])


def test_monotonic_platt_preserves_ranking() -> None:
    cls = np.asarray([0.2, 0.5, 0.8, 0.9], dtype=np.float32)
    center = np.asarray([0.4, 0.5, 0.8, 0.9], dtype=np.float32)
    base = baseline_scores(cls, center)
    model = CalibrationModel("monotonic_platt", {"slope": 1.7, "intercept": -0.3})
    calibrated = apply_calibration("monotonic_platt", cls, center, model)
    assert np.array_equal(np.argsort(base), np.argsort(calibrated))
    assert np.allclose(calibrated, apply_monotonic_mapping(base, model))


def test_calibrator_fits_are_finite_and_deterministic() -> None:
    cls = np.asarray([0.05, 0.1, 0.2, 0.7, 0.8, 0.95] * 3, dtype=np.float64)
    center = np.asarray([0.2, 0.1, 0.3, 0.6, 0.9, 0.8] * 3, dtype=np.float64)
    labels = np.asarray([0, 0, 0, 1, 1, 1] * 3, dtype=np.float64)
    examples = {"class_scores": cls, "centerness_scores": center, "labels": labels}
    first = fit_calibrators(examples)
    second = fit_calibrators(examples)
    assert first == second
    for method, model in first.items():
        scores = apply_calibration(method, cls, center, model)
        assert np.isfinite(scores).all()
        assert ((0.0 <= scores) & (scores <= 1.0)).all()


def test_reliability_metrics_are_exact_for_perfect_binary_scores() -> None:
    metrics = reliability_metrics(np.asarray([0.0, 1.0]), np.asarray([0.0, 1.0]), bins=2)
    assert metrics["brier"] == 0.0
    assert metrics["ece"] == 0.0
    assert metrics["nll"] > 0.0


def test_calibration_partition_and_evaluation_isolation() -> None:
    images = [
        {"id": 3, "file_name": "056/frame-003.jpg"},
        {"id": 1, "file_name": "056/frame-001.jpg"},
        {"id": 4, "file_name": "056/frame-004.jpg"},
        {"id": 2, "file_name": "056/frame-002.jpg"},
    ]
    fit, tune = split_calibration_images(images)
    assert fit == [1, 2]
    assert tune == [3, 4]
    assert_split_isolation(fit, tune, [10, 11])
    with pytest.raises(ValueError, match="overlap"):
        assert_split_isolation(fit, tune, [2, 10])


def test_score_iou_correlation_handles_ties() -> None:
    assert spearman_correlation(np.asarray([1, 2, 3]), np.asarray([1, 2, 3])) == pytest.approx(1.0)
    assert spearman_correlation(np.asarray([1, 1, 1]), np.asarray([1, 2, 3])) == 0.0
