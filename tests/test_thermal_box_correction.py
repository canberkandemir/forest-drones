import numpy as np
import pytest

from forestpersons.thermal_box_correction import (
    bootstrap_scale_intervals,
    correct_boxes_centered,
    fit_robust_scale_factors,
)


def test_correction_preserves_unclipped_center_and_dimensions() -> None:
    boxes = np.array([[10, 20, 30, 40]], dtype=np.float32)
    corrected = correct_boxes_centered(boxes, 0.5, 1.5, 100, 100)
    assert np.allclose(corrected, [[15, 15, 25, 45]])
    assert np.allclose((corrected[:, :2] + corrected[:, 2:]) / 2, [[20, 30]])


def test_correction_clips_by_shifting_box_inside_canvas() -> None:
    corrected = correct_boxes_centered(
        np.array([[0, 0, 10, 10]], dtype=np.float32), 2.0, 2.0, 30, 30,
    )
    assert np.allclose(corrected, [[0, 0, 20, 20]])


def test_tiny_and_empty_boxes_are_supported_but_degenerate_is_rejected() -> None:
    tiny = correct_boxes_centered(np.array([[1, 1, 2, 2]], np.float32), 0.8, 0.9, 3, 3)
    assert np.all((tiny[:, 2:] - tiny[:, :2]) > 0)
    assert correct_boxes_centered(np.empty((0, 4), np.float32), 1, 1, 10, 10).shape == (0, 4)
    with pytest.raises(ValueError, match="degenerate"):
        correct_boxes_centered(np.array([[1, 1, 1, 2]], np.float32), 1, 1, 10, 10)


def test_robust_fit_and_bootstrap_are_reproducible() -> None:
    predicted = np.array([[0, 0, 10, 10], [0, 0, 20, 20], [0, 0, 30, 30]], np.float32)
    target = np.array([[0, 0, 9, 11], [0, 0, 18, 22], [0, 0, 27, 33]], np.float32)
    fitted = fit_robust_scale_factors(predicted, target)
    assert fitted["width_scale"] == pytest.approx(0.9)
    assert fitted["height_scale"] == pytest.approx(1.1)
    first = bootstrap_scale_intervals(predicted, target, seed=7, repetitions=20)
    second = bootstrap_scale_intervals(predicted, target, seed=7, repetitions=20)
    assert first == second


def test_fit_does_not_silently_clip_unsupported_factor() -> None:
    with pytest.raises(ValueError, match="outside"):
        fit_robust_scale_factors(
            np.array([[0, 0, 10, 10]], np.float32),
            np.array([[0, 0, 20, 10]], np.float32),
        )
