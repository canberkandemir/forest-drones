from __future__ import annotations

from scripts.audit_mvr_fcos_regression_loss import (
    iou_bin,
    localization_error_type,
    smooth_l1_log_distance_gradient,
)


def row(iou: float, center: float, width: float, height: float) -> dict[str, str]:
    return {
        "frozen_mvr_best_iou": str(iou),
        "frozen_mvr_center_error_gt_diagonal": str(center),
        "frozen_mvr_width_ratio": str(width),
        "frozen_mvr_height_ratio": str(height),
    }


def test_iou_bins_have_fixed_boundaries() -> None:
    assert [iou_bin(value) for value in (0.0, 0.10, 0.25, 0.50, 0.75)] == [
        "lt_010", "010_025", "025_050", "050_075", "ge_075"
    ]


def test_error_type_rules_distinguish_center_scale_and_mixed() -> None:
    assert localization_error_type(row(0.4, 0.20, 1.0, 1.0)) == "center_dominant"
    assert localization_error_type(row(0.4, 0.10, 0.70, 1.0)) == "scale_dominant"
    assert localization_error_type(row(0.4, 0.20, 1.0, 1.40)) == "mixed_center_and_scale"
    assert localization_error_type(row(0.4, 0.10, 1.0, 1.0)) == "uncertain_geometry"


def test_active_loss_gradient_is_finite_and_weakens_for_large_distances() -> None:
    small = smooth_l1_log_distance_gradient(1.0, 0.75)
    large = smooth_l1_log_distance_gradient(16.0, 0.75)
    assert small["absolute_gradient_wrt_raw"] > 0
    assert large["absolute_gradient_wrt_raw"] > 0
    assert large["absolute_gradient_wrt_raw"] < small["absolute_gradient_wrt_raw"]
