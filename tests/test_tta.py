import numpy as np
import pytest

from forestpersons.tta import (
    TTAPrediction,
    clip_box,
    fuse_predictions,
    invert_horizontal_box,
    invert_scale_box,
    patch_grid_short_side,
    validate_split_isolation,
    weighted_box_fusion,
)
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_custom_metrics,
)


def _row(box, score=0.8):
    return TTAPrediction(tuple(box), score)


def test_patch_grid_short_side_is_deterministic_and_compatible() -> None:
    assert [patch_grid_short_side(672, scale) for scale in (0.75, 1.0, 1.25)] == [512, 672, 832]
    assert patch_grid_short_side(672, 1.25) % 16 == 0
    with pytest.raises(ValueError):
        patch_grid_short_side(672, 0)


def test_horizontal_inversion_is_an_involution() -> None:
    box = (3.0, 4.0, 20.0, 18.0)
    flipped = invert_horizontal_box(box, 64)
    assert invert_horizontal_box(flipped, 64) == pytest.approx(box)


def test_scale_coordinate_inversion_handles_anisotropic_rounding() -> None:
    original = (3.0, 4.0, 20.0, 18.0)
    resized = (original[0] * 1.5, original[1] * 1.25, original[2] * 1.5, original[3] * 1.25)
    assert invert_scale_box(resized, 1.5, 1.25) == pytest.approx(original)


def test_clip_box_rejects_degenerate_and_clips_boundaries() -> None:
    assert clip_box((-2, -3, 70, 40), 64, 32) == (0.0, 0.0, 63.0, 31.0)
    assert clip_box((4, 4, 4, 8), 64, 32) is None


def test_hard_and_soft_nms_suppress_or_decay_duplicates() -> None:
    sources = [[_row((0, 0, 10, 10), 0.9)], [_row((1, 1, 11, 11), 0.8)]]
    hard = fuse_predictions(sources, "hard_nms", 0.5)
    soft = fuse_predictions(sources, "soft_nms", 0.5)
    assert len(hard) == 1
    assert len(soft) == 2
    assert soft[1].score < 0.8


def test_wbf_averages_coordinates_and_does_not_sum_confidence() -> None:
    fused = weighted_box_fusion(
        [TTAPrediction((0, 0, 10, 10), 0.8, 0), TTAPrediction((2, 0, 12, 10), 0.4, 1)],
        iou_threshold=0.5,
    )
    assert len(fused) == 1
    assert fused[0].score == pytest.approx(0.6)
    assert np.asarray(fused[0].box) == pytest.approx([2 / 3, 0, 10 + 2 / 3, 10])


def test_wbf_does_not_merge_unrelated_or_same_source_duplicates() -> None:
    rows = [
        TTAPrediction((0, 0, 10, 10), 0.9, 0),
        TTAPrediction((1, 1, 11, 11), 0.8, 0),
        TTAPrediction((30, 30, 40, 40), 0.7, 1),
    ]
    assert len(weighted_box_fusion(rows, iou_threshold=0.5)) == 3


def test_empty_sources_and_unknown_method_are_handled() -> None:
    assert fuse_predictions([[], []], "hard_nms", 0.5) == []
    with pytest.raises(ValueError, match="Unsupported"):
        fuse_predictions([[]], "unknown", 0.5)


def test_split_isolation_rejects_duplicates_and_cross_split_overlap() -> None:
    validate_split_isolation(["a", "b"], ["c", "d"])
    with pytest.raises(ValueError, match="Calibration split contains duplicates"):
        validate_split_isolation(["a", "a"], ["c"])
    with pytest.raises(ValueError, match="overlap"):
        validate_split_isolation(["a"], ["a"])


def test_fused_predictions_are_compatible_with_canonical_metrics() -> None:
    fused = fuse_predictions(
        [[_row((0, 0, 10, 10), 0.9)], [_row((1, 1, 11, 11), 0.8)]],
        "wbf", 0.5,
    )
    result = evaluate_custom_metrics(
        {1: [EvaluationGroundTruth(1, 1, [0, 0, 10, 10], 20)]},
        {1: [EvaluationPrediction(1, list(fused[0].box), fused[0].score)]},
        [1], 0.1,
    )
    assert result["overall"]["true_positives"] == 1
