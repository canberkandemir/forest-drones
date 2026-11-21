import json

import pytest

from forestpersons.evaluation import EvaluationPrediction
from forestpersons.temporal import (
    OrderedFrame,
    TemporalScoreConfig,
    assign_segments,
    supported_detection_fraction,
    temporal_rescore,
    validate_ordered_frames,
)
from scripts.evaluate_phase16a_pop_temporal import _load_split


def _prediction(image_id: int, score: float, box=None) -> EvaluationPrediction:
    return EvaluationPrediction(
        image_id=image_id,
        box=list(box or [0.0, 0.0, 10.0, 10.0]),
        confidence=score,
    )


def test_assign_segments_uses_predeclared_boundaries():
    assert assign_segments([1, 2, 3, 4, 5], [1, 3, 5]) == [1, 1, 2, 2, 3]
    with pytest.raises(ValueError, match="strictly increasing"):
        assign_segments([1, 3, 2], [1])
    with pytest.raises(ValueError, match="available frame"):
        assign_segments([1, 2, 3], [1, 4])


def test_validate_ordered_frames_rejects_duplicate_images_and_bad_order():
    with pytest.raises(ValueError, match="Image IDs"):
        validate_ordered_frames([OrderedFrame(1, 1, 1), OrderedFrame(1, 2, 1)])
    with pytest.raises(ValueError, match="not strictly ordered"):
        validate_ordered_frames([OrderedFrame(1, 2, 1), OrderedFrame(2, 1, 1)])


def test_temporal_rescore_three_frame_window_preserves_boxes():
    frames = [OrderedFrame(1, 1, 1), OrderedFrame(2, 2, 1), OrderedFrame(3, 3, 1)]
    predictions = {1: [_prediction(1, 0.9)], 2: [_prediction(2, 0.3)], 3: [_prediction(3, 0.6)]}
    result = temporal_rescore(
        predictions,
        frames,
        TemporalScoreConfig(window_size=3, association_iou=0.5, alpha=0.5),
    )
    assert result[1][0].confidence == pytest.approx(0.6)
    assert result[2][0].confidence == pytest.approx(0.525)
    assert result[3][0].confidence == pytest.approx(0.45)
    assert result[2][0].box == predictions[2][0].box
    assert result[2][0].image_id == 2


def test_temporal_rescore_never_crosses_segment_boundaries():
    frames = [OrderedFrame(1, 1, 1), OrderedFrame(2, 2, 2)]
    predictions = {1: [_prediction(1, 0.9)], 2: [_prediction(2, 0.1)]}
    result = temporal_rescore(
        predictions,
        frames,
        TemporalScoreConfig(window_size=3, association_iou=0.1, alpha=0.75),
    )
    assert result[1][0].confidence == pytest.approx(0.9)
    assert result[2][0].confidence == pytest.approx(0.1)


def test_two_frame_mode_is_causal_and_unmatched_support_is_zero():
    frames = [OrderedFrame(1, 1, 1), OrderedFrame(2, 2, 1)]
    predictions = {
        1: [_prediction(1, 0.8, [0, 0, 10, 10])],
        2: [_prediction(2, 0.6, [20, 20, 30, 30])],
    }
    result = temporal_rescore(
        predictions,
        frames,
        TemporalScoreConfig(window_size=2, association_iou=0.1, alpha=0.5),
    )
    assert result[1][0].confidence == pytest.approx(0.8)
    assert result[2][0].confidence == pytest.approx(0.3)


def test_supported_fraction_uses_thresholded_neighbor_matches():
    frames = [OrderedFrame(1, 1, 1), OrderedFrame(2, 2, 1)]
    predictions = {1: [_prediction(1, 0.8)], 2: [_prediction(2, 0.7)]}
    assert supported_detection_fraction(
        predictions,
        frames,
        threshold=0.5,
        window_size=3,
        association_iou=0.5,
    ) == 1.0


def test_temporal_configuration_validation():
    with pytest.raises(ValueError, match="window_size"):
        TemporalScoreConfig(window_size=4, association_iou=0.5, alpha=0.5)
    with pytest.raises(ValueError, match="association_iou"):
        TemporalScoreConfig(window_size=3, association_iou=1.1, alpha=0.5)
    with pytest.raises(ValueError, match="alpha"):
        TemporalScoreConfig(window_size=3, association_iou=0.5, alpha=-0.1)


def test_pop_frame_order_breaks_temporal_segment_at_missing_frame(tmp_path):
    split_root = tmp_path / "val" / "Annotations"
    split_root.mkdir(parents=True)
    payload = {
        "images": [
            {"id": 3, "file_name": "F13_0002_50.JPG"},
            {"id": 1, "file_name": "F13_0000_50.JPG"},
            {"id": 4, "file_name": "F13_0004_50.JPG"},
            {"id": 2, "file_name": "F13_0001_50.JPG"},
        ],
        "annotations": [],
    }
    (split_root / "val.json").write_text(json.dumps(payload), encoding="utf-8")
    frames, _, _, _ = _load_split(tmp_path, "val")
    assert [(row.frame_index, row.segment_id) for row in frames] == [
        (0, 1),
        (1, 1),
        (2, 1),
        (4, 2),
    ]
