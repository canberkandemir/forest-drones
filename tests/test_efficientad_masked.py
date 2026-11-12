import random

import numpy as np

from forestpersons.efficientad_masked import (
    CropBox,
    crop_intersects_boxes,
    dilate_boxes,
    patch_mean_scores,
    sample_background_crop,
    split_selected_records,
)


def test_dilate_boxes_scales_clips_and_margins() -> None:
    boxes = dilate_boxes([[10, 20, 30, 50]], 2.0, 1.5, 100, 100, 32)
    assert boxes == [[0.0, 0.0, 92.0, 100.0]]


def test_background_crop_is_deterministic_and_excluded() -> None:
    excluded = [[0, 0, 180, 180]]
    first = sample_background_crop(512, 512, excluded, random.Random(7))
    second = sample_background_crop(512, 512, excluded, random.Random(7))
    assert first == second
    assert first is not None
    assert first.width >= 128 and first.height >= 128
    assert not crop_intersects_boxes(first, excluded)


def test_background_crop_returns_none_without_valid_area() -> None:
    crop = sample_background_crop(128, 128, [[0, 0, 128, 128]], random.Random(1))
    assert crop is None


def test_patch_mean_scores_exact_geometry() -> None:
    anomaly = np.arange(32 * 48, dtype=np.float32).reshape(32, 48)
    scores = patch_mean_scores(anomaly, patch_size=16)
    assert scores.shape == (2, 3)
    assert scores[0, 0] == np.mean(anomaly[:16, :16])
    assert scores[1, 2] == np.mean(anomaly[16:, 32:])


def test_split_is_reproducible_and_disjoint() -> None:
    records = [
        {"file_name": f"a/{index}.jpg", "folder": "a"} for index in range(10)
    ] + [{"file_name": f"b/{index}.jpg", "folder": "b"} for index in range(5)]
    train_a, calibration_a = split_selected_records(records, 0.2, 11)
    train_b, calibration_b = split_selected_records(records, 0.2, 11)
    assert train_a == train_b and calibration_a == calibration_b
    assert len(train_a) == 12 and len(calibration_a) == 3
    assert {item["file_name"] for item in train_a}.isdisjoint(
        item["file_name"] for item in calibration_a
    )
