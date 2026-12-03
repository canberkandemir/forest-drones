from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from forestpersons.environmental_corruptions import (
    CorruptionConfig,
    PRIMARY_RGB_CONFIGS,
    PRIMARY_THERMAL_CONFIGS,
    apply_corruption,
    performance_retention,
)
from forestpersons.evaluation import EvaluationGroundTruth
from scripts.run_phase16a12_environmental_robustness import best_iou_per_ground_truth


def rgb_image() -> Image.Image:
    values = np.zeros((32, 48, 3), dtype=np.uint8)
    values[..., 0] = np.arange(48, dtype=np.uint8)
    values[..., 1] = 90
    values[8:24, 16:32, 2] = 240
    return Image.fromarray(values, mode="RGB")


@pytest.mark.parametrize("config", PRIMARY_RGB_CONFIGS)
def test_rgb_corruptions_are_deterministic_and_geometry_preserving(config: CorruptionConfig) -> None:
    source = rgb_image()
    before = np.asarray(source).copy()
    first = apply_corruption(source, config, sample_key="sample", modality="rgb")
    second = apply_corruption(source, config, sample_key="sample", modality="rgb")
    assert first.mode == "RGB"
    assert first.size == source.size
    assert np.asarray(first).dtype == np.uint8
    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert np.array_equal(np.asarray(source), before)


@pytest.mark.parametrize("config", PRIMARY_THERMAL_CONFIGS)
def test_thermal_corruptions_preserve_single_channel_modality(config: CorruptionConfig) -> None:
    source = rgb_image().convert("L")
    result = apply_corruption(source, config, sample_key=17, modality="thermal")
    assert result.mode == "L"
    assert result.size == source.size
    assert np.asarray(result).dtype == np.uint8


def test_noise_changes_with_sample_key_but_is_reproducible() -> None:
    config = CorruptionConfig("sensor_noise", "test", noise_sigma=0.03)
    source = rgb_image()
    first = np.asarray(apply_corruption(source, config, sample_key=1, modality="rgb"))
    repeat = np.asarray(apply_corruption(source, config, sample_key=1, modality="rgb"))
    other = np.asarray(apply_corruption(source, config, sample_key=2, modality="rgb"))
    assert np.array_equal(first, repeat)
    assert not np.array_equal(first, other)


def test_haze_is_rejected_for_thermal() -> None:
    config = CorruptionConfig("rgb_haze", "test", haze_strength=0.3)
    with pytest.raises(ValueError):
        apply_corruption(rgb_image().convert("L"), config, sample_key=1, modality="thermal")


def test_invalid_configurations_and_retention() -> None:
    with pytest.raises(ValueError):
        CorruptionConfig("motion_blur", "bad", motion_length=4)
    with pytest.raises(ValueError):
        CorruptionConfig("motion_blur", "bad-angle", motion_length=7, motion_angle_degrees=45)
    with pytest.raises(ValueError):
        CorruptionConfig("jpeg", "bad", jpeg_quality=0)
    assert performance_retention(0.5, 0.4) == {
        "absolute_change": pytest.approx(-0.1), "retention": pytest.approx(0.8)
    }
    assert performance_retention(0.0, 0.1)["retention"] is None


def test_vectorized_best_iou_matches_expected_geometry() -> None:
    ground_truth = (
        EvaluationGroundTruth(1, 10, [0.0, 0.0, 10.0, 10.0], 20),
        EvaluationGroundTruth(1, 11, [20.0, 20.0, 30.0, 30.0], 40),
    )
    boxes = np.asarray([[0, 0, 10, 10], [20, 20, 25, 30]], dtype=np.float32)
    values = best_iou_per_ground_truth(ground_truth, boxes)
    assert values == pytest.approx([1.0, 0.5])
    assert best_iou_per_ground_truth(ground_truth, np.empty((0, 4))) == [0.0, 0.0]
