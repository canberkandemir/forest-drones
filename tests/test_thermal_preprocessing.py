import argparse

import numpy as np
from PIL import Image
import pytest

from forestpersons.thermal_preprocessing import (
    METHODS,
    ThermalPreprocessingConfig,
    add_thermal_preprocessing_arguments,
    config_from_args,
    preprocess_thermal,
)


def image() -> Image.Image:
    values = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64) % 256
    return Image.fromarray(values.astype(np.uint8), mode="L")


@pytest.mark.parametrize("method", METHODS)
def test_preprocessing_is_deterministic_rgb_uint8_and_geometry_preserving(method: str):
    source = image()
    config = ThermalPreprocessingConfig(method=method)
    first = preprocess_thermal(source, config)
    second = preprocess_thermal(source, config)
    assert first.mode == "RGB"
    assert first.size == source.size
    values = np.asarray(first)
    assert values.dtype == np.uint8
    assert values.min() >= 0 and values.max() <= 255
    assert np.array_equal(values, np.asarray(second))
    assert np.array_equal(values[..., 0], values[..., 1])
    assert np.array_equal(values[..., 1], values[..., 2])


@pytest.mark.parametrize("method", METHODS)
def test_constant_intensity_images_remain_finite(method: str):
    source = Image.fromarray(np.full((32, 40), 117, dtype=np.uint8), mode="L")
    result = np.asarray(preprocess_thermal(source, ThermalPreprocessingConfig(method=method)))
    assert np.isfinite(result).all()
    assert result.shape == (32, 40, 3)


def test_percentile_clipping_expands_nonconstant_range():
    values = np.full((20, 20), 100, dtype=np.uint8)
    values[:4] = 80
    values[-4:] = 140
    result = np.asarray(preprocess_thermal(
        Image.fromarray(values, mode="L"),
        ThermalPreprocessingConfig(method="percentile"),
    ))[..., 0]
    assert result.min() == 0
    assert result.max() == 255


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        ThermalPreprocessingConfig(method="gamma", gamma=0)
    with pytest.raises(ValueError):
        ThermalPreprocessingConfig(method="percentile", percentile_low=99, percentile_high=1)


def test_none_preserves_existing_rgb_values():
    values = np.zeros((8, 10, 3), dtype=np.uint8)
    values[..., 0] = 17
    values[..., 1] = 91
    values[..., 2] = 203
    source = Image.fromarray(values, mode="RGB")
    result = np.asarray(
        preprocess_thermal(source, ThermalPreprocessingConfig(method="none"))
    )
    assert np.array_equal(result, values)


def test_shared_trainer_can_select_backward_compatible_none_default():
    parser = argparse.ArgumentParser()
    add_thermal_preprocessing_arguments(parser, default="none")
    assert config_from_args(parser.parse_args([])).method == "none"
