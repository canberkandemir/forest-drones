from __future__ import annotations

from PIL import Image

from forestpersons.scale_aware import (
    CropConfig,
    deterministic_scale_factor,
    object_centric_crop,
    patch_compatible_short_side,
    size_group,
)


def gt(box):
    return {"box": box, "visibility_level": None, "pose": "unknown"}


def test_historical_size_groups_and_patch_compatible_scales() -> None:
    assert size_group([0, 0, 10, 31]) == "tiny_lt32px"
    assert size_group([0, 0, 32, 40]) == "small_32_64px"
    assert size_group([0, 0, 64, 20]) == "large_ge64px"
    assert [patch_compatible_short_side(672, factor) for factor in (0.75, 1.0, 1.25)] == [512, 672, 832]


def test_scale_schedule_is_reproducible() -> None:
    values = (0.75, 1.0, 1.25)
    assert deterministic_scale_factor(values, seed=7, epoch=2, sample_key="x") == deterministic_scale_factor(values, seed=7, epoch=2, sample_key="x")


def test_object_crop_transforms_and_clips_all_intersecting_boxes() -> None:
    image = Image.new("RGB", (640, 480))
    rows = [gt([300, 220, 310, 240]), gt([320, 230, 360, 280])]
    cropped, transformed, stats = object_centric_crop(
        image, rows, config=CropConfig(), seed=3, epoch=1, sample_key="sample"
    )
    assert stats["applied"] and cropped.size == (256, 256)
    assert len(transformed) == 2
    assert all(0 <= value <= 256 for row in transformed for value in row["box"])
    assert all(row["box"][2] > row["box"][0] and row["box"][3] > row["box"][1] for row in transformed)


def test_crop_rejects_unsafe_partial_person() -> None:
    image = Image.new("RGB", (640, 480))
    rows = [gt([300, 220, 310, 240]), gt([425, 200, 600, 400])]
    original, unchanged, stats = object_centric_crop(
        image, rows, config=CropConfig(), seed=3, epoch=1, sample_key="sample"
    )
    assert not stats["applied"] and stats["reason"] == "unsafe_truncation"
    assert original is image and unchanged == rows


def test_crop_without_tiny_person_is_identity() -> None:
    image = Image.new("RGB", (320, 240))
    rows = [gt([20, 20, 100, 120])]
    original, unchanged, stats = object_centric_crop(
        image, rows, config=CropConfig(), seed=1, epoch=1, sample_key="sample"
    )
    assert original is image and unchanged == rows and not stats["applied"]
