from pathlib import Path

import torch
from PIL import Image

from forestpersons.dinov3_detector import (
    PreprocessInfo,
    cache_path_for_file,
    decode_fcos_predictions,
    resize_to_patch_grid,
)


def test_resolution_resize_keeps_patch_grid_and_independent_scales() -> None:
    image = Image.new("RGB", (100, 50))
    resized, info = resize_to_patch_grid(image, short_side=1008)

    assert resized.size == (2016, 1008)
    assert info.grid_width == 126
    assert info.grid_height == 63
    assert info.scale_x == 2016 / 100
    assert info.scale_y == 1008 / 50


def test_resolution_cache_paths_are_isolated() -> None:
    file_name = "forest/scene_001.jpg"
    cache_672 = cache_path_for_file(Path("features/train_400_short672"), file_name)
    cache_1008 = cache_path_for_file(Path("features/train_400_short1008"), file_name)

    assert cache_672 != cache_1008
    assert cache_672.name == cache_1008.name == "scene_001.npz"


def test_fcos_decode_scales_x_and_y_back_to_original_coordinates() -> None:
    # A 32x32 box centered at (40, 24) in a 160x96 resized image.
    info = PreprocessInfo(
        original_width=100,
        original_height=50,
        resized_width=160,
        resized_height=96,
        scale=1.6,
        grid_width=10,
        grid_height=6,
    )
    class_logits = torch.full((6, 10), -20.0)
    centerness_logits = torch.full((6, 10), 20.0)
    class_logits[1, 2] = 20.0
    distance_raw = torch.full((6, 10, 4), torch.log(torch.expm1(torch.tensor(1.0))))

    predictions = decode_fcos_predictions(
        class_logits,
        distance_raw,
        centerness_logits,
        info,
        conf_threshold=0.5,
        nms_threshold=0.5,
        topk=300,
        stride=16,
    )

    assert len(predictions) == 1
    box = predictions[0]["box"]
    expected = [15.0, 8.0 * (50 / 96), 35.0, 40.0 * (50 / 96)]
    assert torch.allclose(torch.tensor(box), torch.tensor(expected), atol=1e-5)
