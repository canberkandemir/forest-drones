from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from types import SimpleNamespace

from forestpersons.dinov3_detector import extract_mvr_and_final_patch_features
from forestpersons.occlusion_augmentation import (
    DonorRegion,
    OcclusionConfig,
    apply_occlusion,
    build_train_background_donors,
    filter_vegetation_donors,
)


def annotation(annotation_id=1, bbox=(20, 20, 40, 40), visibility=100):
    return {"id": annotation_id, "bbox": list(bbox), "metadata": {"visibility_level": visibility}}


def test_controlled_occlusion_is_deterministic_and_preserves_input_and_bbox():
    image = Image.new("RGB", (100, 100), (30, 80, 40))
    annotations = [annotation()]
    config = OcclusionConfig("controlled", probability=1.0, seed=7)
    first, first_record = apply_occlusion(image, annotations, 3, "scene/a.jpg", config)
    second, second_record = apply_occlusion(image, annotations, 3, "scene/a.jpg", config)
    assert np.array_equal(first, second)
    assert first_record == second_record
    assert image.getpixel((50, 50)) == (30, 80, 40)
    assert annotations[0]["bbox"] == [20, 20, 40, 40]
    assert first_record["occlusions"][0]["occluded_fraction"] <= 0.45


def test_vegetation_uses_supplied_train_donor_and_is_deterministic():
    image = Image.new("RGB", (100, 100), "white")
    donor = DonorRegion("train/forest.jpg", (0, 0, 20, 20))
    calls = []

    def loader(region, size):
        calls.append((region, size))
        return Image.new("RGB", size, (0, 90, 0))

    config = OcclusionConfig("vegetation", probability=1.0, donor_alpha=1.0, seed=11)
    output, record = apply_occlusion(
        image, [annotation()], 8, "train/target.jpg", config, [donor], loader
    )
    assert calls and record["occlusions"][0]["donor_file_name"] == donor.file_name
    assert np.any(np.asarray(output)[:, :, 1] < 255)


def test_strategies_share_target_selection_and_geometry():
    image = Image.new("RGB", (100, 100), "white")
    annotations = [annotation(1), annotation(2, bbox=(10, 10, 20, 20))]
    common = dict(probability=0.65, seed=19)
    _, controlled = apply_occlusion(
        image, annotations, 5, "train/x.jpg", OcclusionConfig("controlled", **common)
    )
    _, vegetation = apply_occlusion(
        image, annotations, 5, "train/x.jpg", OcclusionConfig("vegetation", **common),
        [DonorRegion("train/donor.jpg", (0, 0, 32, 32))],
        lambda _region, size: Image.new("RGB", size, "green"),
    )
    controlled_geometry = [
        (item["annotation_id"], item["occluder_xyxy"]) for item in controlled["occlusions"]
    ]
    vegetation_geometry = [
        (item["annotation_id"], item["occluder_xyxy"]) for item in vegetation["occlusions"]
    ]
    assert controlled_geometry == vegetation_geometry


def test_probability_zero_is_identity():
    image = Image.new("RGB", (64, 64), (1, 2, 3))
    output, record = apply_occlusion(
        image, [annotation(bbox=(10, 10, 20, 20))], 1, "x.jpg",
        OcclusionConfig("controlled", probability=0.0),
    )
    assert np.array_equal(image, output)
    assert record["augmented_annotation_count"] == 0


def test_heavily_occluded_people_are_not_further_erased():
    image = Image.new("RGB", (64, 64), (1, 2, 3))
    output, record = apply_occlusion(
        image, [annotation(visibility=20)], 1, "x.jpg",
        OcclusionConfig("controlled", probability=1.0),
    )
    assert np.array_equal(image, output)
    assert record["augmented_annotation_count"] == 0


def test_invalid_visibility_bound_rejected():
    config = OcclusionConfig("controlled", max_fraction=0.6, minimum_visible_fraction=0.5)
    try:
        config.validate()
    except ValueError as error:
        assert "minimum_visible_fraction" in str(error)
    else:
        raise AssertionError("Expected invalid configuration")


def test_background_donors_exclude_person_boxes_and_are_reproducible():
    class Sample:
        image_id = 4
        file_name = "train/scene.jpg"
        width = 512
        height = 512
        annotations = [annotation(bbox=(150, 150, 200, 200))]

    first = build_train_background_donors([Sample()], patch_size=64, seed=5)
    second = build_train_background_donors([Sample()], patch_size=64, seed=5)
    assert first == second and first
    person = (134, 134, 366, 366)
    for region in first:
        left = max(region.box[0], person[0]); top = max(region.box[1], person[1])
        right = min(region.box[2], person[2]); bottom = min(region.box[3], person[3])
        assert max(0, right - left) * max(0, bottom - top) == 0


def test_joint_extraction_uses_canonical_last_hidden_state():
    class Processor:
        image_mean = [0.0, 0.0, 0.0]
        image_std = [1.0, 1.0, 1.0]

    class Model(nn.Module):
        def forward(self, pixel_values, output_hidden_states=False):
            token_count = 1 + 2
            hidden = tuple(
                torch.full((1, token_count, 3), float(index + 1))
                for index in range(13)
            )
            final = torch.tensor([1.0, 2.0, 4.0]).view(1, 1, 3).repeat(1, token_count, 1)
            return SimpleNamespace(hidden_states=hidden, last_hidden_state=final)

    intermediate, final, info = extract_mvr_and_final_patch_features(
        Image.new("RGB", (32, 16)), Processor(), Model(), torch.device("cpu"),
        short_side=16, layer_indices=(3, 6, 9),
    )
    assert intermediate.shape == (3, 1, 2, 3)
    assert final.shape == (1, 2, 3)
    expected = torch.tensor([1.0, 2.0, 4.0])
    expected = expected / expected.norm()
    assert torch.allclose(final[0, 0], expected)
    assert (info.grid_height, info.grid_width) == (1, 2)


def test_vegetation_filter_rejects_non_green_donor(tmp_path: Path):
    root = tmp_path / "images"
    root.mkdir()
    image = Image.new("RGB", (64, 32), (90, 65, 40))
    image.paste((20, 100, 30), (32, 0, 64, 32))
    image.save(root / "scene.jpg")
    donors = [
        DonorRegion("scene.jpg", (0, 0, 32, 32)),
        DonorRegion("scene.jpg", (32, 0, 64, 32)),
    ]
    assert filter_vegetation_donors(donors, root) == [donors[1]]
