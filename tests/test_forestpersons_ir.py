import numpy as np
from PIL import Image

from forestpersons.forestpersons_ir import (
    clean_coco_subset,
    deterministic_sample,
    parse_person_category,
    thermal_to_rgb,
)
from scripts.evaluate_forestpersons_ir_zero_shot import wilson_interval


def test_category_parser() -> None:
    assert parse_person_category("standing_20") == ("standing", 20)
    assert parse_person_category("lying_100") == ("lying", 100)
    assert parse_person_category("unknown_0") is None


def test_thermal_preprocessing_repeats_intensity_without_enhancement() -> None:
    source = Image.fromarray(np.asarray([[0, 17], [128, 255]], dtype=np.uint8), mode="L")
    converted = np.asarray(thermal_to_rgb(source))
    assert converted.shape == (2, 2, 3)
    assert np.array_equal(converted[..., 0], np.asarray(source))
    assert np.array_equal(converted[..., 0], converted[..., 1])
    assert np.array_equal(converted[..., 1], converted[..., 2])


def test_deterministic_sample() -> None:
    rows = [{"id": value, "file_name": f"s/{value}.jpg"} for value in range(10)]
    assert deterministic_sample(rows, 4, 7) == deterministic_sample(rows, 4, 7)
    assert len(deterministic_sample(rows, 4, 7)) == 4


def test_clean_subset_filters_face_unknown_and_zero_boxes() -> None:
    source = {
        "images": [{"id": 1, "file_name": "images/seq/a.jpg", "width": 10, "height": 10}],
        "categories": [{"id": 10, "name": "standing_20"}, {"id": 13, "name": "unknown_0"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10, "bbox": [1, 2, 3, 4]},
            {"id": 2, "image_id": 1, "category_id": 10, "bbox": [1, 2, 0, 4]},
            {"id": 3, "image_id": 1, "category_id": 13, "bbox": [1, 2, 3, 4]},
            {"id": 4, "image_id": 1, "category_id": "face", "bbox": [1, 2, 3, 4]},
        ],
    }
    clean, audit = clean_coco_subset(source, source["images"], "train")
    assert len(clean["annotations"]) == 1
    assert clean["annotations"][0]["category_id"] == 1
    assert clean["annotations"][0]["pose"] == "standing"
    assert clean["annotations"][0]["visibility_level"] == 20
    assert {item["reason"] for item in audit["excluded_annotations"]} == {
        "non_positive_bbox", "non_person_or_unknown_category", "undeclared_face_category"
    }


def test_wilson_interval_is_bounded_and_reflects_denominator() -> None:
    small = wilson_interval(9, 10)
    large = wilson_interval(90, 100)
    assert small is not None and large is not None
    assert 0.0 <= small[0] <= 0.9 <= small[1] <= 1.0
    assert 0.0 <= large[0] <= 0.9 <= large[1] <= 1.0
    assert large[1] - large[0] < small[1] - small[0]
    assert wilson_interval(0, 0) is None
