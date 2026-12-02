from pathlib import Path

import pytest

from forestpersons.multi_dataset_training import (
    assert_disjoint_roles,
    assert_nested,
    assert_images_readable,
    exposure_plan,
    image_and_instance_counts,
    manifest_images,
    nested_prefix,
)


def rows(prefix: str, count: int, start: int = 0):
    return [
        {"image_id": start + index, "file_name": f"{prefix}/frame_{start + index:04d}.jpg"}
        for index in range(count)
    ]


def test_b200_prefix_is_reproducible_and_nested():
    frozen = rows("F1", 400)
    first = nested_prefix(frozen, 200)
    second = nested_prefix(frozen, 200)
    assert first == second
    assert_nested(first[:100], first)
    assert_nested(first, frozen)


def test_manifest_rejects_duplicate_identity():
    with pytest.raises(ValueError, match="duplicate"):
        manifest_images({"images": rows("F1", 1) * 2})


def test_manifest_rejects_id_and_filename_collisions_independently():
    with pytest.raises(ValueError, match="duplicate"):
        manifest_images({"images": [
            {"image_id": 1, "file_name": "F1/a.jpg"},
            {"image_id": 1, "file_name": "F1/b.jpg"},
        ]})
    with pytest.raises(ValueError, match="duplicate"):
        manifest_images({"images": [
            {"image_id": 1, "file_name": "F1/a.jpg"},
            {"image_id": 2, "file_name": "F1/A.JPG"},
        ]})


def test_role_isolation_checks_filenames_and_acquisitions():
    assert_disjoint_roles(
        {"train": rows("F1", 2), "calibration": rows("F13", 2, 10)},
        group_key=lambda row: row["file_name"].split("/")[0],
    )
    with pytest.raises(ValueError, match="Acquisition-group leakage"):
        assert_disjoint_roles(
            {"train": rows("F1", 2), "calibration": rows("F1", 2, 10)},
            group_key=lambda row: row["file_name"].split("/")[0],
        )


def test_matched_b200_exposure_plans():
    target = exposure_plan(source_images=0, target_images=200, epochs=2, gradient_accumulation=4)
    mixed = exposure_plan(source_images=200, target_images=200, epochs=2, gradient_accumulation=8)
    assert target["target_exposures"] == mixed["target_exposures"] == 400
    assert target["optimizer_steps"] == mixed["optimizer_steps"] == 100
    assert mixed["total_exposures"] == 2 * target["total_exposures"]


def test_image_readability_check(tmp_path: Path):
    path = tmp_path / "images" / "F1" / "frame.jpg"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not decoded here")
    assert_images_readable(tmp_path, [{"image_id": 1, "file_name": "F1/frame.jpg"}])
    with pytest.raises(FileNotFoundError):
        assert_images_readable(tmp_path, [{"image_id": 2, "file_name": "F1/missing.jpg"}])


def test_instance_counts_preserve_verified_visibility_and_pose_only():
    selected = rows("seq", 2)
    annotations = [
        {"image_id": 0, "visibility_level": 20, "pose": "lying"},
        {"image_id": 0, "visibility_level": 40, "pose": "standing"},
        {"image_id": 1, "visibility_level": None, "pose": None},
        {"image_id": 99, "visibility_level": 100, "pose": "standing"},
    ]
    result = image_and_instance_counts(selected, annotations)
    assert result["images"] == 2
    assert result["person_instances"] == 3
    assert result["visibility"] == {"20": 1, "40": 1}
    assert result["pose"] == {"lying": 1, "standing": 1}
