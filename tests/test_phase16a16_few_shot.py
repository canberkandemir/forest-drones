import pytest

from forestpersons.phase16a16_few_shot import (
    build_clean_prefix,
    compatible_cell,
    exposure_summary,
)


def rows(count):
    return [{"image_id": index, "file_name": f"g/{index:04d}.jpg"} for index in range(count)]


def test_clean_prefix_excludes_protected_and_preserves_order():
    selected, audit = build_clean_prefix({"images": rows(10)}, {"g/0001.jpg", "g/0004.jpg"}, 5)
    assert [row["image_id"] for row in selected] == [0, 2, 3, 5, 6]
    assert audit["source_protected_overlap"] == 2
    assert audit["selected_protected_overlap"] == 0


def test_clean_prefix_rejects_insufficient_eligible_rows():
    with pytest.raises(ValueError):
        build_clean_prefix({"images": rows(3)}, {"g/0000.jpg"}, 3)


def test_exposure_and_compatibility_accounting():
    summary = exposure_summary(400, 20, 4)
    assert summary == {"unique_images": 400, "epochs": 20, "image_exposures": 8000, "optimizer_steps_floor": 2000}
    a = {"manifest_sha256": "x", "epochs": 20, "seed": 7, "image_exposures": 8000}
    assert compatible_cell(a, dict(a))
    assert not compatible_cell(a, {**a, "seed": 8})
