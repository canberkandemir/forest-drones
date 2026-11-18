import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.export_forestbelongings_predictions import load_selected_records
from scripts.analyze_forestbelongings_threshold_mitigation import parse_thresholds
from scripts.prepare_forestbelongings_review import box_iou


def test_load_selected_records_filters_overlap_and_resolves_paths(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir(exist_ok=True)
    Image.new("RGB", (8, 6)).save(images / "a.jpg")
    Image.new("RGB", (8, 6)).save(images / "b.jpg")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join((
        json.dumps({"image_id": 1, "file_name": "a.jpg", "primary_evaluation_eligible": True}),
        json.dumps({"image_id": 2, "file_name": "b.jpg", "primary_evaluation_eligible": False}),
    )) + "\n")
    selected = load_selected_records(manifest, images)
    assert [row["image_id"] for row in selected] == [1]
    assert selected[0]["image_path"] == images / "a.jpg"
    assert len(load_selected_records(manifest, images, True)) == 2


def test_load_selected_records_rejects_missing_or_duplicate(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "image_id": 1, "file_name": "missing.jpg", "primary_evaluation_eligible": True,
    }) + "\n")
    with pytest.raises(FileNotFoundError):
        load_selected_records(manifest, tmp_path)

    Image.new("RGB", (4, 4)).save(tmp_path / "same.jpg")
    row = {"image_id": 3, "file_name": "same.jpg", "primary_evaluation_eligible": True}
    manifest.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="duplicate image_id"):
        load_selected_records(manifest, tmp_path)


def test_threshold_sensitivity_requires_predeclared_sorted_grid() -> None:
    assert parse_thresholds("0.04,0.1,0.5") == [0.04, 0.1, 0.5]
    with pytest.raises(ValueError, match="unique, sorted"):
        parse_thresholds("0.5,0.1")


def test_review_iou_supports_disagreement_detection() -> None:
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 4, 4], [5, 5, 9, 9]) == 0.0
