import hashlib
import json
from pathlib import Path

import pytest

from forestpersons.statistical_validation import (
    manifest_inventory,
    prediction_inventory,
    sha256_file,
    verify_inputs,
)


def _write_json(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_inventory_preserves_released_folder_counts() -> None:
    manifest = {"images": [
        {"image_id": 1, "file_name": "a/1.jpg", "folder": "a", "annotation_count": 2, "visibilities": [20, 40], "visibility_counts": {"20": 1, "40": 1}},
        {"image_id": 2, "file_name": "a/2.jpg", "folder": "a", "annotation_count": 2, "visibilities": [20], "visibility_counts": {"20": 2}},
        {"image_id": 3, "file_name": "b/3.jpg", "folder": "b", "annotation_count": 0, "visibilities": []},
    ]}
    result = manifest_inventory(manifest)
    assert result["images"] == 3
    assert result["folders"] == ["a", "b"]
    assert result["folder_image_counts"] == {"a": 2, "b": 1}
    assert result["manifest_ground_truth"] == 4
    assert result["visibility_counts"] == {20: 3, 40: 1}


def test_manifest_inventory_rejects_duplicate_image_ids() -> None:
    manifest = {"images": [
        {"image_id": 1, "file_name": "a/1.jpg"},
        {"image_id": 1, "file_name": "b/2.jpg"},
    ]}
    with pytest.raises(ValueError, match="duplicate image IDs"):
        manifest_inventory(manifest)


def test_prediction_inventory_reports_missing_and_unknown_images() -> None:
    rows = [
        {"image_id": 1, "bbox": [0, 0, 1, 1], "score": 0.2},
        {"image_id": 4, "bbox": [0, 0, 1, 1], "score": 0.3},
    ]
    result = prediction_inventory(rows, {1, 2})
    assert result["covered_images"] == 1
    assert result["missing_images"] == [2]
    assert result["unknown_image_ids"] == [4]


def test_verify_inputs_checks_hashes_population_and_prediction_coverage(tmp_path: Path) -> None:
    manifest = {"images": [
        {"image_id": 1, "file_name": "a/1.jpg", "folder": "a", "annotation_count": 1, "visibilities": [20]},
        {"image_id": 2, "file_name": "b/2.jpg", "folder": "b", "annotation_count": 1, "visibilities": [40]},
    ]}
    predictions = [
        {"image_id": 1, "bbox": [0, 0, 2, 2], "score": 0.25},
        {"image_id": 2, "bbox": [0, 0, 2, 2], "score": 0.5},
    ]
    manifest_sha = _write_json(tmp_path / "manifest.json", manifest)
    prediction_sha = _write_json(tmp_path / "predictions.json", predictions)
    config = {
        "phase": "test", "manifest": "manifest.json", "manifest_sha256": manifest_sha,
        "expected_images": 2, "expected_ground_truth": 2, "expected_folders": 2,
        "models": {"model": {
            "predictions": "predictions.json", "prediction_sha256": prediction_sha,
            "expected_saved_predictions": 2, "expected_minimum_score": 0.25,
        }},
    }
    config_path = tmp_path / "config.json"
    _write_json(config_path, config)
    result = verify_inputs(config_path, tmp_path)
    assert result["integrity"] == "PASS"
    assert result["models"]["model"]["maximum_score"] == 0.5
    assert sha256_file(tmp_path / "manifest.json") == manifest_sha
