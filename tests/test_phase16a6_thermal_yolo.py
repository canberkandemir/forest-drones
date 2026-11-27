from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.prepare_yolo_forestpersons import coco_bbox_to_yolo
from scripts.train_phase16a6_thermal_yolo import verify_dataset
from forestpersons.phase16a6_analysis import analyze_saved_predictions, size_group


def test_thermal_yolo_coordinate_conversion_clips_and_normalizes() -> None:
    assert coco_bbox_to_yolo([0, 0, 64, 48], 640, 480) == pytest.approx((0.05, 0.05, 0.1, 0.1))
    assert coco_bbox_to_yolo([-10, -5, 20, 15], 640, 480) == pytest.approx((5 / 640, 5 / 480, 10 / 640, 10 / 480))
    assert coco_bbox_to_yolo([10, 10, 0, 2], 640, 480) is None


def test_phase16a6_dataset_gate(tmp_path: Path) -> None:
    yaml = tmp_path / "dataset.yaml"
    yaml.write_text("path: .\n", encoding="utf-8")
    (tmp_path / "conversion_summary.json").write_text(
        json.dumps({"train": {"images": 400}, "val": {"images": 100}, "overlap_images": 0}),
        encoding="utf-8",
    )
    assert verify_dataset(yaml, 400)["val"]["images"] == 100
    with pytest.raises(ValueError, match="budget"):
        verify_dataset(yaml, 1000)


def test_phase16a6_saved_prediction_diagnostics() -> None:
    ground_truth = [
        {"image_id": 1, "bbox": [0, 0, 10, 10]},
        {"image_id": 1, "bbox": [100, 100, 40, 40]},
    ]
    predictions = [
        {"image_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 1, "bbox": [102, 102, 40, 40], "score": 0.8},
    ]
    result = analyze_saved_predictions(ground_truth, predictions, 0.85)
    assert result["saved_candidate_coverage_iou75"] == 1.0
    assert result["by_size"]["lt32"]["recall"] == 1.0
    assert result["by_size"]["32_to_64"]["recall"] == 0.0
    assert size_group([0, 0, 64, 10]) == "ge64"
