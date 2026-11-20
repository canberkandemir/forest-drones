from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.train_phase14_rtdetr import verified_dataset
from scripts.analyze_phase14_rtdetr import coverage, operating_diagnostics, spearman
from scripts.evaluate_phase14_efficientad_proposals import select_threshold


def write_dataset(tmp_path: Path, train: int = 400, val: int = 200, overlap: int = 0) -> Path:
    yaml_path = tmp_path / "forestpersons_yolo.yaml"
    yaml_path.write_text("path: .\n", encoding="utf-8")
    (tmp_path / "conversion_summary.json").write_text(
        json.dumps(
            {
                "train": {"images": train},
                "val": {"images": val},
                "overlap_images": overlap,
            }
        ),
        encoding="utf-8",
    )
    return yaml_path


def test_phase14_rtdetr_dataset_gate_accepts_train400_calibration200(tmp_path: Path) -> None:
    summary = verified_dataset(write_dataset(tmp_path), 400)
    assert summary["train"]["images"] == 400
    assert summary["val"]["images"] == 200


@pytest.mark.parametrize(
    ("train", "val", "overlap", "message"),
    [
        (100, 200, 0, "label budget"),
        (400, 600, 0, "calibration200"),
        (400, 200, 1, "overlap"),
    ],
)
def test_phase14_rtdetr_dataset_gate_rejects_invalid_protocol(
    tmp_path: Path, train: int, val: int, overlap: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        verified_dataset(write_dataset(tmp_path, train, val, overlap), 400)


def test_phase14_spearman_and_localization_diagnostics() -> None:
    assert spearman([0.1, 0.2, 0.3], [0.2, 0.4, 0.8]) == pytest.approx(1.0)
    ground_truth = {
        1: [
            {"box": [0.0, 0.0, 10.0, 10.0], "visibility_level": 20},
            {"box": [20.0, 20.0, 30.0, 30.0], "visibility_level": 40},
        ]
    }
    predictions = {
        1: [
            {"box": [0.0, 0.0, 10.0, 10.0], "score": 0.9},
            {"box": [0.0, 0.0, 10.0, 10.0], "score": 0.8},
            {"box": [20.5, 20.5, 30.5, 30.5], "score": 0.7},
            {"box": [100.0, 100.0, 110.0, 110.0], "score": 0.6},
        ]
    }
    candidate_coverage = coverage(ground_truth, predictions)
    assert candidate_coverage["iou75_count"] == 2
    diagnostics = operating_diagnostics(ground_truth, predictions, 0.5)
    assert diagnostics["matched_predictions"] == 2
    assert diagnostics["duplicate_false_positives"] == 1
    assert diagnostics["background_false_positives_iou_below_010"] == 1


def test_phase14_efficientad_threshold_selection_uses_fp_budget(tmp_path: Path) -> None:
    from PIL import Image

    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (32, 32)).save(image_path)
    samples = [
        type(
            "Sample",
            (),
            {
                "image_id": 1,
                    "image_path": image_path,
                "annotations": [],
            },
        )()
    ]
    # No annotations makes every proposal an FP. A threshold above the maximum
    # is always included and is therefore the only eligible 0-FP row.
    selected, rows = select_threshold(samples, {1: np.ones((42, 42), dtype=np.float32)}, 0.0)
    assert selected["false_positives_per_image"] == 0.0
    assert selected["recall"] == 0.0
    assert len(rows) >= 2
