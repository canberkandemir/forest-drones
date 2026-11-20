from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "summarize_phase13_label_efficiency.py"
SPEC = importlib.util.spec_from_file_location("phase13_summary", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(family: str = "yolo11s", budget: int = 100) -> dict:
    return {
        "model_family": family,
        "training_images": budget,
        "checkpoint": "/tmp/model.pt",
        "AP": 0.1,
        "AP50": 0.2,
        "AP75": 0.05,
        "AR100": 0.3,
        "precision": 0.4,
        "recall": 0.5,
        "R20": 0.2,
        "R40": 0.3,
        "R70": 0.5,
        "R100": 0.6,
        "false_positives_per_image": 0.4,
        "confidence_threshold": 0.25,
        "calibration_fp_per_image": 0.42,
    }


def test_normalized_row_requires_every_curve_metric() -> None:
    value = row()
    value.pop("R20")
    with pytest.raises(ValueError, match="R20"):
        MODULE.normalized_row(value)


def test_yolo_row_merges_training_cost_without_changing_metrics(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.json"
    training = tmp_path / "training.json"
    metrics.write_text(json.dumps(row()), encoding="utf-8")
    training.write_text(
        json.dumps(
            {
                "training_images": 100,
                "epochs": 20,
                "training_seconds": 12.5,
                "wandb_run_id": "train-id",
            }
        ),
        encoding="utf-8",
    )
    merged = MODULE.yolo_row(metrics, training)
    assert merged["AP"] == 0.1
    assert merged["training_epochs"] == 20
    assert merged["training_seconds"] == 12.5
    assert merged["training_wandb_run_id"] == "train-id"


def test_checkpoint_paths_are_portable() -> None:
    value = row()
    value["checkpoint"] = "/Users/example/Desktop/LogXY/outputs/run/model.pt"
    assert MODULE.normalized_row(value)["checkpoint"] == (
        "$LOGXY_ARTIFACT_ROOT/outputs/run/model.pt"
    )
