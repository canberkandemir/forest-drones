from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from forestpersons.benchmarking import (
    BenchmarkProtocol,
    BenchmarkRecord,
    UNAVAILABLE,
    are_comparable,
    build_registry_inventory,
    candidate_belongings_overlaps,
    dice_score,
    duplicate_record_ids,
    hd95,
    identify_split,
    load_benchmark_records,
    load_experiment_registry,
    mask_iou,
    mean_iou,
    normalize_metric_value,
    subgroup_recall,
    write_csv_rows,
)


def record(record_id: str, split: str = "val600") -> BenchmarkRecord:
    return BenchmarkRecord(
        record_id=record_id,
        experiment="example",
        status="completed",
        model="model",
        protocol=BenchmarkProtocol(
            dataset="ForestPersons RGB",
            split=split,
            metric_family="bbox_coco_and_iou50_operating",
            iou_matching="0.50 one-to-one",
            max_detections="100",
            threshold_source="calibration200",
            nms="0.50",
            image_set_id="manifest-sha",
        ),
        metrics={"AP": 0.5},
    )


def test_missing_metric_and_split_identification() -> None:
    assert normalize_metric_value(None) == UNAVAILABLE
    assert normalize_metric_value(float("nan")) == UNAVAILABLE
    assert normalize_metric_value(0.0) == 0.0
    assert identify_split("train5000; calibration200; val600") == (
        "validation600+calibration200+train5000"
    )
    assert identify_split("unknown external data") == UNAVAILABLE


def test_registry_requires_canonical_columns(tmp_path: Path) -> None:
    registry = tmp_path / "registry.csv"
    with registry.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["phase", "experiment"])
        writer.writeheader()
        writer.writerow({"phase": "phase1", "experiment": "x"})
    with pytest.raises(ValueError, match="missing columns"):
        load_experiment_registry(registry)


def test_benchmark_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    payload = [
        {
            "record_id": "duplicate",
            "experiment": "x",
            "status": "completed",
            "model": "m",
            "protocol": {
                "dataset": "d",
                "split": "s",
                "metric_family": "f",
            },
            "metrics": {},
        }
    ] * 2
    path = tmp_path / "records.json"
    import json

    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate benchmark record IDs"):
        load_benchmark_records(path)


def test_comparison_compatibility_is_protocol_strict() -> None:
    assert are_comparable(record("a"), record("b"))
    assert not are_comparable(record("a"), record("b", split="holdout1200"))


def test_duplicate_record_ids_are_detected() -> None:
    assert duplicate_record_ids([record("a"), record("b"), record("a")]) == {"a"}


def test_pose_visibility_grouping_reports_counts_and_intervals() -> None:
    result = subgroup_recall(
        [
            {"matched": True, "visibility": 20, "pose": "lying"},
            {"matched": False, "visibility": 20, "pose": "lying"},
            {"matched": True, "visibility": 40, "pose": None},
        ],
        ["visibility", "pose"],
    )
    assert result[0]["visibility"] == "20"
    assert result[0]["pose"] == "lying"
    assert result[0]["ground_truth"] == 2
    assert result[0]["recall"] == 0.5
    assert 0.0 <= result[0]["ci95_low"] < result[0]["ci95_high"] <= 1.0
    assert result[1]["pose"] == UNAVAILABLE


def test_belongings_overlap_is_candidate_not_definitive_false_positive() -> None:
    overlaps = candidate_belongings_overlaps(
        [{"image_id": 1, "box": [0, 0, 10, 10], "score": 0.8}],
        [{"image_id": 1, "box": [1, 1, 9, 9], "category": "bag"}],
        iou_threshold=0.5,
    )
    assert len(overlaps) == 1
    assert overlaps[0]["belongings_category"] == "bag"
    assert overlaps[0]["review_status"] == "candidate_overlap_requires_person_review"
    with pytest.raises(ValueError, match="positive area"):
        candidate_belongings_overlaps(
            [{"image_id": 1, "box": [0, 0, 0, 10], "score": 0.8}], []
        )


def test_segmentation_metric_interfaces() -> None:
    target = np.array([[0, 1], [0, 1]], dtype=np.uint8)
    prediction = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    assert dice_score(prediction, target) == pytest.approx(0.8)
    assert mask_iou(prediction, target) == pytest.approx(2 / 3)
    assert mean_iou(prediction, target, [0, 1]) == pytest.approx((0.5 + 2 / 3) / 2)
    assert hd95(target, target) == 0.0
    assert hd95(np.zeros((2, 2)), target) is None


def test_inventory_report_generation_preserves_registry_text(tmp_path: Path) -> None:
    source = {
        "phase": "phase3",
        "experiment": "negative result",
        "status": "completed_no_go",
        "entry_point": "scripts/x.py",
        "dependencies": "saved predictions",
        "dataset": "train5000 calibration200 val600",
        "checkpoint_or_model": "none",
        "primary_outputs": "docs/reports/x.md",
        "metrics_or_notes": "AP 0.1; retain result",
    }
    inventory = build_registry_inventory([source])
    assert inventory[0]["execution_class"] == "executed_or_verified"
    assert inventory[0]["metrics_or_notes"] == "AP 0.1; retain result"
    output = tmp_path / "inventory.csv"
    write_csv_rows(output, inventory, list(inventory[0]))
    assert "negative result" in output.read_text(encoding="utf-8")
