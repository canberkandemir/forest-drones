from __future__ import annotations

import json
from pathlib import Path

import pytest

from forestpersons.rgb_thermal_feasibility import (
    supports_coordinate_level_fusion,
    validate_dataset_record,
    validate_pair_manifest,
)


def test_registered_dataset_requires_evidence_and_common_frame() -> None:
    record = {
        "name": "synthetic",
        "pairing_status": "verified_paired_registered",
        "local_available": True,
        "modalities": ["rgb", "thermal"],
        "pair_count": 2,
        "common_coordinate_frame": True,
        "registration_evidence": "known homography",
    }
    validate_dataset_record(record)
    assert supports_coordinate_level_fusion(record)
    with pytest.raises(ValueError, match="common coordinate frame"):
        validate_dataset_record({**record, "common_coordinate_frame": False})


def test_unregistered_pairs_cannot_enable_coordinate_level_fusion() -> None:
    record = {
        "name": "paired-but-shifted",
        "pairing_status": "verified_paired_unregistered",
        "local_available": True,
        "modalities": ["rgb", "thermal"],
        "pair_count": 3,
    }
    assert not supports_coordinate_level_fusion(record)


def test_pair_manifest_enforces_complete_modalities_and_group_isolation() -> None:
    records = [
        {
            "pair_id": "a",
            "rgb_path": "rgb/a.png",
            "thermal_path": "thermal/a.png",
            "split": "train",
            "group_id": "flight-1",
        },
        {
            "pair_id": "b",
            "rgb_path": "rgb/b.png",
            "thermal_path": "thermal/b.png",
            "split": "validation",
            "group_id": "flight-2",
        },
    ]
    assert validate_pair_manifest(records) == {"train": 1, "validation": 1}
    with pytest.raises(ValueError, match="missing thermal_path"):
        validate_pair_manifest([{**records[0], "thermal_path": ""}])
    with pytest.raises(ValueError, match="leaks across splits"):
        validate_pair_manifest([records[0], {**records[1], "group_id": "flight-1"}])


def test_phase9_dataset_records_are_machine_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    payload = json.loads(
        (root / "configs/phase9_rgb_thermal_feasibility_20261117.json").read_text()
    )
    assert payload["new_training_or_inference"] is False
    for record in payload["datasets"]:
        validate_dataset_record(record)
