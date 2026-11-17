"""Validation gates for RGB--thermal pairing and split manifests.

The helpers in this module do not register images or fuse predictions.  They
make the minimum data assumptions explicit before a multimodal experiment is
allowed to use a common coordinate frame.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


PAIRING_STATES = {
    "verified_paired_registered",
    "verified_paired_unregistered",
    "unpaired",
    "insufficient_evidence",
}


def validate_dataset_record(record: Mapping[str, Any]) -> None:
    """Validate one machine-readable RGB--thermal feasibility record."""

    required = {"name", "pairing_status", "local_available", "modalities"}
    missing = required.difference(record)
    if missing:
        raise ValueError(f"dataset record missing fields: {sorted(missing)}")
    if record["pairing_status"] not in PAIRING_STATES:
        raise ValueError(f"unsupported pairing status: {record['pairing_status']}")
    modalities = set(record["modalities"])
    if not modalities.issubset({"rgb", "thermal"}) or not modalities:
        raise ValueError("modalities must contain rgb and/or thermal")
    if record["pairing_status"].startswith("verified_paired"):
        if modalities != {"rgb", "thermal"}:
            raise ValueError("paired datasets must expose both rgb and thermal")
        if int(record.get("pair_count", 0)) <= 0:
            raise ValueError("paired datasets require a positive pair_count")
    if record["pairing_status"] == "verified_paired_registered":
        if not record.get("common_coordinate_frame", False):
            raise ValueError("registered pairs require a verified common coordinate frame")
        if not record.get("registration_evidence"):
            raise ValueError("registered pairs require registration evidence")


def validate_pair_manifest(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Check pair completeness, uniqueness and group-level split isolation.

    Paths need not exist so the function can validate synthetic fixtures and
    pre-download manifests.  If ``group_id`` is supplied, one group may occur
    in only one split.
    """

    pair_ids: set[str] = set()
    rgb_paths: set[str] = set()
    thermal_paths: set[str] = set()
    group_splits: dict[str, str] = {}
    counts: dict[str, int] = {}
    for index, record in enumerate(records):
        for field in ("pair_id", "rgb_path", "thermal_path", "split"):
            if not record.get(field):
                raise ValueError(f"record {index} missing {field}")
        pair_id = str(record["pair_id"])
        rgb_path = str(Path(record["rgb_path"]))
        thermal_path = str(Path(record["thermal_path"]))
        split = str(record["split"])
        if pair_id in pair_ids:
            raise ValueError(f"duplicate pair_id: {pair_id}")
        if rgb_path in rgb_paths or thermal_path in thermal_paths:
            raise ValueError(f"duplicate modality path in pair: {pair_id}")
        pair_ids.add(pair_id)
        rgb_paths.add(rgb_path)
        thermal_paths.add(thermal_path)
        counts[split] = counts.get(split, 0) + 1
        group_id = record.get("group_id")
        if group_id is not None:
            group_id = str(group_id)
            previous = group_splits.setdefault(group_id, split)
            if previous != split:
                raise ValueError(
                    f"group {group_id} leaks across splits: {previous} and {split}"
                )
    if not pair_ids:
        raise ValueError("pair manifest is empty")
    return counts


def supports_coordinate_level_fusion(record: Mapping[str, Any]) -> bool:
    """Return whether boxes/features may share coordinates without a new fit."""

    validate_dataset_record(record)
    return record["pairing_status"] == "verified_paired_registered"
