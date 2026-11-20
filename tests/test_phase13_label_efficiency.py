from __future__ import annotations

import json
from pathlib import Path

import pytest

from forestpersons.phase13_label_efficiency import (
    PHASE13_BUDGETS,
    make_phase13_family,
    validate_isolation,
    validate_nested_family,
)


def payload(count: int, prefix: str = "train") -> dict:
    return {
        "images": [
            {
                "file_name": f"{prefix}/image_{index:04d}.jpg",
                "folder": prefix,
                "annotation_count": 1,
                "visibility_counts": {str((20, 40, 70, 100)[index % 4]): 1},
                "target_visibility": (20, 40, 70, 100)[index % 4],
                "poses": ["standing"],
                "season": "summer",
            }
            for index in range(count)
        ]
    }


def write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_phase13_nested_family_requires_exact_prefixes() -> None:
    family = {budget: payload(budget) for budget in PHASE13_BUDGETS}
    validate_nested_family(family)
    family[3000]["images"][0]["file_name"] = "other.jpg"
    with pytest.raises(ValueError, match="exact nested prefix"):
        validate_nested_family(family)


def test_phase13_partition_isolation_is_filename_based() -> None:
    result = validate_isolation(payload(2), payload(1, "cal"), payload(1, "eval"))
    assert result == {
        "train_calibration_images": 0,
        "train_evaluation_images": 0,
        "calibration_evaluation_images": 0,
    }
    with pytest.raises(ValueError, match="Image leakage"):
        validate_isolation(payload(2), payload(1), payload(1, "eval"))


def test_make_phase13_family_writes_deterministic_3000_prefix(tmp_path: Path) -> None:
    full = write(tmp_path / "5000.json", payload(5000))
    paths = {
        budget: write(tmp_path / f"{budget}.json", payload(budget))
        for budget in (100, 400, 1000)
    }
    out = tmp_path / "3000.json"
    audit_path = tmp_path / "audit.json"
    audit = make_phase13_family(
        paths,
        full,
        out,
        write(tmp_path / "cal.json", payload(2, "cal")),
        write(tmp_path / "eval.json", payload(2, "eval")),
        audit_path,
    )
    assert audit["nested_prefixes_verified"] is True
    assert json.loads(out.read_text())["images"] == payload(5000)["images"][:3000]
    assert audit["manifests"]["3000"]["persons"] == 3000
