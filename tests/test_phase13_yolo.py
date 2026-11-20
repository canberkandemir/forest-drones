from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.train_phase13_yolo11s import verified_dataset


def test_phase13_yolo_dataset_gate(tmp_path: Path) -> None:
    yaml = tmp_path / "dataset.yaml"
    yaml.write_text("path: .\n")
    (tmp_path / "conversion_summary.json").write_text(
        json.dumps({"train": {"images": 100}, "val": {"images": 200}})
    )
    assert verified_dataset(yaml, 100)["train"]["images"] == 100
    with pytest.raises(ValueError, match="label budget"):
        verified_dataset(yaml, 400)
