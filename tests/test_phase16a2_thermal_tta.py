import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.run_phase16a2_thermal_tta import (
    choose_final_configuration,
    collect_thermal_samples,
    validate_sequence_isolation,
)


def test_sequence_isolation_accepts_disjoint_thermal_sequences() -> None:
    result = validate_sequence_isolation(
        ("calibration", [SimpleNamespace(file_name="056/a.png")]),
        ("validation", [SimpleNamespace(file_name="052/b.png")]),
        ("test", [SimpleNamespace(file_name="076/c.png")]),
    )
    assert result == {"calibration": ["056"], "validation": ["052"], "test": ["076"]}


def test_sequence_isolation_rejects_thermal_leakage() -> None:
    with pytest.raises(ValueError, match="Sequence leakage"):
        validate_sequence_isolation(
            ("calibration", [SimpleNamespace(file_name="056/a.png")]),
            ("validation", [SimpleNamespace(file_name="056/b.png")]),
        )


def test_final_configuration_uses_calibration_only_ordering() -> None:
    summary = {
        "selected": {
            "A_baseline": {"recall": 0.8, "R20": 0.8, "R40": 0.8, "AP75": 0.4, "precision": 0.7, "fp_per_image": 0.4},
            "G_multiscale_wbf": {"recall": 0.9, "R20": 0.8, "R40": 0.8, "AP75": 0.5, "precision": 0.6, "fp_per_image": 0.42},
        }
    }
    assert choose_final_configuration(summary) == "G_multiscale_wbf"


def test_collect_thermal_samples_uses_manifest_split(monkeypatch, tmp_path: Path) -> None:
    image = tmp_path / "images" / "056" / "a.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"image")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"split": "calibration", "sequences": ["056"], "images": [{"file_name": "056/a.png"}]}))
    sample = SimpleNamespace(file_name="056/a.png", image_path=image)
    observed = {}

    class FakeDataset:
        def __init__(self, root, split):
            observed["split"] = split
            self.samples = [sample]

    monkeypatch.setattr("scripts.run_phase16a2_thermal_tta.ForestPersonsDataset", FakeDataset)
    assert collect_thermal_samples(tmp_path, manifest) == [sample]
    assert observed["split"] == "calibration"
