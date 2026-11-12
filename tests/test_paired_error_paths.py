from pathlib import Path

from scripts.analyze_yolo_dinov3_paired_errors import ROOT, recorded_path


def test_recorded_path_supports_repository_and_external_artifacts(tmp_path: Path) -> None:
    inside = ROOT / "outputs" / "example.json"
    outside = tmp_path / "example.json"
    assert recorded_path(inside) == "outputs/example.json"
    assert recorded_path(outside) == str(outside.resolve())
