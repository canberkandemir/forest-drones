from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/export_wandb_research_evidence.py"
SPEC = importlib.util.spec_from_file_location("wandb_export", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_normalize_benchmarks_preserves_missing_metrics(tmp_path: Path) -> None:
    benchmark_dir = tmp_path / "docs" / "benchmarks"
    write_csv(
        benchmark_dir / "phase16a7_example.csv",
        [
            {
                "model": "control",
                "dataset": "ForestPersons",
                "split": "val600",
                "AP": "0.2",
                "AP75": "",
                "FP_per_image": "0.4",
                "wandb_run_id": "abcdefgh",
            }
        ],
    )
    rows = MODULE.normalize_benchmarks(benchmark_dir)
    assert rows[0]["AP"] == 0.2
    assert rows[0]["AP75"] == ""
    assert rows[0]["FP_per_image"] == 0.4
    assert rows[0]["run_id"] == "abcdefgh"


def test_registry_acceptance_excludes_smoke_and_incomplete(tmp_path: Path) -> None:
    registry = tmp_path / "experiments.csv"
    write_csv(
        registry,
        [
            {
                "phase": "phase1",
                "experiment": "accepted",
                "status": "completed",
                "metrics": "W&B abcdef12",
            },
            {
                "phase": "phase1",
                "experiment": "smoke",
                "status": "completed",
                "metrics": "smoke W&B 1234abcd",
            },
            {
                "phase": "phase2",
                "experiment": "blocked",
                "status": "blocked",
                "metrics": "W&B deadbee1",
            },
        ],
    )
    accepted, phase_by_run = MODULE.accepted_run_map(registry)
    assert accepted == {"abcdef12"}
    assert phase_by_run["1234abcd"] == "phase1"
    assert phase_by_run["deadbee1"] == "phase2"


def test_registry_acceptance_does_not_count_iso_compact_dates_as_run_ids(
    tmp_path: Path,
) -> None:
    registry = tmp_path / "experiments.csv"
    write_csv(
        registry,
        [
            {
                "phase": "phase16a17",
                "experiment": "dated result",
                "status": "completed",
                "metrics": "executed 20261208; W&B mezj9z6y",
            }
        ],
    )
    accepted, _ = MODULE.accepted_run_map(registry)
    assert accepted == {"mezj9z6y"}


def test_error_decomposition_has_dedicated_comparison_table() -> None:
    row = {"source_file": "docs/benchmarks/phase16a17_error_decomposition.csv"}
    tables = MODULE.retrospective_tables([row])
    assert tables == {"error_decomposition": [row]}


def test_discrepancy_requires_comparable_run_metric() -> None:
    rows = [
        {
            "run_id": "abcdefgh",
            "source_file": "docs/benchmarks/example.csv",
            "source_row": 2,
            "AP": 0.4,
            "AP50": "",
            "AP75": "",
            "AR100": "",
            "recall": "",
            "R20": "",
            "R40": "",
            "FP_per_image": "",
        }
    ]
    assert MODULE.discrepancy_rows(rows, {"abcdefgh": {"AP": 0.4}}) == []
    differences = MODULE.discrepancy_rows(rows, {"abcdefgh": {"AP": 0.5}})
    assert len(differences) == 1
    assert differences[0]["difference"] == pytest.approx(0.1)
