"""CPU-safe offline verification tests for Stage 11.12E final model selection."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/publication/stage_11_12e_final_model_selection.json"
DOC_DIR = ROOT / "docs/publication/stage_11_12e"
REPORT_PATH = ROOT / "docs/publication/stage_11_12e_final_model_selection_report.md"

EXPECTED_CATEGORIES = {
    "Standalone RGB",
    "Standalone Thermal",
    "AOS Thermal Multi-View",
    "AOS RGB-Thermal Multi-View",
    "Maximum Recall",
    "Maximum Localization",
    "False-Positive Reduction",
    "Cross-Dataset Generalization",
}

EXPECTED_CSVS = [
    "checkpoint_and_workbook_verification.csv",
    "unified_architecture_comparison.csv",
    "category_winners_8_profiles.csv",
    "consolidated_holm_statistical_evidence.csv",
    "pareto_frontier_analysis.csv",
    "negative_results_and_tradeoffs.csv",
    "final_manuscript_artifact_index.csv",
    "stage_11_12e_decision_matrix.csv",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_stage_11_12e_config_invariants() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["stage"] == "11.12E"
    assert cfg["frozen_winner_changed"] is False
    assert cfg["new_training_executed"] is False
    assert cfg["new_inference_executed"] is False
    assert cfg["protected_test_accessed"] is False
    assert cfg["airesq_zip_reopened"] is False
    assert len(cfg["fixed_checkpoints_sha256"]) == 9
    assert len(cfg["preserved_workbooks_sha256"]) == 14
    assert cfg["bibliography_counts"] == {"internship": 225, "publication": 237}


def test_stage_11_12e_artifacts_and_hygiene() -> None:
    summary_path = DOC_DIR / "stage_11_12e_summary.json"
    if not summary_path.is_file():
        pytest.skip("Stage 11.12E summary not generated yet")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "11.12E"
    assert summary["new_training_executed"] is False
    assert summary["new_inference_executed"] is False
    assert summary["frozen_winner_changed"] is False
    assert summary["protected_test_accessed"] is False
    assert summary["airesq_zip_reopened"] is False
    assert summary["next_stages_started"] is False
    assert summary["workbook_out_sheets"] == 129
    assert len(summary["preserved_workbooks_sha256"]) == 14
    assert len(summary["checkpoints_sha256"]) == 9
    assert summary["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert len(summary["figures"]) == 6

    for name in EXPECTED_CSVS + ["stage_11_12e_summary.json"]:
        p = DOC_DIR / name
        assert p.is_file(), name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, name
        assert "/Users/" not in raw.decode("utf-8"), name
        if p.suffix == ".csv":
            with p.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            hdr = len(rows[0])
            assert all(len(r) == hdr for r in rows), f"Column mismatch in {name}"

    cats = _read_csv(DOC_DIR / "category_winners_8_profiles.csv")
    assert {r["category"] for r in cats} == EXPECTED_CATEGORIES

    dec = _read_csv(DOC_DIR / "stage_11_12e_decision_matrix.csv")
    assert all(r["frozen_winner_changed"] == "False" for r in dec)
    assert any(r["decision"] == "RETAIN_FROZEN_PRIMARY_WINNER" for r in dec)

    negs = _read_csv(DOC_DIR / "negative_results_and_tradeoffs.csv")
    assert len(negs) >= 8

    for doc in (
        REPORT_PATH,
        DOC_DIR / "supervisor_final_selection_brief.md",
        DOC_DIR / "manuscript_preparation_checklist.md",
    ):
        assert doc.is_file(), doc.name
        raw = doc.read_bytes()
        assert b"\r\n" not in raw, doc.name
        assert "/Users/" not in raw.decode("utf-8"), doc.name
