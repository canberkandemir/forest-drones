"""CPU-safe offline verification tests for Stage 11.12I final publication closure."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from forestpersons.stage11_12i_final_closure import (
    REQUIRED_9_CATEGORIES,
    assert_stage11_12i_no_test_access,
    classify_evidence_tier,
    pareto_mask_max_max,
    pareto_mask_max_min,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/publication/stage_11_12i_final_closure.json"
DOC_DIR = ROOT / "docs/publication/stage_11_12i"
REPORT_PATH = ROOT / "docs/publication/stage_11_12i_final_closure_report.md"

EXPECTED_CSVS = [
    "checkpoint_and_workbook_verification.csv",
    "unified_master_benchmark_11_1_to_11_12h.csv",
    "category_winners_9_profiles.csv",
    "pareto_frontiers_aos_ir_compute.csv",
    "consolidated_evidence_tiers_holm.csv",
    "negative_results_and_limitations.csv",
    "final_manuscript_artifact_index.csv",
    "stage_11_12i_decision_matrix.csv",
    "publication_ready_tables_summary.csv",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_closure_helpers_and_guards() -> None:
    assert_stage11_12i_no_test_access("val600")
    for bad in ("test1376", "protected_test900.json", "AIResQ_Benchmark.zip", "F0", "F7"):
        with pytest.raises(PermissionError):
            assert_stage11_12i_no_test_access(bad)

    assert pareto_mask_max_max([(1.0, 2.0), (2.0, 1.0), (0.5, 0.5)]) == [True, True, False]
    assert pareto_mask_max_min([(0.95, 0.20), (0.98, 0.30), (0.94, 0.25)]) == [True, True, False]
    assert classify_evidence_tier(0.002, 0.03125) == "statistically_supported_exploratory_dev"
    assert classify_evidence_tier(0.002, 0.0625) == "descriptive_bootstrap_only_exact_ns"
    assert classify_evidence_tier(0.25, 0.5) == "non_significant_or_negative"


def test_stage_11_12i_config_and_artifacts_hygiene() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["stage"] == "11.12I"
    assert cfg["frozen_winner_changed"] is False
    assert cfg["new_training_executed"] is False
    assert cfg["new_inference_executed"] is False
    assert cfg["protected_test_accessed"] is False
    assert cfg["airesq_zip_reopened"] is False
    assert len(cfg["fixed_checkpoints_sha256"]) == 16
    assert len(cfg["preserved_workbooks_sha256"]) == 18
    assert cfg["bibliography_counts"] == {"internship": 225, "publication": 237}

    summary_path = DOC_DIR / "stage_11_12i_summary.json"
    if not summary_path.is_file():
        pytest.skip("Stage 11.12I summary not generated yet")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "11.12I"
    assert summary["new_training_executed"] is False
    assert summary["new_inference_executed"] is False
    assert summary["frozen_winner_changed"] is False
    assert summary["protected_test_accessed"] is False
    assert summary["airesq_zip_reopened"] is False
    assert summary["next_stages_started"] is False
    assert summary["workbook_out_sheets"] == 165
    assert len(summary["preserved_workbooks_sha256"]) == 18
    assert len(summary["checkpoints_sha256"]) == 16
    assert summary["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert len(summary["figures"]) == 6

    for name in EXPECTED_CSVS + ["stage_11_12i_summary.json"]:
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

    cats = _read_csv(DOC_DIR / "category_winners_9_profiles.csv")
    assert {r["category"] for r in cats} == set(REQUIRED_9_CATEGORIES)
    assert len(_read_csv(DOC_DIR / "negative_results_and_limitations.csv")) >= 14
    dec = _read_csv(DOC_DIR / "stage_11_12i_decision_matrix.csv")
    assert all(r["frozen_winner_changed"] == "False" for r in dec)
    assert any(r["decision"] == "RETAIN_FROZEN_PRIMARY_WINNER" for r in dec)

    for doc in (
        REPORT_PATH,
        DOC_DIR / "supervisor_final_selection_brief.md",
        DOC_DIR / "manuscript_preparation_checklist.md",
    ):
        assert doc.is_file(), doc.name
        raw = doc.read_bytes()
        assert b"\r\n" not in raw, doc.name
        assert "/Users/" not in raw.decode("utf-8"), doc.name
