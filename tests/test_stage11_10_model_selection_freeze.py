"""Offline CPU-safe regression tests for Stage 11.10 (Final Benchmark & Model Selection Freeze)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_10"
CONFIG_PATH = ROOT / "configs/publication/stage_11_10_model_selection_freeze.json"
REPORT_PATH = ROOT / "docs/publication/stage_11_10_model_selection_freeze.md"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_stage_11_10_hygiene_and_guardrails() -> None:
    for p in (CONFIG_PATH, REPORT_PATH, STAGE_DIR / "stage_11_10_summary.json"):
        assert p.is_file(), p.name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, p.name
        assert "/Users/" not in raw.decode("utf-8"), p.name
    for csv_p in sorted(STAGE_DIR.glob("*.csv")):
        raw = csv_p.read_bytes()
        assert b"\r\n" not in raw, csv_p.name
        assert "/Users/" not in raw.decode("utf-8"), csv_p.name

    s = json.loads((STAGE_DIR / "stage_11_10_summary.json").read_text(encoding="utf-8"))
    assert s["stage"] == "11.10"
    assert s["status"] == "completed_awaiting_approval"
    assert s["new_training_executed"] is False
    assert s["new_inference_executed"] is False
    assert s["protected_test_accessed"] is False
    assert s["airesq_zip_reopened"] is False
    assert s["manuscript_writing_started"] is False
    assert s["primary_winner"] == "vits16_pseudo_16c7"
    assert s["workbook_sheets"] == 87
    assert len(s["preserved_workbooks_sha256"]) == 9
    assert len(s["figures"]) == 2


def test_stage_11_10_matrix_parity_with_upstream_stages() -> None:
    mat = {r["model_id"]: r for r in _read_csv(STAGE_DIR / "final_benchmark_matrix.csv")}
    assert len(mat) == 15
    assert mat["vits16_pseudo_16c7"]["role"] == "primary_winner"
    assert mat["mr28_f_p1a_max_loc"]["aos_fp_budget_ok"] == "False"
    assert mat["mr28_f_p2b_max_recall"]["aos_fp_budget_ok"] == "True"

    s119 = {r["model_id"]: r for r in _read_csv(ROOT / "docs/publication/stage_11_9/primary_models_summary.csv")}
    for mid, ref in s119.items():
        assert mat[mid]["ir_R50"] == ref["ir_R50"], mid
        assert mat[mid]["ir_F1_50"] == ref["ir_F1_50"], mid
        assert mat[mid]["aos_R25"] == ref["aos_R25"], mid
        assert mat[mid]["aos_FP25"] == ref["aos_FP25"], mid
        assert mat[mid]["pop_zs_R50"] == ref["pop_zs_R50"], mid

    s118 = {r["model_id"]: r for r in _read_csv(ROOT / "docs/publication/stage_11_8/synthetic_boundary_summary.csv")}
    for mid, ref in s118.items():
        assert mat[mid]["syn_vis_biou"] == ref["vis_biou_occ0_60"], mid


def test_stage_11_10_downgraded_claims_and_grsl_budget() -> None:
    claims = _read_csv(STAGE_DIR / "claim_evidence_audit.csv")
    assert len(claims) == 16
    downgraded = [r for r in claims if r["verdict"] == "DOWNGRADED_UNSUPPORTED"]
    assert len(downgraded) == 4
    joined = " | ".join(r["short_claim"].lower() for r in downgraded)
    for required_token in ("single-seed", "silhouette", "arm 2", "pop dev200"):
        assert required_token in joined, required_token

    bmap = _read_csv(STAGE_DIR / "grsl_eaai_figure_table_map.csv")
    grsl_t = [r for r in bmap if r["venue"].startswith("Plan A") and r["item_type"] == "Table"]
    grsl_f = [r for r in bmap if r["venue"].startswith("Plan A") and r["item_type"] == "Figure"]
    assert len(grsl_t) <= 3
    assert len(grsl_f) <= 4
    assert sum(float(r["pages_budgeted"]) for r in grsl_t + grsl_f) < 5.0
