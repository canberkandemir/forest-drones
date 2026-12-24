"""CPU-safe offline regression tests for Stage 11.12G SAT-distilled + RGB LoRA fusion."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from forestpersons.stage11_12g_sat_rgb_lora_fusion import (
    POSITIVE_AOS_SCENES,
    assert_stage11_12g_split_allowed,
    build_multimodal_compute_summary,
    compute_matched_distillation_deltas,
    verify_oof_fold_assignment,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/publication/stage_11_12g_sat_rgb_lora_fusion.json"
DOC_DIR = ROOT / "docs/publication/stage_11_12g"
REPORT_PATH = ROOT / "docs/publication/stage_11_12g_sat_rgb_lora_fusion_report.md"


def test_split_guard_and_oof_provenance() -> None:
    for ok in ("TRAIN", "VALID", "non-test", "O1", "O6", "F8", "F10"):
        assert_stage11_12g_split_allowed(ok)
    for bad in ("test1376", "test.json", "protected_test900.json", "AIResQ_Benchmark.zip", "F0", "F7", "F9", "F11"):
        with pytest.raises(PermissionError):
            assert_stage11_12g_split_allowed(bad)
    verify_oof_fold_assignment({s: s for s in POSITIVE_AOS_SCENES})
    bad_map = {s: s for s in POSITIVE_AOS_SCENES}
    bad_map["O4"] = "O1"
    with pytest.raises(PermissionError):
        verify_oof_fold_assignment(bad_map)


def test_distillation_delta_and_compute_helpers() -> None:
    ev = {
        "E3": {"LOSO_R25_micro": 0.9896, "LOSO_R25_macro": 0.9833, "LOSO_R50": 0.70, "AP50": 0.5558, "LOSO_FP25": 0.3333, "empty_FP": 0.0, "decomp": {"tp_rescued_vs_A": 1, "th_lost_vs_A": 0}},
        "E5": {"LOSO_R25_micro": 0.9688, "LOSO_R25_macro": 0.9600, "LOSO_R50": 0.78, "AP50": 0.6400, "LOSO_FP25": 0.3667, "empty_FP": 0.0, "decomp": {"tp_rescued_vs_A": 2, "th_lost_vs_A": 5}},
    }
    rows = compute_matched_distillation_deltas(ev, [("rescue", "P2b_Rescue", "E5", "E3")])
    assert len(rows) == 1
    assert rows[0]["delta_AP50"] == pytest.approx(0.0842, abs=1e-4)
    assert rows[0]["delta_R25_micro"] == pytest.approx(-0.0208, abs=1e-4)

    comp = build_multimodal_compute_summary(
        single_th_ms=22.4, shared_dual_th_ms=31.4, indep_dual_th_ms=44.9, rgb_lora_ms=35.0, rgb_frozen_ms=33.0
    )
    assert comp[0]["overhead_vs_E1_pct"] == 0.0
    assert all(r["overhead_vs_E1_pct"] > 0.0 for r in comp[1:])


def test_stage_11_12g_config_and_artifacts_hygiene() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["stage"] == "11.12G"
    assert cfg["frozen_winner_changed"] is False
    assert cfg["retraining_executed"] is False
    assert cfg["protected_test_accessed"] is False
    assert len(cfg["checkpoints"]["arm3_oof_ckpts_sha256"]) == 6
    assert len(cfg["preserved_workbooks_sha256"]) == 16
    assert cfg["bibliography_counts"] == {"internship": 225, "publication": 237}

    summary_path = DOC_DIR / "stage_11_12g_summary.json"
    if not summary_path.is_file():
        pytest.skip("Stage 11.12G summary not generated yet")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "11.12G"
    assert summary["retraining_executed"] is False
    assert summary["frozen_winner_changed"] is False
    assert summary["protected_test_accessed"] is False
    assert summary["oof_assignment_verified"] is True
    assert summary["next_stages_started"] is False
    assert summary["workbook_out_sheets"] == 147
    assert len(summary["preserved_workbooks_sha256"]) == 16
    assert summary["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert len(summary["figures"]) == 8

    for p in list(DOC_DIR.glob("*.csv")) + [summary_path, REPORT_PATH]:
        assert p.is_file(), p.name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, p.name
        assert "/Users/" not in raw.decode("utf-8"), p.name
        if p.suffix == ".csv":
            with p.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            hdr = len(rows[0])
            assert all(len(r) == hdr for r in rows), f"Column mismatch in {p.name}"
