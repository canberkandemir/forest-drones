"""CPU-safe offline unit & artifact verification tests for Stage 11.12C."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from forestpersons.stage11_12c_vitl_sat_vits_ensemble import (
    assert_stage11_12c_split_allowed,
    compute_effective_latency,
    fuse_selective_activation_frame,
    should_activate_vitl_on_frame,
    verify_pair_alignment_record,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/publication/stage_11_12c_vitl_sat_vits_ensemble.json"
DOC_DIR = ROOT / "docs/publication/stage_11_12c"
REPORT_PATH = ROOT / "docs/publication/stage_11_12c_vitl_sat_vits_ensemble_report.md"


def test_split_guard_blocks_protected_and_allows_dev() -> None:
    for bad in ("test1376", "ForestPersons test.json", "protected_test900", "AIResQ_Benchmark.zip", "F0", "F7", "F11"):
        with pytest.raises(PermissionError):
            assert_stage11_12c_split_allowed(bad)
    for ok in ("ForestPersonsIR_val600", "AOS_O1", "non-TEST O1", "POP_dev200", "F8", "F10"):
        assert_stage11_12c_split_allowed(ok)


def test_selective_activation_gate_and_latency_math() -> None:
    pm = np.zeros((32, 32), dtype=np.float32)
    pm[8:18, 8:18] = 0.999
    # Clean high-confidence ViT-S frame -> skip ViT-L
    hi_dets = [{"box": [8.0, 8.0, 18.0, 18.0], "confidence": 0.999}]
    act, reason = should_activate_vitl_on_frame(pm, hi_dets, high_conf_thr=0.995)
    assert act is False and reason == "vits_high_conf_skip"

    # Borderline ViT-S frame -> activate ViT-L
    lo_dets = [{"box": [8.0, 8.0, 18.0, 18.0], "confidence": 0.92}]
    act2, reason2 = should_activate_vitl_on_frame(pm, lo_dets, high_conf_thr=0.995)
    assert act2 is True and reason2 == "borderline_det"

    # Empty frame -> activate ViT-L
    act3, reason3 = should_activate_vitl_on_frame(np.zeros((32, 32), dtype=np.float32), [], high_conf_thr=0.995)
    assert act3 is True and reason3 == "empty_no_signal"

    # Selective fusion preserves exact ViT-S detections when skipped
    out_skip, did_act, _ = fuse_selective_activation_frame(
        pm, np.ones_like(pm), hi_dets, [], mode="vits_primary_rescue", protect_thr=0.995
    )
    assert did_act is False and out_skip == hi_dets

    # Selective rescue activates and rescues high-conf unmatched ViT-L det
    vitl_det = [{"box": [100.0, 100.0, 120.0, 120.0], "confidence": 0.996}]
    out_act, did_act2, _ = fuse_selective_activation_frame(
        pm, pm, lo_dets, vitl_det, mode="vits_primary_rescue", protect_thr=0.995, rescue_floor=0.99
    )
    assert did_act2 is True and len(out_act) == 2

    # Effective latency math
    lat = compute_effective_latency(33.6, 108.6, 0.25)
    assert lat["always_on_ms"] == pytest.approx(142.2, abs=1e-3)
    assert lat["effective_ms"] == pytest.approx(33.6 + 0.25 * 108.6, abs=1e-3)
    assert lat["speedup_vs_always_on"] > 2.0


def test_pair_alignment_record_schema() -> None:
    a = np.zeros((2, 16, 16), dtype=np.float32)
    b = np.zeros((2, 16, 16), dtype=np.float32)
    a[:, 2:6, 2:6] = 0.8
    b[:, 2:6, 2:6] = 0.9
    rec = verify_pair_alignment_record("ViT-S vs SAT", "TEST_SYN", a, ["k1", "k2"], b, ["k1", "k2"])
    assert rec["pair"] == "ViT-S vs SAT"
    assert rec["exact_key_parity"] is True
    assert rec["model_a_only_fg_px"] == 0
    assert rec["model_b_only_fg_px"] == 0


def test_config_invariants() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["stage"] == "11.12C"
    assert cfg["frozen_winner_changed"] is False
    assert len(cfg["preserved_workbooks_sha256"]) == 12
    assert cfg["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert "SAT-493M" in cfg["checkpoints"]["vitl_sat_norm"]
    assert "ImageNet" in cfg["checkpoints"]["vits16_norm"]
    assert "ImageNet" in cfg["checkpoints"]["vitl_web_norm"]


def test_stage_11_12c_artifacts_if_present() -> None:
    summary_path = DOC_DIR / "stage_11_12c_summary.json"
    if not summary_path.is_file():
        pytest.skip("Stage 11.12C artifacts not generated yet")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "11.12C"
    assert summary["protected_test_accessed"] is False
    assert summary["airesq_zip_reopened"] is False
    assert summary["frozen_winner_changed"] is False
    assert summary["workbook_out_sheets"] == 111
    assert len(summary["preserved_workbooks_sha256"]) == 12
    assert summary["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert summary["wandb"]["url"].startswith("https://")
    expected_csvs = [
        "checkpoint_and_alignment_audit.csv",
        "ir_val600_experiments_1_to_10.csv",
        "ir_val600_visibility_and_sequence.csv",
        "aos_40vp_experiments_1_to_10.csv",
        "aos_40vp_per_scene_and_order.csv",
        "pop_dev200_experiments_1_to_10.csv",
        "fp_suppression_and_loc_decomposition.csv",
        "selective_activation_efficiency.csv",
        "paired_bootstrap_holm_ci.csv",
    ]
    for name in expected_csvs + ["stage_11_12c_summary.json"]:
        p = DOC_DIR / name
        assert p.is_file(), name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, name
        assert "/Users/" not in raw.decode("utf-8"), name
    assert REPORT_PATH.is_file()
    assert b"\r\n" not in REPORT_PATH.read_bytes()
    assert "/Users/" not in REPORT_PATH.read_text(encoding="utf-8")
