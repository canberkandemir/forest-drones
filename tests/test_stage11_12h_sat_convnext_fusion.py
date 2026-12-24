"""CPU-safe offline regression tests for Stage 11.12H SAT-Distilled ViT-S + ConvNeXt-Tiny fusion."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationGroundTruth
from forestpersons.stage11_12h_sat_convnext_fusion import (
    POSITIVE_AOS_SCENES,
    assert_stage11_12h_split_allowed,
    compute_effective_latency,
    compute_small_and_occluded_recall_audit,
    should_activate_convnext_on_frame,
    subset_aos_probs_by_keys,
    verify_oof_fold_assignment,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/publication/stage_11_12h_sat_convnext_fusion.json"
DOC_DIR = ROOT / "docs/publication/stage_11_12h"
REPORT_PATH = ROOT / "docs/publication/stage_11_12h_sat_convnext_fusion_report.md"


def test_split_guard_and_strict_oof_check() -> None:
    for ok in ("train", "calibration100", "val600", "non-test", "development200", "O1", "O6", "F8", "F10"):
        assert_stage11_12h_split_allowed(ok)
    for bad in ("test1376", "protected_test900.json", "AIResQ_Benchmark.zip", "F0", "F7", "F9", "F11"):
        with pytest.raises(PermissionError):
            assert_stage11_12h_split_allowed(bad)

    good_map = {s: s for s in POSITIVE_AOS_SCENES}
    verify_oof_fold_assignment(good_map)
    bad_map = dict(good_map)
    bad_map["O4"] = "O6"
    with pytest.raises(PermissionError):
        verify_oof_fold_assignment(bad_map)


def test_subset_aos_probs_and_selective_activation() -> None:
    probs = np.arange(4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4)
    keys = ["src::O1:0001", "int::O1:0001", "src::O2:0002", "src::F8:0003"]
    sub = subset_aos_probs_by_keys(probs, keys, ["src::F8:0003".replace("src::", ""), "O1:0001"])
    assert sub.shape == (2, 4, 4)
    assert sub.dtype == np.float32
    assert np.array_equal(sub[0], probs[3])
    assert np.array_equal(sub[1], probs[0])

    with pytest.raises(KeyError):
        subset_aos_probs_by_keys(probs, keys, ["O9:9999"])

    hi_det = [{"box": [0, 0, 10, 10], "confidence": 0.998}]
    lo_det = [{"box": [0, 0, 10, 10], "confidence": 0.950}]
    p = np.zeros((4, 4), dtype=np.float32)
    act, reason = should_activate_convnext_on_frame(p, hi_det, high_conf_thr=0.992)
    assert act is False and reason == "vits_high_conf_skip"
    act2, reason2 = should_activate_convnext_on_frame(p, lo_det, high_conf_thr=0.992)
    assert act2 is True and reason2 == "borderline_det"

    lat = compute_effective_latency(22.5, 19.5, 0.50)
    assert lat["always_on_ms"] == pytest.approx(42.0, abs=1e-3)
    assert lat["effective_ms"] == pytest.approx(32.25, abs=1e-3)
    assert lat["overhead_vs_vits_pct"] > 0.0


def test_small_and_occluded_recall_audit() -> None:
    gt = {
        "img1": [
            EvaluationGroundTruth("img1", 1, [0.0, 0.0, 20.0, 20.0], visibility_level=100),  # small (400 px^2)
            EvaluationGroundTruth("img1", 2, [50.0, 50.0, 100.0, 120.0], visibility_level=20),  # medium (3500 px^2)
            EvaluationGroundTruth("img1", 3, [150.0, 150.0, 270.0, 250.0], visibility_level=40),  # large (12000 px^2)
        ]
    }
    preds = {
        "img1": [
            {"box": [50.0, 50.0, 100.0, 120.0], "confidence": 0.99},
            {"box": [150.0, 150.0, 270.0, 250.0], "confidence": 0.99},
        ]
    }
    aud = compute_small_and_occluded_recall_audit(["img1"], gt, preds, iou_thr=0.50)
    assert aud["total_gt"] == 3 and aud["total_tp"] == 2 and aud["total_missed"] == 1
    assert aud["R_small"] == 0.0 and aud["missed_small"] == 1
    assert aud["R_medium"] == 1.0 and aud["R_large"] == 1.0
    assert aud["R100"] == 0.0 and aud["R20"] == 1.0 and aud["R40"] == 1.0


def test_stage_11_12h_config_and_artifacts_hygiene() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["stage"] == "11.12H"
    assert cfg["frozen_winner_changed"] is False
    assert cfg["retraining_executed"] is False
    assert cfg["protected_test_accessed"] is False
    assert len(cfg["checkpoints"]["arm3_oof_ckpts_sha256"]) == 6
    assert len(cfg["preserved_workbooks_sha256"]) == 17
    assert cfg["bibliography_counts"] == {"internship": 225, "publication": 237}

    summary_path = DOC_DIR / "stage_11_12h_summary.json"
    if not summary_path.is_file():
        pytest.skip("Stage 11.12H summary not generated yet")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "11.12H"
    assert summary["retraining_executed"] is False
    assert summary["frozen_winner_changed"] is False
    assert summary["protected_test_accessed"] is False
    assert summary["oof_assignment_verified"] is True
    assert summary["next_stages_started"] is False
    assert summary["workbook_out_sheets"] == 156
    assert len(summary["preserved_workbooks_sha256"]) == 17
    assert summary["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert len(summary["figures"]) == 8
    assert summary["compute_overhead"]["backbone_sharing_possible"] is False
    assert summary["compute_overhead"]["dual_overhead_vs_arm3_pct"] > 0.0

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
