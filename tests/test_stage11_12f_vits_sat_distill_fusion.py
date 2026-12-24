"""CPU-safe offline regression tests for Stage 11.12F recall-localization fusion."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from forestpersons.stage11_12f_vits_sat_distill_fusion import (
    POSITIVE_AOS_SCENES,
    assert_stage11_12f_split_allowed,
    fuse_recall_preserving_loc_refine,
    select_nested_loso_params_aos,
    verify_oof_fold_assignment,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs/publication/stage_11_12f_vits_sat_distill_fusion.json"
DOC_DIR = ROOT / "docs/publication/stage_11_12f"
REPORT_PATH = ROOT / "docs/publication/stage_11_12f_vits_sat_distill_fusion_report.md"


def test_split_guard_and_strict_oof_check() -> None:
    for ok in ("train", "calibration100", "val600", "non-test", "development200", "O1", "O6", "F8", "F10"):
        assert_stage11_12f_split_allowed(ok)
    for bad in ("test1376", "protected_test900.json", "AIResQ_Benchmark.zip", "F0", "F7", "F9", "F11"):
        with pytest.raises(PermissionError):
            assert_stage11_12f_split_allowed(bad)

    good_map = {s: s for s in POSITIVE_AOS_SCENES}
    verify_oof_fold_assignment(good_map)
    bad_map = dict(good_map)
    bad_map["O1"] = "O6"
    with pytest.raises(PermissionError):
        verify_oof_fold_assignment(bad_map)


def test_e12_recall_preserving_invariants_and_guards() -> None:
    orig = [
        {"box": [10.0, 10.0, 30.0, 40.0], "confidence": 0.999},
        {"box": [100.0, 100.0, 120.0, 130.0], "confidence": 0.992},
        {"box": [200.0, 200.0, 220.0, 220.0], "confidence": 0.950},
    ]
    dist = [
        # Valid tight refinement match for orig[0]
        {"box": [12.0, 12.0, 28.0, 38.0], "confidence": 0.98},
        # Guard-rejected match for orig[1] (same center, huge area ratio > 2.5)
        {"box": [70.0, 65.0, 150.0, 165.0], "confidence": 0.99},
        # Unmatched extra distilled box — MUST NOT be added!
        {"box": [400.0, 400.0, 430.0, 440.0], "confidence": 0.9999},
    ]
    out, stats = fuse_recall_preserving_loc_refine(
        orig, dist, w_orig=0.25, iou_match=0.25, center_tol_px=18.0, min_dist_conf=0.50, img_size_wh=(512, 512)
    )
    assert len(out) == len(orig)
    assert [d["confidence"] for d in out] == [d["confidence"] for d in orig]
    assert stats["n_refined"] == 1
    assert stats["n_rejected_guard"] == 1
    assert stats["n_unmatched"] == 1
    # Check exact linear blend for orig[0]
    assert np.allclose(out[0]["box"], [11.5, 11.5, 28.5, 38.5], atol=1e-5)
    # Guard-rejected & unmatched keep exact original coords
    assert out[1]["box"] == orig[1]["box"]
    assert out[2]["box"] == orig[2]["box"]


def test_nested_loso_selector_excludes_held_out_scene() -> None:
    seen_devs: list[list[str]] = []

    def _score(prm: dict[str, float], dev_scenes: list[str]) -> dict[str, float]:
        assert "O3" not in dev_scenes and len(dev_scenes) == 5
        seen_devs.append(list(dev_scenes))
        w = prm["w_orig"]
        return {"R25_micro": 0.98 if w <= 0.3 else 0.97, "R50": 0.70 - w * 0.2, "AP50": 0.60 - w * 0.2, "FP25": 0.35}

    res = select_nested_loso_params_aos(
        "O3",
        [{"w_orig": 0.0}, {"w_orig": 0.25}, {"w_orig": 0.50}],
        _score,
        orig_dev_r25_fn=lambda devs: 0.98,
        fp_budget=0.425,
    )
    assert res["feasible"] is True
    assert res["held_out_scene"] == "O3"
    assert "O3" not in res["dev_scenes"].split(",")
    assert res["params"]["w_orig"] == 0.0
    assert len(seen_devs) == 3


def test_stage_11_12f_config_and_artifacts_hygiene() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["stage"] == "11.12F"
    assert cfg["frozen_winner_changed"] is False
    assert cfg["retraining_executed"] is False
    assert cfg["protected_test_accessed"] is False
    assert len(cfg["checkpoints"]["arm3_oof_ckpts_sha256"]) == 6
    assert len(cfg["preserved_workbooks_sha256"]) == 15
    assert cfg["bibliography_counts"] == {"internship": 225, "publication": 237}

    summary_path = DOC_DIR / "stage_11_12f_summary.json"
    if not summary_path.is_file():
        pytest.skip("Stage 11.12F summary not generated yet")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "11.12F"
    assert summary["retraining_executed"] is False
    assert summary["frozen_winner_changed"] is False
    assert summary["protected_test_accessed"] is False
    assert summary["oof_assignment_verified"] is True
    assert summary["next_stages_started"] is False
    assert summary["workbook_out_sheets"] == 138
    assert len(summary["preserved_workbooks_sha256"]) == 15
    assert summary["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert len(summary["figures"]) == 8
    assert summary["compute_overhead"]["shared_overhead_pct"] > 0.0
    assert summary["compute_overhead"]["independent_overhead_pct"] > 0.0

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
