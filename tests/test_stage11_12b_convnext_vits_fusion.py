"""Offline CPU-safe regression tests for Stage 11.12B (ConvNeXt-Tiny + ViT-S Fusion)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from forestpersons.stage11_12b_convnext_vits_fusion import (
    assert_stage11_12b_split_allowed,
    blend_prob_maps_fp32,
    fuse_thermal_pair_frame,
    verify_prob_map_spatial_alignment,
)

S1112B = ROOT / "docs/publication/stage_11_12b"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_split_guard_and_alignment_verification() -> None:
    for ok_sp, ok_sc in [("val600", None), ("calibration100", None), ("TRAIN", "F8"), ("TRAIN", "F10"), ("development200", "F16")]:
        assert_stage11_12b_split_allowed(ok_sp, ok_sc)
    for bad_sp, bad_sc in [("test1376", None), ("protected_test900", None), ("AIResQ", None), ("TRAIN", "F1"), ("TRAIN", "F11"), ("TEST", "O1")]:
        with pytest.raises(PermissionError):
            assert_stage11_12b_split_allowed(bad_sp, bad_sc)

    a = np.zeros((2, 256, 320), dtype=np.float32)
    b = np.zeros((2, 256, 320), dtype=np.float32)
    a[0, 10:30, 10:30] = 0.8
    b[0, 15:35, 10:30] = 0.8
    al = verify_prob_map_spatial_alignment(a, ["k1", "k2"], b, ["k1", "k2"])
    assert al["dtype"] == "float32"
    assert al["exact_key_parity"] is True
    assert 0.0 < al["fg_dice"] < 1.0

    with pytest.raises(ValueError):
        verify_prob_map_spatial_alignment(a, ["k1", "k2"], b, ["k2", "k1"])
    with pytest.raises(TypeError):
        verify_prob_map_spatial_alignment(a.astype(np.float16), ["k1", "k2"], b, ["k1", "k2"])


def test_prob_blend_and_vits_preservation() -> None:
    pv = np.array([[0.90, 0.20, 0.01]], dtype=np.float32)
    pc = np.array([[0.50, 0.80, 0.90]], dtype=np.float32)
    bw = blend_prob_maps_fp32(pv, pc, mode="weighted", w_vits=0.60)
    assert bw.dtype == np.float32
    assert np.allclose(bw, np.array([[0.74, 0.44, 0.366]], dtype=np.float32), atol=1e-5)
    bs = blend_prob_maps_fp32(pv, pc, mode="selective_low_conf", w_vits=0.60)
    assert abs(float(bs[0, 0]) - 0.90) < 1e-6  # peak preserved
    assert abs(float(bs[0, 1]) - 0.44) < 1e-6  # uncertain blended
    assert abs(float(bs[0, 2]) - 0.01) < 1e-6  # strong background preserved

    v_dets = [{"box": [10, 10, 30, 30], "confidence": 0.996}, {"box": [100, 100, 120, 120], "confidence": 0.95}]
    c_dets = [{"box": [102, 101, 122, 121], "confidence": 0.98}, {"box": [200, 200, 220, 220], "confidence": 0.995}]
    # Exp 4 preserves unmatched ViT-S and rescues high-conf unmatched ConvNeXt
    r4 = fuse_thermal_pair_frame(v_dets, c_dets, method="vits_primary_rescue", rescue_floor=0.99, iou_match=0.25)
    assert any(d["source"] == "vits_preserved" and abs(d["confidence"] - 0.996) < 1e-9 for d in r4)
    assert any(d["source"] == "cnx_rescue" for d in r4)
    # Exp 5 keeps ViT-S confidences untouched
    r5 = fuse_thermal_pair_frame(v_dets, c_dets, method="loc_refine", loc_w_vits=0.50, iou_match=0.25)
    assert sorted(round(d["confidence"], 4) for d in r5) == [0.95, 0.996]
    # Exp 10 CTRL drops unmatched ViT-S
    r10 = fuse_thermal_pair_frame(v_dets, c_dets, method="agree_only_ctrl", iou_match=0.25)
    assert len(r10) == 1


def test_stage_11_12b_artifacts_hygiene_and_preservation() -> None:
    sp = S1112B / "stage_11_12b_summary.json"
    if not sp.is_file():
        pytest.skip("Stage 11.12B outputs not generated yet")
    for p in list(S1112B.glob("*.csv")) + list(S1112B.glob("*.json")):
        raw = p.read_bytes()
        assert b"\r\n" not in raw, p.name
        assert "/Users/" not in raw.decode("utf-8"), p.name
    for ext in ("*.png", "*.xlsx", "*.npz", "*.pt"):
        assert not list(S1112B.glob(ext)), ext

    s = json.loads(sp.read_text(encoding="utf-8"))
    assert s["stage"] == "11.12B"
    assert s["frozen_winner_changed"] is False
    assert s["protected_test_accessed"] is False
    assert s["airesq_zip_reopened"] is False
    assert s["next_stages_started"] is False
    assert len(s["preserved_workbooks_sha256"]) == 11
    assert s["workbook_out_sheets"] == 102
    assert s["bibliography_counts"] == {"internship": 225, "publication": 237}

    rep = ROOT / "docs/publication/stage_11_12b_convnext_vits_fusion_report.md"
    assert rep.is_file()
    assert "/Users/" not in rep.read_text(encoding="utf-8")
