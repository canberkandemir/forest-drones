"""Offline CPU-safe regression tests for Stage 11.8 (Boundary & Occlusion Analysis)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from forestpersons.mr29_multiview_multimodal_simulation import generate_paired_rgb_thermal_scene
from forestpersons.segmentation.boundary_occlusion import (
    compute_boundary_f1_and_hd95,
    compute_boundary_iou,
    compute_component_compactness_and_fill,
    compute_mask_iou_and_dice,
    decompose_empty_forest_clutter,
    decompose_ir_detection_errors,
    extract_binary_boundary,
    render_synthetic_silhouette_benchmark,
)

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_8"
CONFIG_PATH = ROOT / "configs/publication/stage_11_8_boundary_occlusion.json"


def test_stage_11_8_config_and_spec_hygiene() -> None:
    for p in (CONFIG_PATH, ROOT / "docs/publication/stage_11_8_spec_freeze.md"):
        assert p.is_file(), p.name
        assert "/Users/" not in p.read_text(encoding="utf-8"), p.name

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["stage"] == "11.8"
    assert cfg["retraining_executed"] is False
    assert cfg["otsu_used_as_boundary_gt"] is False
    assert len(cfg["models"]) == 9


def test_boundary_metrics_exact_properties() -> None:
    gt = np.zeros((40, 40), dtype=bool)
    gt[10:30, 15:25] = True

    # Identical masks -> perfect scores
    assert compute_boundary_iou(gt, gt, width_px=2) == pytest.approx(1.0, abs=1e-6)
    iou, dice = compute_mask_iou_and_dice(gt, gt)
    assert iou == pytest.approx(1.0) and dice == pytest.approx(1.0)
    bf1, hd95 = compute_boundary_f1_and_hd95(gt, gt, tolerance_px=2.0)
    assert bf1 == pytest.approx(1.0) and hd95 == pytest.approx(0.0)

    # Empty vs non-empty -> 0.0 and None HD95
    empty = np.zeros_like(gt)
    assert compute_boundary_iou(empty, gt) == 0.0
    assert compute_boundary_iou(empty, empty) == 1.0
    bf1_e, hd_e = compute_boundary_f1_and_hd95(empty, gt)
    assert bf1_e == 0.0 and hd_e is None

    # Shifted mask lowers Boundary IoU sharply
    shifted = np.roll(gt, shift=4, axis=1)
    assert compute_boundary_iou(shifted, gt, width_px=2) < 0.25

    # Articulated cross shape vs solid bounding box: lower box_fill_ratio & Boundary IoU < 1
    cross = np.zeros((40, 40), dtype=bool)
    cross[10:30, 18:22] = True
    cross[16:20, 12:28] = True
    box_pred = np.zeros_like(cross)
    box_pred[10:30, 12:28] = True
    cf_cross = compute_component_compactness_and_fill(cross)
    cf_box = compute_component_compactness_and_fill(box_pred)
    assert cf_cross["box_fill_ratio"] < 0.50
    assert cf_box["box_fill_ratio"] == pytest.approx(1.0)
    assert compute_boundary_iou(box_pred, cross, width_px=2) < 0.50

    # Tiny 1-px mask preserves non-empty boundary
    tiny = np.zeros((10, 10), dtype=bool)
    tiny[5, 5] = True
    assert int(extract_binary_boundary(tiny, width_px=2).sum()) == 1


def test_error_decomposition_and_empty_clutter_taxonomy() -> None:
    gray = np.linspace(0.1, 0.3, 64 * 64, dtype=np.float32).reshape(64, 64)
    gray[45:60, 45:60] = 0.98  # bright warm glare patch (> q90)

    gts = [(10, 10, 20, 30), (22, 10, 32, 30)]
    preds = [
        ((10, 10, 20, 30), 0.995),  # TP on GT 0
        ((11, 11, 19, 25), 0.993),  # duplicate fragment on GT 0
        ((24, 15, 36, 36), 0.992),  # loc error on GT 1 (0.10 <= IoU < 0.50)
        ((46, 46, 58, 58), 0.991),  # warm glare FP
        ((2, 48, 12, 58), 0.991),   # cool canopy clutter FP
        ((8, 8, 34, 32), 0.994),    # merged comp overlapping BOTH GTs
    ]
    d = decompose_ir_detection_errors(gts, preds, gray, score_thr=0.99, iou_match=0.50)
    assert d["tp"] == 1
    assert d["fn"] == 1
    assert d["merged_comp"] >= 1
    assert d["fragmented_gt"] == 2
    assert d["warm_glare_fp"] == 1
    assert d["cool_canopy_clutter_fp"] == 1
    assert d["fp"] == d["loc_error_iou10_50"] + d["duplicate_fragment"] + d["warm_glare_fp"] + d["cool_canopy_clutter_fp"]

    pm = np.zeros((64, 64), dtype=np.float32)
    pm[46:56, 46:56] = 0.8  # 100 px warm hotspot
    pm[2:12, 2:12] = 0.6    # 100 px cool canopy
    pm[20:24, 20:24] = 0.7  # 16 px (< 64 ignored)
    cl = decompose_empty_forest_clutter(pm, gray, mask_thr=0.30, min_area=64)
    assert cl["warm_hotspot_comps"] == 1.0
    assert cl["cool_canopy_comps"] == 1.0
    assert cl["total_comps"] == 2.0
    assert 0.0 < cl["uncertain_rim_frac"] < 0.1


def test_render_synthetic_silhouette_benchmark_small() -> None:
    paired = generate_paired_rgb_thermal_scene(
        scene_id="unit_test_s118", seed=123, target_occ_nominal=0.60,
        num_views=4, num_persons=2, img_w=128, img_h=128,
    )
    out = render_synthetic_silhouette_benchmark(paired)
    assert len(out["th_views_u8"]) == 4
    assert len(out["ref_amodal_masks"]) == 2
    for tid, am in out["ref_amodal_masks"].items():
        vis = out["ref_visible_masks"][tid]
        assert am.shape == (128, 128) and vis.shape == (128, 128)
        assert not np.any(vis & (~am))
        assert 0.0 <= out["ref_blocked_ray_frac"][tid] <= 1.0


def test_stage_11_8_exports_report_and_preservation() -> None:
    summary = json.loads((STAGE_DIR / "stage_11_8_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "11.8"
    assert summary["status"] == "completed_awaiting_approval"
    assert summary["retraining_executed"] is False
    assert summary["otsu_used_as_boundary_gt"] is False
    assert summary["protected_ir_test_accessed"] is False
    assert summary["protected_aos_test_accessed"] is False
    assert summary["stage_11_9_executed"] is False
    assert summary["preserved_116sheet_workbook_sha256"].startswith("0d78e120")
    assert summary["preserved_stage11_2_workbook_sha256"].startswith("8d1543c8")
    assert summary["preserved_stage11_3_workbook_sha256"].startswith("e1de0e68")
    assert summary["preserved_stage11_4_workbook_sha256"].startswith("a23421c9")
    assert summary["preserved_stage11_5_workbook_sha256"].startswith("2bc6cadc")
    assert summary["preserved_stage11_6_workbook_sha256"].startswith("e161d9c8")
    assert summary["preserved_stage11_7_workbook_sha256"].startswith("8616a8e1")
    assert summary["cumulative_workbook_sheets"] == 71

    expected_csvs = [
        "checkpoint_inventory.csv",
        "tier1_real_mask_audit.csv",
        "synthetic_occ_curves.csv",
        "synthetic_blocked_ray_bins.csv",
        "synthetic_contrast_failure_sep.csv",
        "synthetic_boundary_summary.csv",
        "ir_val600_proxy_diagnostics.csv",
        "ir_val600_visibility_stratified.csv",
        "aos_min_area_sensitivity.csv",
        "aos_per_scene_empty_taxonomy.csv",
        "paired_bootstrap_ci.csv",
    ]
    for name in expected_csvs:
        p = STAGE_DIR / name
        assert p.is_file(), name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {name}"
        assert "/Users/" not in raw.decode("utf-8"), name
        with p.open(encoding="utf-8", newline="") as f:
            assert len(list(csv.DictReader(f))) >= 1, name

    report = ROOT / "docs/publication/stage_11_8_boundary_occlusion_report.md"
    assert report.is_file()
    rtext = report.read_text(encoding="utf-8")
    assert "/Users/" not in rtext
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", rtext):
        target = match.group(1).split("#")[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        assert (report.parent / target).resolve().exists(), target

    for ext in ("*.pdf", "*.zip", "*.pt", "*.pth", "*.npz", "*.xlsx", "*.png"):
        assert not list(STAGE_DIR.rglob(ext))
