"""Focused regression tests for MR-26B MR-25 reconciliation, feasibility, and segmentation SAHI."""

from __future__ import annotations

import numpy as np

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.mr20b_tracking import make_1d_camera_array_rig
from forestpersons.mr26_adaptive_postproc import extract_components_with_stats
from forestpersons.mr26b_reconciliation_sahi import (
    compute_tile_grid,
    map_tile_box_to_native,
    measure_tile_boundary_artifact,
    merge_tile_box_detections,
    run_mr25_exact_with_small_rescue,
    scale_min_area_for_grid,
    select_atomic_threshold_with_feasibility,
    stitch_tile_prob_maps,
)


def test_atomic_calibration_flags_infeasible_fold_without_silent_fallback() -> None:
    # Single GT, but top-2 highest-confidence predictions are FPs -> no non-trivial cutoff fits FP<=0.425!
    gt = {1: [EvaluationGroundTruth(1, 1, [100.0, 100.0, 120.0, 120.0])]}
    preds = {
        1: [
            EvaluationPrediction(1, [10.0, 10.0, 20.0, 20.0], 0.99),  # FP
            EvaluationPrediction(1, [40.0, 40.0, 50.0, 50.0], 0.95),  # FP
            EvaluationPrediction(1, [100.0, 100.0, 120.0, 120.0], 0.90),  # TP (below 2 FPs!)
        ]
    }
    res = select_atomic_threshold_with_feasibility(cal_image_ids=[1], gt_by_image=gt, preds_by_image=preds, fp_budget=0.425)
    assert res["feasible_non_trivial"] is False
    assert res["threshold"] > 0.99  # abstains cleanly instead of falling back to 0.90!
    assert res["cal_fp_img"] == 0.0

    # When TP is ranked highest -> feasible_non_trivial=True with exact atomic threshold 0.9912
    preds_ok = {
        1: [
            EvaluationPrediction(1, [100.0, 100.0, 120.0, 120.0], 0.9912),
            EvaluationPrediction(1, [10.0, 10.0, 20.0, 20.0], 0.9850),
        ]
    }
    res_ok = select_atomic_threshold_with_feasibility(cal_image_ids=[1], gt_by_image=gt, preds_by_image=preds_ok, fp_budget=0.425)
    assert res_ok["feasible_non_trivial"] is True
    assert abs(res_ok["threshold"] - 0.9912) < 1e-6
    assert res_ok["cal_recall"] == 1.0 and res_ok["cal_fp_img"] == 0.0


def test_mr25_exact_vs_small_component_rescue_arms_A_to_E() -> None:
    K, M_true, _ = make_1d_camera_array_rig(num_cameras=10, spacing_m=1.0, altitude_m=35.0, focal_px=640.0, img_size=512)
    ref_idx = 4
    ground_shift = 640.0 / 35.0
    per_view_cands = {}
    for ci in range(10):
        probs = np.full((256, 320), 0.01, dtype=np.float32)
        dx_nat = -(ci - ref_idx) * ground_shift
        # Corroborated small 20-px target seen in cameras 2, 4, 6 (below base_min_area=64!)
        if ci in (2, 4, 6):
            cx_in = int(round((256.0 + dx_nat) * (320.0 / 512.0)))
            cy_in = int(round(256.0 * (256.0 / 512.0)))
            probs[cy_in - 2 : cy_in + 2, cx_in - 2 : cx_in + 3] = 0.96  # 4x5 = 20 px
        # Solo tiny 20-px speck ONLY in camera 4 (score 0.999) — must be rejected by Arm C!
        if ci == 4:
            probs[30:34, 30:35] = 0.999
        per_view_cands[ci] = extract_components_with_stats(probs, image_id=f"c{ci}", source_size=(512, 512), mask_threshold=0.30)

    out_a = run_mr25_exact_with_small_rescue(
        per_view_cands, K=K, extrinsics_m3x4=M_true, ref_idx=ref_idx,
        distance_d=35.0, tilt_x_deg=0.0, tilt_y_deg=0.0, image_id="ref",
        model_key="dino_unet_pseudo_mask", arm="A_exact_mr25",
    )
    out_c = run_mr25_exact_with_small_rescue(
        per_view_cands, K=K, extrinsics_m3x4=M_true, ref_idx=ref_idx,
        distance_d=35.0, tilt_x_deg=0.0, tilt_y_deg=0.0, image_id="ref",
        model_key="dino_unet_pseudo_mask", arm="C_mr25_plus_ma16",
    )
    out_e = run_mr25_exact_with_small_rescue(
        per_view_cands, K=K, extrinsics_m3x4=M_true, ref_idx=ref_idx,
        distance_d=35.0, tilt_x_deg=0.0, tilt_y_deg=0.0, image_id="ref",
        model_key="dino_unet_pseudo_mask", arm="E_mr25_plus_conf_dep",
    )
    assert len(out_a) == 0  # Arm A (min_area=64) misses 20-px target
    assert len(out_c) == 1  # Arm C rescues corroborated 20-px target and rejects solo 0.999 speck!
    assert len(out_e) == 2  # Arm E also allows solo high-conf >=16px rescue


def test_tile_grid_aspect_preservation_and_coordinate_roundtrip() -> None:
    tiles = compute_tile_grid(640, 512, rows=2, cols=2, overlap_frac=0.20)
    assert len(tiles) == 4
    # Full coverage of (640, 512)
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == 640
    assert min(t[1] for t in tiles) == 0 and max(t[3] for t in tiles) == 512
    # Exact aspect preservation (5:4)
    for x1, y1, x2, y2 in tiles:
        ar = (x2 - x1) / float(y2 - y1)
        assert abs(ar - 640.0 / 512.0) < 0.02

    # Coordinate roundtrip for center of bottom-right tile
    br = tiles[-1]
    mapped = map_tile_box_to_native([0.0, 0.0, 320.0, 256.0], br, tile_input_w=320, tile_input_h=256)
    assert mapped == [float(br[0]), float(br[1]), float(br[2]), float(br[3])]


def test_hann_prob_stitching_suppresses_seam_artifact_and_wbf_merges_duplicates() -> None:
    tiles = compute_tile_grid(640, 512, rows=2, cols=2, overlap_frac=0.20)
    # Create tiles with a bright target straddling the overlap seam + mild background level offset
    t_probs = []
    for idx, (x1, y1, x2, y2) in enumerate(tiles):
        bg = 0.05 if idx % 2 == 0 else 0.15
        tp = np.full((256, 320), bg, dtype=np.float32)
        t_probs.append(tp)

    st_hann = stitch_tile_prob_maps(t_probs, tiles, canvas_w=640, canvas_h=512, blend_mode="hann")
    st_mean = stitch_tile_prob_maps(t_probs, tiles, canvas_w=640, canvas_h=512, blend_mode="mean")
    art_hann = measure_tile_boundary_artifact(st_hann, tiles)
    art_mean = measure_tile_boundary_artifact(st_mean, tiles)
    assert st_hann.shape == (512, 640)
    assert art_hann["seam_grad"] < art_mean["seam_grad"]  # Hann feathering smooths seam step!

    # Resolution-normalized area scaling
    assert scale_min_area_for_grid(64, grid_h=512, grid_w=640) == 256
    assert scale_min_area_for_grid(16, grid_h=384, grid_w=480) == 36

    # Box-level WBF merge deduplicates overlapping tile detections while preserving distinct ones
    d1 = [EvaluationPrediction("img", [300.0, 200.0, 320.0, 230.0], 0.90)]
    d2 = [EvaluationPrediction("img", [302.0, 201.0, 322.0, 231.0], 0.95), EvaluationPrediction("img", [50.0, 50.0, 70.0, 80.0], 0.85)]
    merged = merge_tile_box_detections([d1, d2], image_id="img", iou_threshold=0.45, mode="wbf")
    assert len(merged) == 2
    assert merged[0].confidence == 0.95
