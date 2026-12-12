"""Focused regression tests for MR-26 Small-Target Adaptive Post-Processing and Inference HPO."""

from __future__ import annotations

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationGroundTruth
from forestpersons.mr20b_tracking import make_1d_camera_array_rig
from forestpersons.mr26_adaptive_postproc import (
    assert_mr26_split_allowed,
    decompose_small_target_failures,
    extract_components_with_stats,
    filter_candidates_to_predictions,
    gt_size_buckets,
    run_multiview_small_component_rescue,
    run_temporal_small_component_rescue,
)


def _make_prob_map_with_blobs(h: int = 256, w: int = 320) -> np.ndarray:
    probs = np.full((h, w), 0.02, dtype=np.float32)
    # 1. Large high-conf target (10x10 = 100 px, prob=0.98)
    probs[40:50, 50:60] = 0.98
    # 2. Tiny high-conf target (3x4 = 12 px, prob=0.97) — rejected by min_area=64!
    probs[120:123, 150:154] = 0.97
    # 3. Tiny low-conf clutter speck (3x3 = 9 px, prob=0.60)
    probs[200:203, 250:253] = 0.60
    # 4. Elongated high-conf artifact streak (2x18 = 36 px, aspect=9.0, prob=0.95)
    probs[180:182, 80:98] = 0.95
    return probs


def test_split_isolation_guard_blocks_protected_test_partitions() -> None:
    for ok in ("calibration100", "val600", "calibration200", "development200", "aos_train_valid", "syn_cal", "syn_eval"):
        assert_mr26_split_allowed(ok)
    for bad in ("test1376", "protected_test900", "test", "airesq", "aos_test", "F0", "f7"):
        with pytest.raises(ValueError):
            assert_mr26_split_allowed(bad)


def test_single_pass_extraction_and_adaptive_filters_A_through_E() -> None:
    probs = _make_prob_map_with_blobs()
    cands = extract_components_with_stats(probs, image_id="img1", source_size=(640, 512), mask_threshold=0.50)
    assert len(cands) == 4

    # Method A (min_area=64): retains ONLY the 100-px large target (misses the 12-px tiny high-conf target!)
    p_a = filter_candidates_to_predictions(cands, method="A_fixed_baseline", score_aggregation="mean", min_area=64, score_threshold=0.90)
    assert len(p_a) == 1

    # Method B (min_area=8, thr=0.90): recovers tiny high-conf target AND also lets through elongated streak
    p_b = filter_candidates_to_predictions(cands, method="B_fixed_area", score_aggregation="mean", min_area=8, score_threshold=0.90)
    assert len(p_b) == 3

    # Method C (resolution-normalized): scaling consistency across native sizes
    cands_small_nat = extract_components_with_stats(probs, image_id="img2", source_size=(320, 256), mask_threshold=0.50)
    p_c = filter_candidates_to_predictions(cands_small_nat, method="C_res_normalized", score_aggregation="mean", min_area_frac=12.0 / (256.0 * 320.0), score_threshold=0.90)
    assert len(p_c) >= 2

    # Method D (confidence-dependent area): rescues 12-px tiny target (0.97 >= 0.96) while rejecting 9-px low-conf clutter (0.60)
    p_d = filter_candidates_to_predictions(
        cands, method="D_conf_dependent_area", score_aggregation="mean",
        min_area=64, score_threshold=0.90, small_min_area=8, small_score_threshold=0.96,
    )
    assert len(p_d) == 2  # 100-px large + 12-px tiny high-conf (rejects 9-px 0.60 AND 36-px 0.95!)

    # Method E (shape + local-contrast aware): keeps 100-px large & 12-px tiny compact blob, rejects 9:1 elongated streak!
    p_e = filter_candidates_to_predictions(
        cands, method="E_shape_contrast_aware", score_aggregation="mean",
        min_area=64, score_threshold=0.90, small_min_area=8, small_score_threshold=0.92,
        min_local_contrast=0.30, max_aspect_ratio=4.5,
    )
    assert len(p_e) == 2


def test_six_stage_small_target_failure_decomposition() -> None:
    probs = np.full((256, 320), 0.01, dtype=np.float32)
    # GT 1: detected (10x10 = 100 px, prob=0.98)
    probs[20:30, 20:30] = 0.98
    # GT 2: missing activation (prob=0.01)
    # GT 3: low mask prob (prob=0.35 < mask_thr=0.50)
    probs[80:90, 80:90] = 0.35
    # GT 4: filtered_by_min_area (3x4 = 12 px < 64, prob=0.98 >= 0.90)
    probs[120:123, 120:124] = 0.98
    # GT 5: filtered_by_score_thr (10x10 = 100 px >= 64, prob=0.70 < 0.90)
    probs[160:170, 160:170] = 0.70

    cands = extract_components_with_stats(probs, image_id=1, source_size=(320, 256), mask_threshold=0.50)
    gts = [
        EvaluationGroundTruth(image_id=1, annotation_id=1, box=[20.0, 20.0, 30.0, 30.0]),
        EvaluationGroundTruth(image_id=1, annotation_id=2, box=[50.0, 50.0, 60.0, 60.0]),
        EvaluationGroundTruth(image_id=1, annotation_id=3, box=[80.0, 80.0, 90.0, 90.0]),
        EvaluationGroundTruth(image_id=1, annotation_id=4, box=[120.0, 120.0, 124.0, 123.0]),
        EvaluationGroundTruth(image_id=1, annotation_id=5, box=[160.0, 160.0, 170.0, 170.0]),
    ]
    res = decompose_small_target_failures(
        gt_by_image={1: gts},
        probs_by_image={1: probs},
        source_size_by_image={1: (320, 256)},
        candidates_by_image={1: cands},
        mask_threshold=0.50,
        min_area=64,
        score_aggregation="mean",
        score_threshold=0.90,
        iou_threshold=0.25,
    )
    a = res["all_gt"]
    assert a["total_gt"] == 5
    assert a["detected"] == 1
    assert a["missing_activation"] == 1
    assert a["low_mask_prob"] == 1
    assert a["filtered_by_min_area"] == 1
    assert a["filtered_by_score_thr"] == 1


def test_multiview_method_f_rescues_corroborated_small_component_and_rejects_solo_speck() -> None:
    K, M_true, _ = make_1d_camera_array_rig(num_cameras=10, spacing_m=1.0, altitude_m=35.0, focal_px=640.0, img_size=512)
    ref_idx = 4
    ground_shift = 640.0 / 35.0
    per_view_cands = {}
    for ci in range(10):
        probs = np.full((256, 320), 0.01, dtype=np.float32)
        dx_nat = -(ci - ref_idx) * ground_shift
        # Corroborated tiny target (3x4 = 12 px) seen in cameras 2, 4, 6
        if ci in (2, 4, 6):
            cx_in = int(round((256.0 + dx_nat) * (320.0 / 512.0)))
            cy_in = int(round(256.0 * (256.0 / 512.0)))
            probs[cy_in - 1 : cy_in + 2, cx_in - 2 : cx_in + 2] = 0.85
        # Single-view random tiny speck ONLY in camera 4 (must NOT be rescued!)
        if ci == 4:
            probs[40:43, 40:43] = 0.88
        per_view_cands[ci] = extract_components_with_stats(probs, image_id=f"c{ci}", source_size=(512, 512), mask_threshold=0.50)

    fused = run_multiview_small_component_rescue(
        per_view_cands, K=K, extrinsics_m3x4=M_true, ref_idx=ref_idx,
        distance_d=35.0, tilt_x_deg=0.0, tilt_y_deg=0.0, image_id="ref",
        score_aggregation="mean", base_min_area=64, rescue_min_area=4,
        base_score_thr=0.90, small_score_floor=0.40, min_distinct_views=2, single_view_rescue_conf=0.92,
    )
    assert len(fused) == 1  # Corroborated tiny target rescued; solo tiny speck rejected!


def test_temporal_method_g_confirms_stationary_small_target_and_drops_one_frame_speck() -> None:
    per_frame_cands = []
    img_ids = [f"f{t}" for t in range(4)]
    for t in range(4):
        probs = np.full((256, 320), 0.01, dtype=np.float32)
        # Persistent stationary tiny target (3x4 = 12 px) across frames 0..3
        probs[100:103, 100:104] = 0.82
        # One-frame noise speck ONLY at t=2 (must NOT confirm!)
        if t == 2:
            probs[200:203, 220:223] = 0.85
        per_frame_cands.append(extract_components_with_stats(probs, image_id=img_ids[t], source_size=(512, 512), mask_threshold=0.50))

    _, obs_by_id = run_temporal_small_component_rescue(
        per_frame_cands, image_ids=img_ids, score_aggregation="mean",
        base_min_area=64, rescue_min_area=4, base_score_thr=0.95, small_score_floor=0.50, min_hits=2, max_age=3,
    )
    # Frame 0: 0 (unconfirmed yet); Frames 1, 2, 3: stationary tiny target confirmed (1 det each, 0 speck!)
    assert len(obs_by_id["f0"]) == 0
    assert len(obs_by_id["f1"]) == 1
    assert len(obs_by_id["f2"]) == 1  # one-frame speck suppressed!
    assert len(obs_by_id["f3"]) == 1


def test_gt_size_buckets_coordinate_consistency() -> None:
    b = gt_size_buckets([10.0, 10.0, 22.0, 22.0], source_w=640, source_h=512, input_w=320, input_h=256)
    assert b["native_group"] == "native_tiny_<16px"
    assert b["input_group"] == "input_small_32_128px2"  # 12x12 native = 6x6 = 36 px^2 at 256x320
    assert b["is_coco_small"] == "yes"
