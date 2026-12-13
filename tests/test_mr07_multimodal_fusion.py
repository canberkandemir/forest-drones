"""Unit tests for MR-07 Multi-Modal RGB-Thermal Fusion module."""

from __future__ import annotations

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationGroundTruth
from forestpersons.mr07_multimodal_fusion import (
    analyze_modality_complementarity,
    assert_mr07_split_allowed,
    build_mr28_candidate_pipeline_rows,
    compute_ece_and_brier,
    compute_observable_image_cues,
    fit_modality_score_calibrator,
    fuse_multimodal_frame,
    paired_scene_bootstrap_ci,
    perturb_detections_shift,
    select_atomic_threshold_at_fp_budget,
    transform_box_corners_homography,
)
from forestpersons.mr27a_aos_dataset_audit import aos_rectified_pinhole_intrinsics


def test_mr07_blocks_protected_test_splits() -> None:
    assert_mr07_split_allowed("TRAIN", "O1")
    assert_mr07_split_allowed("VALID", "O6")
    for split, sc in [("TEST", "F0"), ("TEST", "F11"), ("test1376", None), ("test900", None), ("TRAIN", "F5")]:
        with pytest.raises(ValueError):
            assert_mr07_split_allowed(split, sc)


def test_box_corner_homography_roundtrip_and_shift() -> None:
    K = aos_rectified_pinhole_intrinsics(512, 512, 0.95)
    th = np.radians(0.89)
    R = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
    H = K @ R @ np.linalg.inv(K)
    box = [200.0, 220.0, 240.0, 270.0]
    fwd = transform_box_corners_homography(box, H)
    assert fwd is not None
    back = transform_box_corners_homography(fwd, np.linalg.inv(H))
    assert back is not None
    # Enclosing AABB of rotated box slightly expands then stays tight around original center
    assert abs(0.5 * (back[0] + back[2]) - 220.0) < 0.2
    assert abs(0.5 * (back[1] + back[3]) - 245.0) < 0.2

    shifted = perturb_detections_shift([{"box": box, "confidence": 0.9}], 4.0, -2.0)
    assert shifted[0]["box"] == [204.0, 218.0, 244.0, 268.0]


def test_score_calibration_and_atomic_threshold_selection() -> None:
    gts = {
        "img1": [EvaluationGroundTruth("img1", 1, [100.0, 100.0, 140.0, 140.0])],
        "img2": [EvaluationGroundTruth("img2", 2, [200.0, 200.0, 240.0, 240.0])],
        "img3": [],
    }
    preds = {
        "img1": [
            {"box": [101.0, 101.0, 139.0, 139.0], "confidence": 0.90},
            {"box": [10.0, 10.0, 40.0, 40.0], "confidence": 0.30},
        ],
        "img2": [
            {"box": [202.0, 202.0, 238.0, 238.0], "confidence": 0.85},
            {"box": [300.0, 300.0, 340.0, 340.0], "confidence": 0.25},
        ],
        "img3": [
            {"box": [50.0, 50.0, 80.0, 80.0], "confidence": 0.40},
            {"box": [150.0, 150.0, 180.0, 180.0], "confidence": 0.20},
        ],
    }
    cal = fit_modality_score_calibrator(preds, gts, ["img1", "img2", "img3"])
    assert cal.n_samples == 6
    assert cal.transform(0.90) > cal.transform(0.30)
    ece, brier = compute_ece_and_brier([0.9, 0.1], [1, 0])
    assert ece <= 0.11 and brier <= 0.02

    sel = select_atomic_threshold_at_fp_budget(preds, gts, ["img1", "img2", "img3"], fp_budget=0.425, iou_threshold=0.25)
    assert sel["feasible"] is True
    assert sel["cal_recall"] == 1.0
    assert sel["cal_fp_per_img"] <= 0.425


def test_all_fusion_methods_and_complementarity_analysis() -> None:
    th_dets = [
        {"box": [100.0, 100.0, 140.0, 140.0], "confidence": 0.85},  # shared with RGB
        {"box": [220.0, 220.0, 260.0, 260.0], "confidence": 0.80},  # thermal-only
    ]
    rgb_dets = [
        {"box": [103.0, 101.0, 142.0, 141.0], "confidence": 0.70},  # shared with thermal
        {"box": [320.0, 320.0, 360.0, 360.0], "confidence": 0.75},  # rgb-only rescue
    ]
    cues = compute_observable_image_cues(np.full((64, 64, 3), 0.5, dtype=np.float32), np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64))
    methods = [
        "B_union_nms",
        "C_agree_iou_strict",
        "C_agree_ctr_strict",
        "D_max",
        "D_mean",
        "D_weighted_th_primary",
        "D_weighted_rgb_primary",
        "D_prob_noisy_or",
        "E_wbf_conf",
        "E_wbf_loc_rel",
        "E_wbf_align_tol",
        "F_th_primary_rgb_rescue",
        "F_th_primary_rgb_veto",
        "G_deployable_adaptive",
    ]
    for m in methods:
        fused = fuse_multimodal_frame(th_dets, rgb_dets, m, image_cues=cues)
        assert len(fused) >= 1
        assert all(0.0 <= d["confidence"] <= 1.0 for d in fused)

    # Strict agreement keeps only matched target; thermal-primary rescue recovers all 3
    assert len(fuse_multimodal_frame(th_dets, rgb_dets, "C_agree_iou_strict")) == 1
    fused_f = fuse_multimodal_frame(th_dets, rgb_dets, "F_th_primary_rgb_rescue", rgb_rescue_floor=0.50)
    assert len(fused_f) == 3

    gts = {
        "img1": [
            EvaluationGroundTruth("img1", 1, [100.0, 100.0, 140.0, 140.0]),
            EvaluationGroundTruth("img1", 2, [220.0, 220.0, 260.0, 260.0]),
            EvaluationGroundTruth("img1", 3, [320.0, 320.0, 360.0, 360.0]),
        ]
    }
    comp = analyze_modality_complementarity({"img1": rgb_dets}, {"img1": th_dets}, {"img1": fused_f}, gts, ["img1"])
    assert comp["detected_both"] == 1
    assert comp["detected_thermal_only"] == 1
    assert comp["detected_rgb_only"] == 1
    assert comp["thermal_misses_rescued_by_rgb_in_fusion"] == 1
    assert comp["unimodal_tp_lost_after_fusion"] == 0

    ci = paired_scene_bootstrap_ci({"O1": 0.05, "O2": 0.03, "O3": 0.04})
    assert ci["ci_lo"] > 0.0 and ci["n_scenes"] == 3
    assert len(build_mr28_candidate_pipeline_rows()) == 3
