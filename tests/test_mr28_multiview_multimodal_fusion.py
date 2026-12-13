"""Unit tests for MR-28 Simultaneous Multi-View and Multi-Modal RGB-Thermal Fusion."""

from __future__ import annotations

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationGroundTruth
from forestpersons.mr25_multiview_fusion import ProjectedDetection
from forestpersons.mr27a_aos_dataset_audit import aos_rectified_pinhole_intrinsics
from forestpersons.mr28_multiview_multimodal_fusion import (
    analyze_mr28_complementarity,
    assert_mr28_split_allowed,
    fuse_mv_thermal_with_rgb_branch,
    run_pipeline3_joint_mv_mm,
    select_viewpoint_subset,
)


def test_mr28_blocks_protected_test_splits() -> None:
    assert_mr28_split_allowed("TRAIN", "O1")
    assert_mr28_split_allowed("VALID", "O6")
    for split, sc in [("TEST", "F0"), ("TEST", "F9"), ("test1376", None), ("test900", None), ("TRAIN", "F3")]:
        with pytest.raises(ValueError):
            assert_mr28_split_allowed(split, sc)


def test_viewpoint_selection_policies_preserve_ref_and_diversity() -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    Ms = []
    for idx, a in enumerate(angles):
        r = 0.0 if idx == 0 else (2.5 if idx % 2 == 0 else 5.0)
        C = np.array([r * np.cos(a), r * np.sin(a), 0.0])
        M = np.zeros((3, 4), dtype=np.float64)
        M[:, :3] = np.eye(3)
        M[:, 3] = -C
        Ms.append(M)
    Ms_arr = np.stack(Ms, axis=0)
    vids = list(range(100, 116))
    for pol in ("random", "baseline_diverse", "D_geom_coverage"):
        for k in (1, 2, 4, 8, 12, 16):
            sub_v, sub_M = select_viewpoint_subset(vids, Ms_arr, ref_idx=100, k=k, policy=pol)
            assert len(sub_v) == k and sub_M.shape == (k, 3, 4)
            assert 100 in sub_v


def test_pipeline2_thermal_preserving_loc_refine_and_rescue() -> None:
    th_mv = [
        {"box": [105.0, 105.0, 130.0, 130.0], "confidence": 0.996},  # tight thermal core
        {"box": [220.0, 220.0, 250.0, 250.0], "confidence": 0.992},  # unmatched thermal
    ]
    rgb_b = [
        {"box": [100.0, 100.0, 140.0, 140.0], "confidence": 0.72},  # full-body RGB box
        {"box": [320.0, 320.0, 355.0, 355.0], "confidence": 0.80},  # unmatched RGB rescue
    ]
    loc_only = fuse_mv_thermal_with_rgb_branch(th_mv, rgb_b, "th_conf_unchanged_rgb_loc_refine", loc_w_th=0.50)
    assert len(loc_only) == 2
    # Exact MR-25 thermal confidences strictly unchanged!
    assert [d["confidence"] for d in loc_only] == [0.996, 0.992]
    # Matched tight thermal box expanded toward full-body RGB box
    assert loc_only[0]["box"] == [102.5, 102.5, 135.0, 135.0]

    loc_plus_resc = fuse_mv_thermal_with_rgb_branch(th_mv, rgb_b, "rgb_loc_refine_plus_rescue", rgb_rescue_floor=0.55)
    assert len(loc_plus_resc) == 3

    gts = {
        "vp1": [
            EvaluationGroundTruth("vp1", 1, [100.0, 100.0, 140.0, 140.0]),
            EvaluationGroundTruth("vp1", 2, [220.0, 220.0, 250.0, 250.0]),
            EvaluationGroundTruth("vp1", 3, [320.0, 320.0, 355.0, 355.0]),
        ]
    }
    comp = analyze_mr28_complementarity(
        single_th_op={"vp1": [th_mv[0]]},
        mv_th_mr25_op={"vp1": th_mv},
        rgb_branch_op={"vp1": rgb_b},
        single_mm_op={"vp1": [th_mv[0]]},
        mv_mm_op={"vp1": loc_plus_resc},
        gts_by_img=gts,
        image_ids=["vp1"],
    )
    assert comp["recovered_by_mv_over_single_th"] == 1
    assert comp["additional_persons_recovered_over_mr25"] == 1
    assert comp["mr25_tps_lost_after_adding_rgb"] == 0
    assert comp["boxes_improved_gt_0p02"] == 1
    assert comp["crossed_iou25_into_iou50"] == 1


def test_pipeline3_joint_mv_mm_no_colocated_double_counting() -> None:
    # 2 physical cameras at distinct positions; a single co-located (thermal + rgb) at view 0
    # with low thermal confidence (< rescue_thr) must NOT count as 2 distinct physical views!
    M0 = np.hstack([np.eye(3), np.zeros((3, 1))])
    M1 = np.hstack([np.eye(3), np.array([[-3.0], [0.0], [0.0]])])
    Ms = np.stack([M0, M1], axis=0)

    th_proj = [
        ProjectedDetection(box_ref=[100.0, 100.0, 130.0, 130.0], confidence=0.70, view_index=0, is_ref_view=True, baseline_dist=0.0, parallax_sigma_px=0.0, fov_weight=1.0, src_box=[100.0, 100.0, 130.0, 130.0], projection_mode="center_scale"),
    ]
    rgb_proj = [
        ProjectedDetection(box_ref=[98.0, 98.0, 134.0, 134.0], confidence=0.75, view_index=0, is_ref_view=True, baseline_dist=0.0, parallax_sigma_px=0.0, fov_weight=1.0, src_box=[98.0, 98.0, 134.0, 134.0], projection_mode="center_scale"),
    ]
    # Because both come from view_index=0, unique thermal views=1 < 2 -> suppressed (no double-counting!)
    res_single_pos = run_pipeline3_joint_mv_mm(
        th_proj, rgb_proj, view_indices=[0, 1], extrinsics_m3x4=Ms, ref_index=0, image_id="vp0", min_distinct_views=2, thermal_rescue_conf=0.995
    )
    assert len(res_single_pos) == 0

    # Adding a second physical camera view_index=1 passes distinct-view consensus and refines box with RGB
    th_proj.append(
        ProjectedDetection(box_ref=[102.0, 100.0, 132.0, 130.0], confidence=0.72, view_index=1, is_ref_view=False, baseline_dist=3.0, parallax_sigma_px=0.5, fov_weight=1.0, src_box=[102.0, 100.0, 132.0, 130.0], projection_mode="center_scale")
    )
    res_two_pos = run_pipeline3_joint_mv_mm(
        th_proj, rgb_proj, view_indices=[0, 1], extrinsics_m3x4=Ms, ref_index=0, image_id="vp0", min_distinct_views=2, thermal_rescue_conf=0.995
    )
    assert len(res_two_pos) == 1
    assert res_two_pos[0].confidence > 0.70
