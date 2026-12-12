"""Regression tests for MR-27A Comprehensive Official AOS Dataset Audit."""

from __future__ import annotations

import math

import numpy as np
import pytest

from forestpersons.mr27a_aos_dataset_audit import (
    aos_rectified_pinhole_intrinsics,
    assert_mr27a_split_allowed,
    build_candidate_experiment_plan_rows,
    build_existing_dataset_overlap_rows,
    build_geometry_depth_visibility_audit_rows,
    build_official_aos_dataset_audit_rows,
    compute_cross_modal_rig_homography,
    measure_edge_phase_shift_px,
    warp_rgb_to_thermal_frame,
)


def test_split_isolation_guard_blocks_protected_test() -> None:
    for bad in ("test", "TEST", "test1376", "test900", "aos_test", "forestbelongings_test"):
        with pytest.raises(ValueError):
            assert_mr27a_split_allowed(bad)
    with pytest.raises(ValueError):
        assert_mr27a_split_allowed("TRAIN", scene="F0")
    assert_mr27a_split_allowed("TRAIN", scene="O1")
    assert_mr27a_split_allowed("VALID", scene="O6")


def test_cross_modal_rigid_rig_homography_and_warp_recovery() -> None:
    K = aos_rectified_pinhole_intrinsics(128, 128, f_factor=0.95)
    assert math.isclose(K[0, 0], 128.0 / 0.95, rel_tol=1e-6)

    # Known 2-degree yaw rotation between RGB and Thermal with coincident camera centers
    ang = math.radians(2.0)
    Rz = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    m_th = np.hstack([np.eye(3), np.array([[1.0], [-0.5], [2.0]])])
    # Coincident camera center C = -R^T t => t_rgb = -R_rgb C_th = Rz @ t_th
    m_rgb = np.hstack([Rz, Rz @ m_th[:, 3:4]])

    H, base_m, rot_deg = compute_cross_modal_rig_homography(m_rgb, m_th, K)
    assert base_m < 1e-9
    assert math.isclose(rot_deg, 2.0, abs_tol=1e-4)

    # Synthetic textured image warped by 2 deg then unwarped by warp_rgb_to_thermal_frame must align cleanly
    yy, xx = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
    th_img = (((xx - 64) ** 2 + (yy - 64) ** 2) < 24 ** 2).astype(np.float32)
    th_img[30:55, 70:95] = 1.0
    rgb_img = np.stack([th_img, th_img * 0.8, th_img * 0.5], axis=2)
    # Create rotated RGB view by warping th -> rgb (using inverse direction)
    rgb_rot, _, _, _ = warp_rgb_to_thermal_frame(rgb_img, m_th, m_rgb, K)
    # Now warp rgb_rot back into thermal frame using exact rigid-rig homography
    rgb_aligned, valid, b2, r2 = warp_rgb_to_thermal_frame(rgb_rot, m_rgb, m_th, K)
    assert b2 < 1e-9 and math.isclose(r2, 2.0, abs_tol=1e-4)
    _, _, shift_after = measure_edge_phase_shift_px(rgb_aligned, th_img)
    assert shift_after <= 1.5
    assert float(np.mean(valid)) > 0.90


def test_official_audit_tables_cover_all_13_datasets_and_plans() -> None:
    ds_rows = build_official_aos_dataset_audit_rows()
    assert len(ds_rows) == 13
    nums = [r["dataset_num"] for r in ds_rows]
    assert nums == list(range(1, 14))
    # Verify primary MR-07 & MR-28 datasets are explicitly identified
    by_id = {r["dataset_id"]: r for r in ds_rows}
    assert by_id["aos_person_classification_4024677"]["supports_mr28_mv_mm_fusion"].startswith("YES_PRIMARY")
    assert by_id["aos_rgb_thermal_integral_6382373"]["supports_mr07_rgbt_fusion"].startswith("YES_PRIMARY")
    assert by_id["aos_reciprocal_visibility"]["access_status"] == "broken_duplicate_link_no_separate_zenodo"

    assert len(build_geometry_depth_visibility_audit_rows()) == 7
    assert len(build_existing_dataset_overlap_rows()) == 13
    plans = build_candidate_experiment_plan_rows()
    assert {p["target_phase"] for p in plans} == {"MR-07", "MR-28"}
