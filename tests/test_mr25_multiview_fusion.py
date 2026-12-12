"""Focused unit tests for MR-25 geometric multi-view projection, association, fusion, and split guards."""

from __future__ import annotations

import numpy as np

from forestpersons.aos_visibility import assert_non_test_scene, flir_rectified_intrinsics
from forestpersons.evaluation import EvaluationPrediction
from forestpersons.mr25_multiview_fusion import (
    compute_sfp_homography_ref_to_src,
    compute_view_independence_weights,
    fuse_projected_detections,
    project_box_src_to_ref,
    project_multiview_detections,
    project_points_src_to_ref,
    run_synthetic_multiview_geometry_suite,
)


def _make_camera(cx: float, cy: float, cz: float = 0.0) -> np.ndarray:
    M = np.zeros((3, 4), dtype=np.float64)
    M[:, :3] = np.eye(3, dtype=np.float64)
    M[:, 3] = -np.array([cx, cy, cz], dtype=np.float64)
    return M


def test_mr25_exact_projection_roundtrip_and_homography_consistency() -> None:
    K = flir_rectified_intrinsics(512, 512, 0.95)
    m_ref = _make_camera(0.0, 0.0, 0.0)
    m_src = _make_camera(2.5, -1.5, 0.3)
    d, tx, ty = 12.0, 4.0, -3.0

    # 1. Identity property when m_src == m_ref
    pts = np.array([[100.0, 120.0], [256.0, 256.0], [410.0, 380.0]], dtype=np.float64)
    out_id, val_id = project_points_src_to_ref(pts, m_ref, m_ref, K, distance_d=d, tilt_x_deg=tx, tilt_y_deg=ty)
    assert bool(np.all(val_id))
    assert float(np.max(np.abs(out_id - pts))) < 1e-10

    # 2. Forward ref->src via H_ref_to_src matches inverse src->ref ray-plane intersection to < 1e-9 px
    H = compute_sfp_homography_ref_to_src(m_ref, m_src, K, distance_d=d, tilt_x_deg=tx, tilt_y_deg=ty)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    src_uvw = hom @ H.T
    src_uv = src_uvw[:, :2] / src_uvw[:, 2:3]
    back_ref, val_back = project_points_src_to_ref(src_uv, m_src, m_ref, K, distance_d=d, tilt_x_deg=tx, tilt_y_deg=ty)
    assert bool(np.all(val_back))
    assert float(np.max(np.abs(back_ref - pts))) < 1e-9

    # 3. Box projection corners vs center_scale both recover the exact reference box on-plane
    src_box = [src_uv[1, 0] - 15.0, src_uv[1, 1] - 20.0, src_uv[1, 0] + 15.0, src_uv[1, 1] + 20.0]
    b_cor, w_cor = project_box_src_to_ref(src_box, m_src, m_ref, K, distance_d=d, tilt_x_deg=tx, tilt_y_deg=ty, mode="corners")
    b_ctr, w_ctr = project_box_src_to_ref(src_box, m_src, m_ref, K, distance_d=d, tilt_x_deg=tx, tilt_y_deg=ty, mode="center_scale")
    assert b_cor is not None and b_ctr is not None and w_cor > 0.5 and w_ctr > 0.5
    # Center of projected box should land right on (256, 256)
    assert abs(0.5 * (b_ctr[0] + b_ctr[2]) - 256.0) < 1e-6
    assert abs(0.5 * (b_ctr[1] + b_ctr[3]) - 256.0) < 1e-6


def test_mr25_view_independence_and_consensus_rescue() -> None:
    # 5 coincident cameras should have effective support == 1.0 and distinct bins == 1 (NOT 5!)
    coinc = np.zeros((5, 3), dtype=np.float64)
    w_c, neff_c, ndist_c = compute_view_independence_weights(coinc, length_scale=0.65)
    assert abs(neff_c - 1.0) < 1e-9
    assert ndist_c == 1
    assert abs(float(w_c.sum()) - 1.0) < 1e-9

    # 4 well-separated cameras (5 m apart >> 0.65 m) should have effective support ~ 4.0 and distinct bins == 4
    sep = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [5.0, 5.0, 0.0]], dtype=np.float64)
    _, neff_s, ndist_s = compute_view_independence_weights(sep, length_scale=0.65)
    assert neff_s > 3.99 and ndist_s == 4

    # Consensus with rescue preserves a high-confidence single-view target while dropping low-confidence single-view FP
    K = flir_rectified_intrinsics(512, 512, 0.95)
    Ms = np.stack([_make_camera(0.0, 0.0), _make_camera(3.0, 0.0), _make_camera(0.0, 3.0)], axis=0)
    # View 0 (ref): high-conf single-view person at [200,200,230,240] + low-conf FP at [400,400,420,420]
    per_view = {
        0: [
            EvaluationPrediction(image_id="v0", box=[200.0, 200.0, 230.0, 240.0], confidence=0.90),
            EvaluationPrediction(image_id="v0", box=[400.0, 400.0, 420.0, 420.0], confidence=0.50),
        ],
        1: [],
        2: [],
    }
    proj = project_multiview_detections(per_view, [0, 1, 2], Ms, 0, K, distance_d=12.0)
    f_strict, _ = fuse_projected_detections(
        proj, image_id="v0", method="F_mv_consensus", all_view_indices=[0, 1, 2],
        extrinsics_m3x4=Ms, ref_index=0, K=K, distance_d=12.0, min_distinct_views=2, single_view_rescue_conf=None,
    )
    f_rescue, meta_r = fuse_projected_detections(
        proj, image_id="v0", method="F_mv_consensus", all_view_indices=[0, 1, 2],
        extrinsics_m3x4=Ms, ref_index=0, K=K, distance_d=12.0, min_distinct_views=2, single_view_rescue_conf=0.80,
    )
    assert len(f_strict) == 0  # Strict consensus drops both single-view detections
    assert len(f_rescue) == 1 and meta_r["single_view_rescued"] == 1  # Rescue saves the 0.90 person, drops 0.50 FP!


def test_mr25_synthetic_suite_and_split_guard() -> None:
    # Protected TEST guard must refuse F0..F7, F9, F11 and TEST split
    for sc in ("F0", "F3", "F11"):
        try:
            assert_non_test_scene("TEST", sc)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected TEST/{sc} to be blocked")
    assert_non_test_scene("TRAIN", "O1")
    assert_non_test_scene("VALID", "O6")

    # Fast 1-seed synthetic verification: multi-view fusion recovers occluded targets & cuts FPs
    agg, diag = run_synthetic_multiview_geometry_suite(seeds=(20261212,))
    by_rm = {(r["regime"], r["method"]): r for r in agg}
    a0 = by_rm[("accurate_h0", "A_single_ref")]
    f_str = by_rm[("accurate_h0", "F_consensus_strict")]
    f_res = by_rm[("accurate_h0", "F_consensus_rescue")]
    g0 = by_rm[("accurate_h0", "G_vis_geom_fusion")]
    assert f_res["R25"] > a0["R25"]  # Recovers targets occluded in reference view!
    assert f_res["FP25"] <= a0["FP25"]  # Suppresses random background FPs!
    assert f_str["single_gap_survival_rate"] == 0.0  # Strict consensus loses single-view-only target
    assert f_res["single_gap_survival_rate"] == 1.0  # Rescue preserves it
    assert g0["R25"] >= a0["R25"] and len(diag["projection_diagnostics"]) > 0
