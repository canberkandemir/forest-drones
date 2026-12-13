"""Focused regression tests for MR-29 Multi-View + Multi-Modal RGB-Thermal Simulation."""

from __future__ import annotations

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationPrediction
from forestpersons.mr29_multiview_multimodal_simulation import (
    assert_mr29_split_allowed,
    compute_oracle_and_simple_coverage,
    generate_paired_rgb_thermal_scene,
    official_multimodal_simulation_audit,
    paired_scene_delta_ci,
    project_paired_person_boxes,
    render_paired_rgb_thermal_views,
    run_mr28_pipeline1a_on_scene,
)


def test_mr29_split_guard_blocks_protected_test_partitions() -> None:
    assert_mr29_split_allowed("synthetic_cal")
    assert_mr29_split_allowed("synthetic_eval")
    for bad in ("test", "test1376", "protected_test900", "aos_test", "wisard_test"):
        with pytest.raises(ValueError):
            assert_mr29_split_allowed(bad)
    with pytest.raises(ValueError):
        assert_mr29_split_allowed("TEST", "F0")


def test_mr29_official_simulation_audit_records_thermal_only_33k_and_swarm_doi() -> None:
    rows = official_multimodal_simulation_audit()
    assert len(rows) >= 5
    r33k = rows[0]
    assert "THERMAL ONLY" in r33k["modalities"]
    assert r33k["local_m4_usable_for_rgbt"] is False
    assert any("10.5281/zenodo.7472380" in r["url"] for r in rows)


def test_mr29_paired_rendering_is_not_colorized_thermal_and_tracks_visibility() -> None:
    sc = generate_paired_rgb_thermal_scene(
        scene_id="unit_paired_01",
        seed=42,
        target_occ_nominal=0.40,
        num_views=4,
        num_persons=2,
        person_pose="lying",
        clothing_mode="standard",
        include_non_person_anomaly=True,
        img_w=160,
        img_h=160,
    )
    out = render_paired_rgb_thermal_views(sc)
    th0 = out["thermal_views"][0]
    rgb0 = out["rgb_views"][0]
    assert th0.shape == (160, 160) and th0.dtype == np.float32
    assert rgb0.shape == (160, 160, 3) and rgb0.dtype == np.uint8
    # Verify RGB channels are physically distinct (not grayscale or monotonic thermal colormap)
    assert float(np.std(rgb0[:, :, 1].astype(np.float32) - rgb0[:, :, 2].astype(np.float32))) > 2.0
    corr = float(np.corrcoef(th0.ravel(), rgb0.mean(axis=-1).ravel())[0, 1])
    assert abs(corr) < 0.90

    boxes = project_paired_person_boxes(sc, view_idx=0)
    assert len(boxes) == 2
    assert len(out["modality_visibility"]) == 2
    for tid, v in out["modality_visibility"].items():
        assert 0.0 <= v["mean_thermal_vis"] <= v["mean_geo_vis"] + 1e-6
        assert 0.0 <= v["mean_rgb_vis"] <= v["mean_geo_vis"] + 1e-6


def test_mr29_discrete_trees_per_ha_and_poses_and_relief() -> None:
    sc100 = generate_paired_rgb_thermal_scene(
        scene_id="t100",
        seed=101,
        tree_distribution="trees_100_ha",
        person_pose="sitting",
        terrain_relief_m=1.5,
        num_views=4,
        img_w=128,
        img_h=128,
    )
    sc200 = generate_paired_rgb_thermal_scene(
        scene_id="t200",
        seed=101,
        tree_distribution="trees_200_ha",
        person_pose="standing",
        terrain_relief_m=0.0,
        num_views=4,
        img_w=128,
        img_h=128,
    )
    assert 60.0 <= sc100.trees_per_ha_effective <= 140.0
    assert 150.0 <= sc200.trees_per_ha_effective <= 260.0
    assert sc200.base_scene.projected_canopy_coverage > sc100.base_scene.projected_canopy_coverage
    assert float(np.ptp(sc100.ground_z_grid)) > 0.5
    ora = compute_oracle_and_simple_coverage(sc100.base_scene, grid_n=12)
    assert 0.0 <= ora["frac_oracle_clear_0_blindspot"] <= 1.0


def test_mr29_pipeline1a_and_paired_ci_work_end_to_end() -> None:
    sc = generate_paired_rgb_thermal_scene(
        scene_id="p1a_unit",
        seed=7,
        target_occ_nominal=0.0,
        num_views=4,
        num_persons=1,
        img_w=160,
        img_h=160,
    )
    b0 = project_paired_person_boxes(sc, view_idx=0)[0]["box_xyxy"]
    # Simulate tight thermal box + full-body RGB box in every view
    cx, cy = 0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3])
    per_th = {}
    per_rgb = {}
    for vi in range(4):
        bv = project_paired_person_boxes(sc, view_idx=vi)[0]["box_xyxy"]
        vcx, vcy = 0.5 * (bv[0] + bv[2]), 0.5 * (bv[1] + bv[3])
        vw, vh = bv[2] - bv[0], bv[3] - bv[1]
        per_th[vi] = [EvaluationPrediction("p1a_unit", [vcx - 0.25 * vw, vcy - 0.25 * vh, vcx + 0.25 * vw, vcy + 0.25 * vh], 0.99)]
        per_rgb[vi] = [EvaluationPrediction("p1a_unit", bv, 0.85)]

    fused = run_mr28_pipeline1a_on_scene(
        per_th,
        per_rgb,
        view_indices=[0, 1, 2, 3],
        extrinsics_m3x4=np.stack(sc.base_scene.Ms_used, axis=0),
        ref_index=0,
        K=sc.base_scene.K,
        distance_d=sc.base_scene.altitude_m,
        image_id="p1a_unit",
    )
    assert len(fused) == 1
    assert fused[0].confidence > 0.5
    # Verify refined box expanded beyond the tight thermal core toward the full RGB box
    fw = fused[0].box[2] - fused[0].box[0]
    assert fw > 0.65 * (b0[2] - b0[0])
    ci = paired_scene_delta_ci([0.8, 0.9, 0.7], [0.6, 0.7, 0.6], n_boot=500)
    assert ci["mean_diff"] > 0.0 and ci["ci_lo"] >= 0.0
