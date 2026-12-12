"""Regression tests for MR-22 AOS Simulation, Occlusion Limits & Search-Coverage Uncertainty."""

from __future__ import annotations

import math

import numpy as np
import pytest

from forestpersons.mr22_simulation_coverage import (
    assert_mr22_split_allowed,
    compute_oracle_and_simple_coverage,
    estimate_deployable_coverage_and_uncertainty,
    evaluate_deployable_vs_oracle_blindspots,
    generate_volumetric_forest_scene,
    official_simulator_feasibility_audit,
    pinhole_intrinsics_from_fov,
    project_scene_person_boxes_ref,
    render_volumetric_views,
    select_viewpoints_strategy,
)


def test_split_isolation_guard_blocks_protected_test_splits() -> None:
    for bad in ("test", "test1376", "test900", "aos_test", "forestbelongings_test", "TEST"):
        with pytest.raises(ValueError):
            assert_mr22_split_allowed(bad)
    with pytest.raises(ValueError):
        assert_mr22_split_allowed("TRAIN", scene="F0")
    assert_mr22_split_allowed("synthetic_cal")
    assert_mr22_split_allowed("synthetic_eval")
    assert_mr22_split_allowed("TRAIN", scene="O1")


def test_pinhole_intrinsics_and_occlusion_quantities_separation() -> None:
    K_narrow = pinhole_intrinsics_from_fov(320, 256, 30.0)
    K_wide = pinhole_intrinsics_from_fov(320, 256, 75.0)
    assert K_narrow[0, 0] > K_wide[0, 0]

    sc0 = generate_volumetric_forest_scene(scene_id="s0", seed=101, target_occ_nominal=0.0, num_views=8)
    sc75 = generate_volumetric_forest_scene(scene_id="s75", seed=101, target_occ_nominal=0.75, num_views=8)
    # 0% scene has zero volumetric density and zero projected coverage
    assert sc0.volumetric_veg_density == 0.0
    assert sc0.projected_canopy_coverage == 0.0
    # 75% scene must separate volumetric density (< projected coverage) from 2D projected canopy coverage
    assert 0.70 <= sc75.projected_canopy_coverage <= 0.80
    assert 0.0 < sc75.volumetric_veg_density < sc75.projected_canopy_coverage


def test_deterministic_reproducibility_and_oracle_ray_visibility() -> None:
    s1 = generate_volumetric_forest_scene(scene_id="det", seed=2026, target_occ_nominal=0.60, num_views=8, img_w=160, img_h=128)
    s2 = generate_volumetric_forest_scene(scene_id="det", seed=2026, target_occ_nominal=0.60, num_views=8, img_w=160, img_h=128)
    assert np.array_equal(s1.voxel_occ, s2.voxel_occ)
    v1 = render_volumetric_views(s1)
    v2 = render_volumetric_views(s2)
    assert np.allclose(v1[0], v2[0], atol=1e-6)

    # Zero-occlusion scene must have 100% clear visibility on all FoV cells
    s0 = generate_volumetric_forest_scene(scene_id="open", seed=9, target_occ_nominal=0.0, num_views=4, img_w=160, img_h=128)
    ora0 = compute_oracle_and_simple_coverage(s0, grid_n=16)
    assert ora0["frac_oracle_clear_0_blindspot"] == 0.0
    assert ora0["mean_target_specific_occlusion"] == 0.0

    # Heavy occlusion scene (85%) has more blind spots with N=1 than with N=16
    s85 = generate_volumetric_forest_scene(scene_id="occ85", seed=11, target_occ_nominal=0.85, num_views=16, img_w=160, img_h=128)
    ora_n1 = compute_oracle_and_simple_coverage(s85, view_indices=[0], grid_n=16)
    ora_n16 = compute_oracle_and_simple_coverage(s85, view_indices=list(range(16)), grid_n=16)
    assert ora_n16["frac_oracle_clear_ge1"] > ora_n1["frac_oracle_clear_ge1"]
    assert ora_n16["frac_oracle_clear_0_blindspot"] < ora_n1["frac_oracle_clear_0_blindspot"]
    boxes = project_scene_person_boxes_ref(s85)
    assert len(boxes) == 3


def test_deployable_coverage_and_adaptive_view_selection_contracts() -> None:
    sc = generate_volumetric_forest_scene(scene_id="vs", seed=33, target_occ_nominal=0.75, num_views=16, img_w=160, img_h=128)
    views = render_volumetric_views(sc)
    ora_full = compute_oracle_and_simple_coverage(sc, grid_n=16)
    dep = estimate_deployable_coverage_and_uncertainty(sc, views, view_indices=list(range(16)), grid_n=16)
    ev = evaluate_deployable_vs_oracle_blindspots(ora_full, dep)
    assert 0.0 <= ev["oracle_blind_frac"] <= 1.0
    assert 0.0 <= ev["deployable_flagged_frac"] <= 1.0

    # Every viewpoint selection strategy must return k distinct valid view indices anchored at ref_idx=0
    for strat in ("A_random", "B_uniform_spatial", "C_baseline_diverse", "D_geom_coverage", "E_uncertainty_adaptive", "O_oracle_upper_bound"):
        picks = select_viewpoints_strategy(sc, views, ora_full, strategy=strat, k_views=6, seed=7)
        assert len(picks) == 6
        assert picks[0] == sc.ref_idx
        assert len(set(picks)) == 6
        assert all(0 <= p < sc.num_views for p in picks)

    # Oracle upper bound should uncover at least as much ground as random selection
    ora_rand = compute_oracle_and_simple_coverage(
        sc, view_indices=select_viewpoints_strategy(sc, views, ora_full, strategy="A_random", k_views=6, seed=7), grid_n=16
    )
    ora_opt = compute_oracle_and_simple_coverage(
        sc, view_indices=select_viewpoints_strategy(sc, views, ora_full, strategy="O_oracle_upper_bound", k_views=6, seed=7), grid_n=16
    )
    assert ora_opt["frac_oracle_clear_ge1"] >= ora_rand["frac_oracle_clear_ge1"] - 1e-6


def test_official_simulator_audit_inventory_structure() -> None:
    rows = official_simulator_feasibility_audit()
    assert len(rows) == 5
    names = " ".join(r["resource"] for r in rows)
    assert "gazebo_sim" in names and "aos-simulation" in names and "DeepForest" in names and "2611.04548" in names
