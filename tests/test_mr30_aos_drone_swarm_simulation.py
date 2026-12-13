"""Focused regression tests for MR-30 AOS Drone Swarm Simulation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationPrediction
from forestpersons.mr29_multiview_multimodal_simulation import generate_paired_rgb_thermal_scene
from forestpersons.mr30_aos_drone_swarm_simulation import (
    analyze_ghost_detections,
    apply_formation_to_scene,
    assert_mr30_split_allowed,
    build_swarm_observation_schedule,
    official_aos_swarm_dataset_audit,
    project_person_boxes_at_timestamp,
    render_scheduled_swarm_views,
    run_motion_compensated_mv_fusion,
    target_position_at_time,
)


def test_mr30_split_guard_and_official_swarm_audit() -> None:
    assert_mr30_split_allowed("synthetic_swarm_eval")
    with pytest.raises(ValueError):
        assert_mr30_split_allowed("test1376")
    with pytest.raises(ValueError):
        assert_mr30_split_allowed("TEST", "F0")

    rows = official_aos_swarm_dataset_audit()
    assert len(rows) == 10
    assert rows[0]["zenodo_doi"] == "10.5281/zenodo.7472380"
    assert rows[0]["http_range_supported"] is False
    assert any(r["scenario_folder"] == "Motion_tracking_circularpath" for r in rows)


def test_mr30_observation_scheduler_separates_drones_rounds_duration_and_jitter() -> None:
    s_seq = build_swarm_observation_schedule(num_drones=1, total_views=16, dt_round_s=0.15, sync_jitter_s=0.0)
    s_4 = build_swarm_observation_schedule(num_drones=4, total_views=16, dt_round_s=0.15, sync_jitter_s=0.0)
    s_16 = build_swarm_observation_schedule(num_drones=16, total_views=16, dt_round_s=0.15, sync_jitter_s=0.0)
    s_jit = build_swarm_observation_schedule(num_drones=16, total_views=16, dt_round_s=0.15, sync_jitter_s=0.15, seed=99)

    assert s_seq.num_rounds == 16 and abs(s_seq.total_duration_s - 2.25) < 1e-4
    assert s_4.num_rounds == 4 and abs(s_4.total_duration_s - 0.45) < 1e-4
    assert s_16.num_rounds == 1 and abs(s_16.total_duration_s - 0.0) < 1e-6
    assert s_jit.total_duration_s > 0.0 and s_jit.observations[0].timestamp_s == 0.0


def test_mr30_all_seven_formations_anchor_ref_origin_and_preserve_aperture() -> None:
    sc = generate_paired_rgb_thermal_scene(
        scene_id="form_unit", seed=17, target_occ_nominal=0.40, num_views=16, img_w=128, img_h=128
    )
    for form in ("linear", "circular", "grid", "baseline_diverse", "random", "adaptive_geom", "oracle_formation"):
        sc_f = apply_formation_to_scene(sc, formation=form, num_views=16, aperture_radius_m=5.5)
        assert len(sc_f.base_scene.Ms_true) == 16
        assert np.allclose(sc_f.base_scene.Ms_true[0][:, 3], 0.0)
        centers = np.stack([-m[:, 3] for m in sc_f.base_scene.Ms_true], axis=0)
        if form == "linear":
            assert float(np.max(np.abs(centers[:, 1]))) < 1e-6
        elif form == "circular":
            radii = np.linalg.norm(centers[1:, :2], axis=1)
            assert np.allclose(radii, 5.5, atol=1e-4)


def test_mr30_scheduled_rendering_ghost_detection_and_motion_compensation() -> None:
    sc = generate_paired_rgb_thermal_scene(
        scene_id="move_unit",
        seed=55,
        target_occ_nominal=0.0,
        num_views=8,
        num_persons=1,
        moving_speed_mps=1.5,
        img_w=160,
        img_h=160,
    )
    tgt = [t for t in sc.targets_ext if t.is_person][0]
    p_str = target_position_at_time(tgt, 2.0, trajectory_mode="straight")
    p_trn = target_position_at_time(tgt, 2.0, trajectory_mode="turning", turn_rate_rad_s=0.5)
    assert math.hypot(p_str[0] - p_trn[0], p_str[1] - p_trn[1]) > 0.2

    sched_seq = build_swarm_observation_schedule(num_drones=1, total_views=8, dt_round_s=0.15)
    rend = render_scheduled_swarm_views(sc, sched_seq, trajectory_mode="straight")
    assert len(rend["thermal_views"]) == 8 and len(rend["rgb_views"]) == 8

    per_view_preds: dict[int, list[EvaluationPrediction]] = {}
    for o in sched_seq.observations:
        bxs = project_person_boxes_at_timestamp(sc, timestamp_s=o.timestamp_s, view_idx=o.view_idx)
        per_view_preds[o.view_idx] = [EvaluationPrediction("move_unit", bx["box_xyxy"], 0.99) for bx in bxs]

    comp_ora = run_motion_compensated_mv_fusion(sc, sched_seq, per_view_preds, image_id="move_unit", mode="oracle_gt_motion")
    comp_dep = run_motion_compensated_mv_fusion(sc, sched_seq, per_view_preds, image_id="move_unit", mode="deployable_estimated")
    assert len(comp_ora) >= 1 and len(comp_dep) >= 1

    late_box = project_person_boxes_at_timestamp(sc, timestamp_s=1.05, view_idx=0)[0]["box_xyxy"]
    ref_box = project_person_boxes_at_timestamp(sc, timestamp_s=0.0, view_idx=0)[0]["box_xyxy"]
    g_stats = analyze_ghost_detections(
        sc, sched_seq, [{"box": ref_box, "confidence": 0.99}, {"box": late_box, "confidence": 0.95}], image_id="move_unit"
    )
    assert g_stats["tp_iou25"] == 1
    assert g_stats["ghost_fp"] == 1 and g_stats["background_fp"] == 0
