#!/usr/bin/env python3
"""MR-30: AOS Drone Swarm Simulation Benchmark Runner.

Evaluates synchronized multi-drone vs. sequential single-drone Multi-View +
Multi-Modal RGB-Thermal human detection under controlled static and moving
scenarios using the extended MR-22 / MR-29 volumetric AOS simulator.

Stages (prediction batches cached under cache/ for resumable execution):
  1. Primary-source Zenodo 7472380 + JKU-ICG Drone Swarms dataset audit.
  2. Calibration-only Platt + atomic FP<=0.425 thresholds (reusing MR-29 cal caches).
  3. Batched rendering & inference across Swarm Count/Schedule, Formations & Aperture,
     Velocity & Turning/Sync-Jitter, Temporal Tracking + IAOS, and Moving Env/SAHI.
  4. Full metric synthesis across 16 CSVs + mr30_summary.json, 10 synthetic-labeled
     visualizations, 77-sheet cumulative workbook extension, and online W&B tracking.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    _match_predictions_at_iou,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.iaos import estimate_motion_blind_window, iaos_integrate_window
from forestpersons.mr07_multimodal_fusion import (
    calibrate_predictions_map,
    fit_modality_score_calibrator,
    fuse_multimodal_frame,
)
from forestpersons.mr20b_tracking import evaluate_mot_metrics, run_tracker_on_sequence
from forestpersons.mr22_simulation_coverage import (
    compute_oracle_and_simple_coverage,
    estimate_deployable_coverage_and_uncertainty,
    evaluate_deployable_vs_oracle_blindspots,
)
from forestpersons.mr28_multiview_multimodal_fusion import (
    analyze_mr28_complementarity,
    fuse_mv_thermal_with_rgb_branch,
    render_matched_rgb_integral_frame,
    run_canonical_mr25_exact,
)
from forestpersons.mr29_multiview_multimodal_simulation import (
    PairedRGBThermalScene,
    generate_paired_rgb_thermal_scene,
    paired_scene_delta_ci,
    project_paired_person_boxes,
    render_paired_rgb_thermal_views,
    run_mr28_pipeline1a_on_scene,
)
from forestpersons.mr30_aos_drone_swarm_simulation import (
    SwarmSchedule,
    analyze_ghost_detections,
    apply_formation_to_scene,
    assert_mr30_split_allowed,
    build_swarm_observation_schedule,
    official_aos_swarm_dataset_audit,
    project_person_boxes_at_timestamp,
    render_scheduled_swarm_views,
    run_motion_compensated_mv_fusion,
)
from forestpersons.paths import ProjectPaths
from scripts.run_mr07_multimodal_fusion import _verify_all_checkpoints
from scripts.run_mr20b_through_foliage_tracking import (
    _run_mvr_rgb_on_images,
    _run_yolo_rgb_on_images,
)
from scripts.run_mr29_multiview_multimodal_simulation import (
    _calibrate_system_thresholds,
    _per_scene_recall25,
    _resolve_device,
    _rss_mib,
    _run_dino_unet_pseudo_cached,
    _run_mvr_rgb_sahi_2x2_cached,
    _run_thermal_mvr_cached,
    _sar_summary,
    _to_u8,
    _write_csv as _write_table,
    build_simulation_design as build_mr29_design,
)


# ---------------------------------------------------------------------------
# Helpers for Descriptive Naming & Safe W&B Table Types
# ---------------------------------------------------------------------------


DESCRIPTIVE_SYSTEM_LABELS: dict[str, str] = {
    "A_rgb_single": "Single-View RGB (LoRA Full-MVR)",
    "B_thermal_single": "Single-View Thermal (DinoUNet Pseudo)",
    "C_seq_thermal_mv": "Sequential Single-Drone Thermal Geometric MV",
    "D_sync_thermal_swarm": "Synchronized Thermal Swarm Geometric MV",
    "E_seq_mv_mm_rescue": "Sequential Single-Drone MV+MM (Max-Recall)",
    "F1_sync_mv_mm_max_recall": "Synchronized Swarm MV+MM (Max-Recall Thermal-Primary Rescue)",
    "F2_sync_mv_mm_wbf": "Synchronized Swarm MV+MM (Low-Contrast Alignment-Tol WBF)",
    "F3_sync_mv_mm_max_loc": "Synchronized Swarm MM->MV (Max-Localization Box Consensus)",
    "G_adaptive_swarm_mv_mm": "Adaptive Swarm MV+MM (baseline formation on turns)",
    "H_motion_comp_dep": "Deployable Motion-Compensated Thermal MV (Est. Velocity)",
    "H_motion_comp_ora": "ORACLE GT Motion-Compensated Thermal MV (Upper Bound)",
}


def _clean_wandb_val(v: Any) -> Any:
    if v == "" or v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, (np.integer, int)):
        return int(v)
    return v


def _aggregate_ghost_metrics(
    scene_objs: Mapping[str, PairedRGBThermalScene],
    sched_by_sid: Mapping[str, SwarmSchedule],
    preds_map: Mapping[str, Sequence[dict[str, Any]]],
    sids: Sequence[str],
    *,
    thr: float,
    traj_mode_by_sid: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    g_fp = b_fp = tot_tp = tot_gt = 0
    ce_list: list[float] = []
    for sid in sids:
        tmode = traj_mode_by_sid.get(sid, "straight") if traj_mode_by_sid else "straight"
        op_p = [d for d in preds_map.get(sid, []) if float(d["confidence"]) >= float(thr)]
        st = analyze_ghost_detections(scene_objs[sid], sched_by_sid[sid], op_p, image_id=sid, trajectory_mode=tmode)
        g_fp += int(st["ghost_fp"])
        b_fp += int(st["background_fp"])
        tot_tp += int(st["tp_iou25"])
        tot_gt += int(st["n_gt"])
        if math.isfinite(float(st["mean_center_err_px"])):
            ce_list.append(float(st["mean_center_err_px"]))
    n_sc = max(len(sids), 1)
    return {
        "ghost_fp_total": g_fp,
        "ghost_fp_per_img": round(g_fp / n_sc, 4),
        "bg_fp_per_img": round(b_fp / n_sc, 4),
        "mean_center_err_px": round(float(np.mean(ce_list)), 3) if ce_list else None,
        "moving_tp_count": tot_tp,
        "missed_during_motion": max(0, tot_gt - tot_tp),
    }


def _fuse_view_subset_for_unit(
    ps: PairedRGBThermalScene,
    sched: SwarmSchedule,
    th_views_preds: Mapping[int, list[dict[str, Any]]],
    rgb_views_preds: Mapping[int, list[dict[str, Any]]],
    rgb_integral_preds: Sequence[dict[str, Any]],
    *,
    unit_id: str,
    th_calibrator: Mapping[str, Any],
    rgb_calibrator: Mapping[str, Any],
    rgb_int_calibrator: Mapping[str, Any],
    trajectory_mode: str = "straight",
    th_conf_floor: float = 0.50,
    th_rescue_conf: float = 0.995,
    rgb_conf_floor: float = 0.12,
    rgb_rescue_conf: float = 0.65,
) -> dict[str, list[dict[str, Any]]]:
    """Compute unimodal + multimodal + motion-compensated outputs for one scheduled acquisition unit."""

    sc = ps.base_scene
    Ms = np.stack(sc.Ms_used, axis=0)
    vids = [o.view_idx for o in sched.observations]

    per_th = {
        vi: [EvaluationPrediction(unit_id, list(d["box"]), float(d["confidence"])) for d in th_views_preds.get(vi, [])]
        for vi in vids
    }
    per_rgb = {
        vi: [EvaluationPrediction(unit_id, list(d["box"]), float(d["confidence"])) for d in rgb_views_preds.get(vi, [])]
        for vi in vids
    }

    a_raw = [{"box": list(p.box), "confidence": float(p.confidence)} for p in per_rgb.get(sc.ref_idx, [])]
    b_raw = [{"box": list(p.box), "confidence": float(p.confidence)} for p in per_th.get(sc.ref_idx, [])]

    # Geometric Thermal MV (Exact Canonical MR-25 projection & consensus core on scheduled views)
    th_mv_fused, _, _ = run_canonical_mr25_exact(
        per_th,
        view_indices=vids,
        extrinsics_m3x4=Ms,
        ref_index=sc.ref_idx,
        K=sc.K,
        distance_d=sc.altitude_m,
        tilt_x_deg=0.0,
        tilt_y_deg=0.0,
        image_id=unit_id,
        source_conf_floor=th_conf_floor,
        single_view_rescue_conf=th_rescue_conf,
    )
    th_mv_raw = [{"box": list(p.box), "confidence": float(p.confidence)} for p in th_mv_fused]

    # Geometric RGB MV
    rgb_mv_fused, _, _ = run_canonical_mr25_exact(
        per_rgb,
        view_indices=vids,
        extrinsics_m3x4=Ms,
        ref_index=sc.ref_idx,
        K=sc.K,
        distance_d=sc.altitude_m,
        tilt_x_deg=0.0,
        tilt_y_deg=0.0,
        image_id=unit_id,
        source_conf_floor=rgb_conf_floor,
        single_view_rescue_conf=rgb_rescue_conf,
    )
    rgb_mv_raw = [{"box": list(p.box), "confidence": float(p.confidence)} for p in rgb_mv_fused]

    a_cal = calibrate_predictions_map({unit_id: a_raw}, rgb_calibrator)[unit_id]
    b_cal = calibrate_predictions_map({unit_id: b_raw}, th_calibrator)[unit_id]
    th_mv_cal = calibrate_predictions_map({unit_id: th_mv_raw}, th_calibrator)[unit_id]
    rgb_mv_cal = calibrate_predictions_map({unit_id: rgb_mv_raw}, rgb_calibrator)[unit_id]
    rgb_int_cal = calibrate_predictions_map({unit_id: list(rgb_integral_preds)}, rgb_int_calibrator)[unit_id]

    # Match MR-29 for full views. Never use a full integral in a subset.
    rgb_branch = rgb_int_cal if len(vids) == 16 and rgb_int_cal else rgb_mv_cal

    e_single_rgbt = fuse_multimodal_frame(b_cal, a_cal, "F_th_primary_rgb_rescue", w_th=0.78, loc_rel_th=0.55)
    mv_mm_rescue = fuse_mv_thermal_with_rgb_branch(
        th_mv_cal, rgb_branch, "F_th_primary_rgb_rescue",
        w_th=0.78, loc_w_th=0.55, iou_match=0.15, center_tol_px=18.0, rgb_rescue_floor=0.55,
    )
    mv_mm_wbf = fuse_mv_thermal_with_rgb_branch(
        th_mv_cal, rgb_branch, "E_wbf_align_tol",
        w_th=0.78, loc_w_th=0.55, iou_match=0.15, center_tol_px=18.0, rgb_rescue_floor=0.55,
    )
    mv_mm_loc_fused = run_mr28_pipeline1a_on_scene(
        per_th, per_rgb, view_indices=vids, extrinsics_m3x4=Ms, ref_index=sc.ref_idx, K=sc.K,
        distance_d=sc.altitude_m, image_id=unit_id, th_conf_floor=th_conf_floor, th_rescue_conf=th_rescue_conf,
        loc_w_th=0.55, iou_match=0.15, center_tol_px=18.0,
    )
    mv_mm_loc = [{"box": list(p.box), "confidence": float(p.confidence)} for p in mv_mm_loc_fused]

    # Motion-compensated fusion (Deployable Estimated vs Separated ORACLE GT)
    mc_dep = [
        {"box": list(p.box), "confidence": float(p.confidence)}
        for p in run_motion_compensated_mv_fusion(
            ps, sched, per_th, image_id=unit_id, mode="deployable_estimated",
            th_conf_floor=th_conf_floor, th_rescue_conf=th_rescue_conf, trajectory_mode=trajectory_mode,
        )
    ]
    mc_ora = [
        {"box": list(p.box), "confidence": float(p.confidence)}
        for p in run_motion_compensated_mv_fusion(
            ps, sched, per_th, image_id=unit_id, mode="oracle_gt_motion",
            th_conf_floor=th_conf_floor, th_rescue_conf=th_rescue_conf, trajectory_mode=trajectory_mode,
        )
    ]

    return {
        "rgb_single": a_raw,
        "thermal_single": b_raw,
        "thermal_mv": th_mv_raw,
        "rgb_mv_branch": rgb_branch,
        "single_rgbt": e_single_rgbt,
        "mv_mm_max_recall": mv_mm_rescue,
        "mv_mm_wbf": mv_mm_wbf,
        "mv_mm_max_loc": mv_mm_loc,
        "motion_comp_dep": mc_dep,
        "motion_comp_ora": mc_ora,
    }


# ---------------------------------------------------------------------------
# Build Bounded, Independent-Seed MR-30 Simulation Units
# ---------------------------------------------------------------------------


def build_mr30_units(seed_base: int = 30261213) -> list[dict[str, Any]]:
    """Define all independent MR-30 acquisition units (avoiding Cartesian blow-up)."""

    units: list[dict[str, Any]] = []
    idx = 0

    def _add(
        group: str,
        label: str,
        *,
        reps: int = 3,
        occ: float = 0.40,
        alt: float = 35.0,
        fov: float = 50.0,
        R: float = 5.5,
        N: int = 16,
        M: int = 16,
        jitter_s: float = 0.0,
        formation: str = "baseline_diverse",
        speed: float = 0.0,
        traj: str = "straight",
        warm_rocks: bool = False,
        temp_k: float = 286.0,
        tree_temp_k: float = 296.0,
        contrast: str = "warm",
        num_persons: int = 3,
        pose: str = "lying",
        scene_seed_offset: int = 0,
        reuse_static_from: str | None = None,
    ) -> None:
        nonlocal idx
        for rep in range(reps):
            units.append(
                {
                    "unit_id": f"u_{label}_r{rep}",
                    "group": group,
                    "label": label,
                    "rep": rep,
                    "seed": seed_base + (scene_seed_offset if scene_seed_offset else idx * 41) + rep * 11,
                    "occ": occ,
                    "alt": alt,
                    "fov": fov,
                    "R": R,
                    "N": N,
                    "M": M,
                    "jitter_s": jitter_s,
                    "formation": formation,
                    "speed": speed,
                    "traj": traj,
                    "warm_rocks": warm_rocks,
                    "temp_k": temp_k,
                    "tree_temp_k": tree_temp_k,
                    "contrast": contrast,
                    "num_persons": num_persons,
                    "pose": pose,
                    "reuse_static_from": f"u_{reuse_static_from}_r{rep}" if reuse_static_from else None,
                }
            )
        idx += 1

    # Shared matched seeds within the Stage-2 occ=40% static & walking comparisons (offset=1000 / 2000)
    # 1. Stage 2 Static (share static renders u_st_base_r* across M=1,2,4,8,16 + equal_dur!)
    _add("stage2_static", "st_M16_sync", occ=0.40, R=5.5, N=16, M=16, speed=0.0, formation="baseline_diverse", scene_seed_offset=1000)
    _add("stage2_static", "st_M16_adapt", occ=0.40, R=5.5, N=16, M=16, speed=0.0, formation="adaptive_geom", scene_seed_offset=1000)

    # 2. Stage 2 Moving (v=1.2 m/s, shared target trajectories scene_seed_offset=2000)
    _add("stage2_moving", "mv12_M16_sync", occ=0.40, R=5.5, N=16, M=16, speed=1.2, formation="baseline_diverse", scene_seed_offset=2000)
    _add("stage2_moving", "mv12_M16_jit100", occ=0.40, R=5.5, N=16, M=16, jitter_s=0.10, speed=1.2, formation="baseline_diverse", scene_seed_offset=2000)
    _add("stage2_moving", "mv12_M16_adapt", occ=0.40, R=5.5, N=16, M=16, speed=1.2, formation="adaptive_geom", scene_seed_offset=2000)
    _add("stage2_moving", "mv12_M08_2r", occ=0.40, R=5.5, N=16, M=8, speed=1.2, formation="baseline_diverse", scene_seed_offset=2000)
    _add("stage2_moving", "mv12_M04_4r", occ=0.40, R=5.5, N=16, M=4, speed=1.2, formation="baseline_diverse", scene_seed_offset=2000)
    _add("stage2_moving", "mv12_M02_8r", occ=0.40, R=5.5, N=16, M=2, speed=1.2, formation="baseline_diverse", scene_seed_offset=2000)
    _add("stage2_moving", "mv12_M01_seq", occ=0.40, R=5.5, N=16, M=1, speed=1.2, formation="baseline_diverse", scene_seed_offset=2000)

    # 3. Stage 3 Formations @ occ=60%, M=16 sync, R=5.5 (shared seeds offset=3000)
    for form in ("linear", "circular", "grid", "baseline_diverse", "random", "adaptive_geom", "oracle_formation"):
        _add("stage3_formation", f"form_{form}_occ60", occ=0.60, R=5.5, N=16, M=16, speed=0.0, formation=form, scene_seed_offset=3000)

    # 4. Stage 3 Aperture R in {2.0, 5.5, 9.0} x occ in {60, 75, 85}% (M=16 sync; reuse R=5.5 occ=60!)
    for occ_val in (0.60, 0.75, 0.85):
        for r_val in (2.0, 5.5, 9.0):
            if abs(occ_val - 0.60) < 1e-4 and abs(r_val - 5.5) < 1e-4:
                continue  # covered by form_baseline_diverse_occ60
            _add("stage3_aperture", f"ap_R{str(r_val).replace('.','p')}_occ{int(occ_val*100)}", occ=occ_val, R=r_val, N=16, M=16, speed=0.0, formation="baseline_diverse", scene_seed_offset=3000 if occ_val == 0.60 else 4000 + int(occ_val * 100))

    # 5. Stage 4 Speeds (0.5, 2.0, 3.0 m/s; 0.0 & 1.2 reused!) x (M=1 seq, M=4, M=16 sync)
    for spd in (0.5, 2.0, 3.0):
        soff = 5000 + int(round(spd * 10))
        stag = f"v{int(round(spd*10)):02d}"
        _add("stage4_velocity", f"{stag}_M16_sync", occ=0.40, R=5.5, N=16, M=16, speed=spd, scene_seed_offset=soff)
        _add("stage4_velocity", f"{stag}_M04_4r", occ=0.40, R=5.5, N=16, M=4, speed=spd, scene_seed_offset=soff)
        _add("stage4_velocity", f"{stag}_M01_seq", occ=0.40, R=5.5, N=16, M=1, speed=spd, scene_seed_offset=soff)

    # Turning trajectory (v=1.2 m/s, turning) + remaining Sync Jitters (50, 150, 300 ms; 0 & 100ms in Stage 2!)
    _add("stage4_turning", "turn12_M16_sync", occ=0.40, R=5.5, N=16, M=16, speed=1.2, traj="turning", scene_seed_offset=6000)
    _add("stage4_turning", "turn12_M01_seq", occ=0.40, R=5.5, N=16, M=1, speed=1.2, traj="turning", scene_seed_offset=6000)
    for jms in (50, 150, 300):
        _add("stage4_jitter", f"jit{jms:03d}_M16", occ=0.40, R=5.5, N=16, M=16, jitter_s=jms / 1000.0, speed=1.2, scene_seed_offset=2000)

    # 6. Stage 7 Moving Environmental Stress & High-Altitude Sync + 2x2 SAHI (occ=40%, v=1.2 m/s)
    _add("stage7_env_sahi", "mv12_alt50m_M16", occ=0.40, alt=50.0, R=5.5, N=16, M=16, speed=1.2, scene_seed_offset=7000)
    _add("stage7_env_sahi", "mv12_warmrocks_M16", occ=0.40, R=5.5, N=16, M=16, speed=1.2, warm_rocks=True, scene_seed_offset=7100)
    _add("stage7_env_sahi", "mv12_hot310K_M16", occ=0.40, R=5.5, N=16, M=16, speed=1.2, temp_k=310.0, tree_temp_k=312.0, contrast="low_contrast", scene_seed_offset=7200)

    return units


# ---------------------------------------------------------------------------
# Visualization Suite (10 Clear Synthetic-Labeled PNGs)
# ---------------------------------------------------------------------------


def _draw_boxes(ax: Any, boxes: Sequence[Sequence[float]], color: str, lw: float = 1.6, ls: str = "-", label: str | None = None) -> None:
    for bi, b in enumerate(boxes):
        rect = patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color, linewidth=lw, linestyle=ls, label=label if bi == 0 else None)
        ax.add_patch(rect)


def generate_mr30_visualizations(
    vis_dir: Path,
    *,
    vis_payload: Mapping[str, Any],
    swarm_cfg_rows: Sequence[Mapping[str, Any]],
    form_rows: Sequence[Mapping[str, Any]],
    ap_rows: Sequence[Mapping[str, Any]],
    vel_rows: Sequence[Mapping[str, Any]],
    jit_rows: Sequence[Mapping[str, Any]],
    track_rows: Sequence[Mapping[str, Any]],
    sahi_rows: Sequence[Mapping[str, Any]],
    final_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Drone Formations & Shared World Coordinates
    fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.8))
    fig.suptitle("SYNTHETIC SWARM SIMULATION (MR-30) — Drone Formations in Shared Reference World Coordinates (N=16, R=5.5 m)", fontsize=12, fontweight="bold")
    f_names = [
        ("linear", "Linear Array"),
        ("circular", "Circular Ring + Ref"),
        ("grid", "2D Grid Lattice"),
        ("baseline_diverse", "Baseline-Diverse Disk"),
        ("adaptive_geom", "Adaptive Geometry (D_geom)"),
    ]
    for ax, (fk, ft) in zip(axes, f_names):
        pts = vis_payload["formation_centers"][fk]
        ax.scatter(pts[1:, 0], pts[1:, 1], c="#2563EB", s=45, label="Drone Cam 1..15")
        ax.scatter([pts[0, 0]], [pts[0, 1]], c="#DC2626", s=100, marker="*", label="Anchor Ref 0")
        ax.add_patch(patches.Circle((0, 0), 5.5, fill=False, edgecolor="#94A3B8", ls="--", lw=1.2))
        ax.set_xlim(-6.5, 6.5); ax.set_ylim(-6.5, 6.5); ax.set_aspect("equal")
        ax.set_title(ft, fontsize=9.5); ax.set_xlabel("X (m)"); ax.grid(alpha=0.3)
        if fk == "linear":
            ax.set_ylabel("Y (m)"); ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    p1 = vis_dir / "01_swarm_formations_and_shared_coordinates.png"; fig.savefig(p1, dpi=150); plt.close(fig); saved.append(p1.name)

    # 2. Sequential vs Synchronized Overlays & Ghost Detections (v=1.2 m/s)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5))
    fig.suptitle("SYNTHETIC SWARM SIMULATION (MR-30) — Sequential vs Synchronized Capture (v=1.2 m/s, 40% Occ)", fontsize=12, fontweight="bold")
    seq_v = vis_payload["seq_vs_sync"]["seq"]
    sync_v = vis_payload["seq_vs_sync"]["sync"]
    axes[0, 0].imshow(seq_v["rgb0"])
    _draw_boxes(axes[0, 0], seq_v["gt_boxes"], "#00FF66", lw=2.0, label="GT (t=0 ref)")
    _draw_boxes(axes[0, 0], seq_v["fusion_boxes"], "#F59E0B", lw=1.8, ls="--", label="Seq MV+MM")
    axes[0, 0].set_title("Sequential Single-Drone (16 views, 2.25 s) — RGB View 0")
    axes[0, 0].legend(fontsize=8, loc="lower right"); axes[0, 0].axis("off")

    axes[0, 1].imshow(seq_v["th0"], cmap="inferno", vmin=0, vmax=255)
    _draw_boxes(axes[0, 1], seq_v["gt_boxes"], "#00FF66", lw=2.0, label="GT (t=0 ref)")
    _draw_boxes(axes[0, 1], seq_v["mr25_boxes"], "#EF4444", lw=1.8, ls="--", label="Seq Thermal MV")
    axes[0, 1].set_title("Sequential Single-Drone — Thermal (Ghost Trail & Displacement)")
    axes[0, 1].legend(fontsize=8, loc="lower right"); axes[0, 1].axis("off")

    axes[1, 0].imshow(sync_v["rgb_int"])
    _draw_boxes(axes[1, 0], sync_v["gt_boxes"], "#00FF66", lw=2.0, label="GT (t=0 exact)")
    _draw_boxes(axes[1, 0], sync_v["loc_boxes"], "#38BDF8", lw=1.9, label="Sync Swarm Max-Loc (F3)")
    axes[1, 0].set_title("Synchronized 16-Drone Swarm (t=0.00 s) — Matched RGB Integral")
    axes[1, 0].legend(fontsize=8, loc="lower right"); axes[1, 0].axis("off")

    axes[1, 1].imshow(sync_v["th0"], cmap="inferno", vmin=0, vmax=255)
    _draw_boxes(axes[1, 1], sync_v["gt_boxes"], "#00FF66", lw=2.0, label="GT (t=0 exact)")
    _draw_boxes(axes[1, 1], sync_v["mr25_boxes"], "#10B981", lw=1.9, label="Sync Thermal Swarm")
    axes[1, 1].set_title("Synchronized 16-Drone Swarm — Thermal (Synchronized reference)")
    axes[1, 1].legend(fontsize=8, loc="lower right"); axes[1, 1].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    p2 = vis_dir / "02_sequential_vs_synchronized_and_ghosts.png"; fig.savefig(p2, dpi=150); plt.close(fig); saved.append(p2.name)

    # 3. Moving Trajectories (t=0 vs t=4.5 s) + Temporal Tracking Continuity
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle("SYNTHETIC SWARM SIMULATION (MR-30) — Straight & Turning Trajectories + Multi-Timestep Swarm Tracking", fontsize=12, fontweight="bold")
    tr_d = vis_payload["tracking_plot"]
    axes[0].imshow(tr_d["frame0_rgb"])
    cols_tr = ["#00FF66", "#38BDF8", "#F59E0B", "#EC4899"]
    for idx_t, path_px in enumerate(tr_d["gt_paths_px"]):
        pxs = [p[0] for p in path_px]; pys = [p[1] for p in path_px]
        axes[0].plot(pxs, pys, marker="o", ms=4, lw=2.0, color=cols_tr[idx_t % len(cols_tr)], label=f"Target {idx_t+1} GT Trajectory")
    axes[0].set_title("10-Step Episode Trajectories Through Canopy Occlusion"); axes[0].legend(fontsize=8); axes[0].axis("off")

    track_rows = [r for r in track_rows if "obs_IDF1" in r]
    t_names = [r["method_label"] for r in track_rows]
    xt = np.arange(len(t_names))
    axes[1].bar(xt - 0.18, [float(r["obs_IDF1"]) for r in track_rows], width=0.34, color="#2563EB", label="Observed IDF1")
    axes[1].bar(xt + 0.18, [float(r["obs_HOTA"]) for r in track_rows], width=0.34, color="#10B981", label="Observed HOTA")
    axes[1].set_xticks(xt); axes[1].set_xticklabels(t_names, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylim(0, 1.08); axes[1].set_ylabel("Tracking Score"); axes[1].set_title("Tracker Continuity (IDF1 & HOTA)")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    p3 = vis_dir / "03_moving_trajectories_and_tracking_continuity.png"; fig.savefig(p3, dpi=150); plt.close(fig); saved.append(p3.name)

    # 4. Recall & Ghost FPs vs Target Speed (0.0 -> 3.0 m/s)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    fig.suptitle("SYNTHETIC SWARM SIMULATION (MR-30) — Detection Recall & Motion Ghost FPs vs Target Velocity (40% Occ)", fontsize=12, fontweight="bold")
    spds = sorted({float(r["speed_mps"]) for r in vel_rows})
    arms_v = [
        ("seq_thermal_mv", "Sequential Thermal MV (M=1)", "#EF4444", "--"),
        ("swarm4_thermal_mv", "4-Drone Partial Sync Thermal (M=4)", "#F59E0B", "-."),
        ("sync_thermal_swarm", "Synchronized 16-Drone Thermal Swarm (M=16)", "#10B981", "-"),
        ("sync_mv_mm_max_recall", "Synchronized Swarm MV+MM (Max-Recall)", "#2563EB", "-"),
        ("motion_comp_dep_m1", "Motion-Compensated M=1 (Deployable)", "#7C3AED", ":"),
        ("motion_comp_ora_m1", "Motion-Compensated M=1 (ORACLE GT)", "#64748B", ":"),
    ]
    for ak, albl, acol, als in arms_v:
        f25 = [next((float(r["FROC25_0425"]) for r in vel_rows if r["arm"] == ak and abs(float(r["speed_mps"]) - s) < 1e-4), 0.0) for s in spds]
        gfp = [next((float(r["ghost_fp_per_img"]) for r in vel_rows if r["arm"] == ak and abs(float(r["speed_mps"]) - s) < 1e-4), 0.0) for s in spds]
        axes[0].plot(spds, f25, marker="o", lw=2.0, color=acol, ls=als, label=albl)
        axes[1].plot(spds, gfp, marker="s", lw=2.0, color=acol, ls=als, label=albl)
    axes[0].set_title("FROC25@0.425 vs Target Velocity"); axes[0].set_ylabel("FROC25@0.425"); axes[0].set_ylim(-0.03, 1.08)
    axes[1].set_title("Motion-Induced Ghost FP / image vs Velocity"); axes[1].set_ylabel("Ghost FP / image")
    for ax in axes:
        ax.set_xlabel("Target Speed (m/s)"); ax.grid(alpha=0.3); ax.legend(fontsize=7.8)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    p4 = vis_dir / "04_recall_and_ghosts_vs_target_speed.png"; fig.savefig(p4, dpi=150); plt.close(fig); saved.append(p4.name)

    # 5. Recall vs Drone Count (Fixed 16 Views vs Equal 0.45 s Duration)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    fig.suptitle("SYNTHETIC SWARM SIMULATION (MR-30) — Drone Count Scaling: Fixed 16-View Budget vs Equal 0.45 s Duration", fontsize=12, fontweight="bold")
    ms_fix = [1, 2, 4, 8, 16]
    for sys_k, slbl, col in [("thermal_mv", "Thermal Swarm MV", "#10B981"), ("mv_mm_max_recall", "Swarm MV+MM Max-Recall", "#2563EB"), ("mv_mm_max_loc", "Swarm MM->MV Max-Loc", "#EC4899")]:
        ymov = [next((float(r["FROC25_0425"]) for r in swarm_cfg_rows if r["comparison_mode"] == "fixed_16_views_moving_1p2" and r["system"] == sys_k and int(r["num_drones"]) == m), 0.0) for m in ms_fix]
        ystat = [next((float(r["FROC25_0425"]) for r in swarm_cfg_rows if r["comparison_mode"] == "fixed_16_views_static" and r["system"] == sys_k and int(r["num_drones"]) == m), 0.0) for m in ms_fix]
        axes[0].plot(ms_fix, ymov, marker="o", lw=2.2, color=col, ls="-", label=f"{slbl} (Moving 1.2 m/s)")
        axes[0].plot(ms_fix, ystat, marker="^", lw=1.6, color=col, ls="--", label=f"{slbl} (Static 0.0 m/s)")

    ms_eq = [1, 2, 4, 16]
    yeq_th = [next((float(r["FROC25_0425"]) for r in swarm_cfg_rows if r["comparison_mode"] == "equal_duration_0p45s_moving_1p2" and r["system"] == "thermal_mv" and int(r["num_drones"]) == m), 0.0) for m in ms_eq]
    yeq_mm = [next((float(r["FROC25_0425"]) for r in swarm_cfg_rows if r["comparison_mode"] == "equal_duration_0p45s_moving_1p2" and r["system"] == "mv_mm_max_recall" and int(r["num_drones"]) == m), 0.0) for m in ms_eq]
    xeq = np.arange(len(ms_eq))
    axes[1].bar(xeq - 0.17, yeq_th, width=0.33, color="#10B981", label="Thermal MV (Equal 0.45 s)")
    axes[1].bar(xeq + 0.17, yeq_mm, width=0.33, color="#2563EB", label="MV+MM Max-Recall (Equal 0.45 s)")
    axes[1].set_xticks(xeq); axes[1].set_xticklabels([f"M={m}\n({min(16, m*4 if m<16 else 16)} views)" for m in ms_eq])
    axes[0].set_title("Fixed 16-Image Budget (M=1..16 Drones)"); axes[0].set_xlabel("Drone Count (M)"); axes[0].set_xticks(ms_fix)
    axes[1].set_title("Equal-Duration Window (T=0.45 s, Moving 1.2 m/s)"); axes[1].set_xlabel("Swarm Configuration")
    for ax in axes:
        ax.set_ylabel("FROC25@0.425"); ax.set_ylim(-0.03, 1.08); ax.grid(alpha=0.3); ax.legend(fontsize=7.8)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    p5 = vis_dir / "05_recall_vs_drone_count_fixed_budget_and_equal_duration.png"; fig.savefig(p5, dpi=150); plt.close(fig); saved.append(p5.name)

    # 6. Synchronization Error Sensitivity (0 -> 300 ms Jitter)
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    fig.suptitle("SYNTHETIC SWARM SIMULATION (MR-30) — Sensitivity to Imperfect Synchronization (M=16, v=1.2 m/s)", fontsize=12, fontweight="bold")
    jits = sorted({int(r["sync_jitter_ms"]) for r in jit_rows})
    for sys_k, slbl, col, ls in [
        ("thermal_mv", "Thermal Swarm MV (FROC25)", "#10B981", "-"),
        ("mv_mm_max_recall", "Swarm MV+MM Max-Recall (FROC25)", "#2563EB", "-"),
        ("mv_mm_max_loc", "Swarm MM->MV Max-Loc (AP50)", "#EC4899", "--"),
    ]:
        metric_k = "AP50" if sys_k == "mv_mm_max_loc" else "FROC25_0425"
        vals = [next((float(r[metric_k]) for r in jit_rows if r["system"] == sys_k and int(r["sync_jitter_ms"]) == j), 0.0) for j in jits]
        ax.plot(jits, vals, marker="o", lw=2.2, color=col, ls=ls, label=slbl)
    ax.set_xlabel("Jitter bound (ms, negative offsets clipped to zero)"); ax.set_ylabel("Score")
    ax.set_ylim(-0.03, 1.08); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    p6 = vis_dir / "06_recall_and_ap50_vs_sync_jitter.png"; fig.savefig(p6, dpi=150); plt.close(fig); saved.append(p6.name)

    # 7. Formation & Aperture Blind-Spot Maps (occ=75%, R=2.0 vs 5.5 vs 9.0 m)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    fig.suptitle("SYNTHETIC SWARM SIMULATION (MR-30) — Swarm Aperture Radius & Formation Impact on Dense Canopy (75% Occ) Blind Spots", fontsize=12, fontweight="bold")
    for idx_r, rad in enumerate((2.0, 5.5, 9.0)):
        bm = vis_payload["aperture_clear_grids"][str(rad)]
        b_pct = 100.0 * float(np.mean(bm == 0))
        axes[idx_r].imshow((bm == 0).astype(float), cmap="Reds", vmin=0, vmax=1)
        axes[idx_r].set_title(f"R = {rad:.1f} m Blind Spots ({b_pct:.1f}%)"); axes[idx_r].axis("off")
    flbls = [r["formation"] for r in form_rows if r["system"] == "mv_mm_max_recall"]
    fclr = [float(r["oracle_clear_ge1"]) for r in form_rows if r["system"] == "mv_mm_max_recall"]
    f25f = [float(r["FROC25_0425"]) for r in form_rows if r["system"] == "mv_mm_max_recall"]
    xf = np.arange(len(flbls))
    axes[3].bar(xf - 0.17, fclr, width=0.33, color="#10B981", label="Oracle Clear >=1 Ray")
    axes[3].bar(xf + 0.17, f25f, width=0.33, color="#2563EB", label="FROC25@0.425")
    axes[3].set_xticks(xf); axes[3].set_xticklabels(flbls, rotation=28, ha="right", fontsize=8)
    axes[3].set_ylim(0, 1.05); axes[3].set_title("Formations @ 60% Occ"); axes[3].legend(fontsize=7.5); axes[3].grid(axis="y", alpha=0.3)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    p7 = vis_dir / "07_formation_and_aperture_visibility_blindspots.png"; fig.savefig(p7, dpi=150); plt.close(fig); saved.append(p7.name)

    # 8. Static vs Moving Thermal vs Multimodal Swarm (Systems A-G)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("SYNTHETIC SWARM SIMULATION (MR-30) — Systems A-G: Static vs Moving Targets & Multimodal Profiles", fontsize=12, fontweight="bold")
    c_lbls = [r["short_label"] for r in final_rows]
    xc = np.arange(len(c_lbls))
    axes[0].bar(xc - 0.17, [float(r["static_FROC25"]) for r in final_rows], width=0.34, color="#64748B", label="Static (0.0 m/s) FROC25")
    axes[0].bar(xc + 0.17, [float(r["moving_FROC25"]) for r in final_rows], width=0.34, color="#2563EB", label="Moving (1.2 m/s) FROC25")
    axes[1].bar(xc - 0.17, [float(r["pooled_AP50"]) for r in final_rows], width=0.34, color="#EC4899", label="Pooled AP50")
    axes[1].bar(xc + 0.17, [float(r["pooled_FROC25"]) for r in final_rows], width=0.34, color="#10B981", label="Pooled FROC25@0.425")
    axes[0].set_title("Static vs Walking (1.2 m/s) Recall@0.425"); axes[1].set_title("Pooled Localization (AP50) vs Recall (FROC25)")
    for ax in axes:
        ax.set_xticks(xc); ax.set_xticklabels(c_lbls, rotation=28, ha="right", fontsize=8)
        ax.set_ylim(0, 1.08); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8.5)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    p8 = vis_dir / "08_static_vs_moving_thermal_vs_multimodal_swarm.png"; fig.savefig(p8, dpi=150); plt.close(fig); saved.append(p8.name)

    # 9. Moving High-Altitude 2x2 SAHI & Moving Environmental Stress
    fig, ax = plt.subplots(figsize=(12, 5.2))
    fig.suptitle("SYNTHETIC SWARM SIMULATION (MR-30) — High-Altitude (50 m) Moving 2x2 SAHI & Environmental Stress", fontsize=12, fontweight="bold")
    s_lbls = [f"{r['condition']}\n{r['arm_label']}" for r in sahi_rows]
    xs = np.arange(len(s_lbls))
    ax.bar(xs - 0.18, [float(r["FROC25_0425"]) for r in sahi_rows], width=0.34, color="#2563EB", label="FROC25@0.425")
    ax.bar(xs + 0.18, [float(r["AP50"]) for r in sahi_rows], width=0.34, color="#EC4899", label="AP50")
    ax.set_xticks(xs); ax.set_xticklabels(s_lbls, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Score"); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    p9 = vis_dir / "09_high_altitude_sahi_and_env_stress_swarm.png"; fig.savefig(p9, dpi=150); plt.close(fig); saved.append(p9.name)

    # 10. Official Zenodo 7472380 vs Internal MR-30 Supervised Swarm Comparison
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.suptitle("OFFICIAL ZENODO 7472380 (NATHAN ET AL. 2023) vs INTERNAL MR-30 SUPERVISED SWARM PROTOCOL", fontsize=11.5, fontweight="bold")
    ax.axis("off")
    txt = (
        "OFFICIAL ZENODO 7472380 (10.86 GiB, Accept-Ranges: None, Not Auto-Downloaded):\n"
        "  • 9 scenarios (1 seq, 10-cam parallel, 3/5/10 PSO drones, density 300/400/500, linear/circular motion)\n"
        "  • Engine: Three.js WebGL + Selenium + Windows C++/Python 3.7 pyaos.lfr (non-runnable on macOS ARM64)\n"
        "  • Detector & Metric: Unsupervised Reed-Xiaoli (RX thr=0.9998) + PSO metric_area (NO COCO bbox GT)\n\n"
        "INTERNAL MR-30 VOLUMETRIC SWARM EXTENSION (SYNTHETIC, SUPERVISED RGB+THERMAL):\n"
        "  • Reuses MR-22/MR-29 paired 3D volumetric RGB+Thermal rendering with calibrated 3D person GTs\n"
        "  • Evaluates 6 fixed SHA-256 checkpoints (DINOv3 DinoUNet Pseudo + LoRA/Frozen FCOS Full-MVR + YOLO11s)\n"
        "  • Isolates Drone Count M={1,2,4,8,16}, Equal Duration, Jitter (0-300 ms), 7 Formations & ByteTrack-inspired MOT\n"
        "  • Fair Protocol Separation: Official RX anomaly area metrics are NEVER mixed with supervised COCO/SAR AP"
    )
    ax.text(0.03, 0.5, txt, fontsize=10, va="center", family="monospace", bbox=dict(boxstyle="round,pad=0.8", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    p10 = vis_dir / "10_official_zen7472380_vs_internal_mr30_summary.png"; fig.savefig(p10, dpi=150); plt.close(fig); saved.append(p10.name)
    return saved


# ---------------------------------------------------------------------------
# Cumulative Workbook Extension (75 -> 77 Sheets)
# ---------------------------------------------------------------------------


def extend_workbook_75_to_77(
    src_wb: Path,
    dst_wb: Path,
    *,
    official_rows: Sequence[Mapping[str, Any]],
    final_rows: Sequence[Mapping[str, Any]],
    swarm_cfg_rows: Sequence[Mapping[str, Any]],
    vel_rows: Sequence[Mapping[str, Any]],
    jit_rows: Sequence[Mapping[str, Any]],
    form_rows: Sequence[Mapping[str, Any]],
    ap_rows: Sequence[Mapping[str, Any]],
    track_rows: Sequence[Mapping[str, Any]],
    sahi_rows: Sequence[Mapping[str, Any]],
    env_rows: Sequence[Mapping[str, Any]],
    pair_rows: Sequence[Mapping[str, Any]],
    calibration_rows: Sequence[Mapping[str, Any]],
    visibility_rows: Sequence[Mapping[str, Any]],
) -> int:
    wb = load_workbook(src_wb)
    for sh in ("MR30_Swarm_Sync_Motion", "MR30_Form_Track_SAHI_Audit"):
        if sh in wb.sheetnames:
            raise ValueError(f"Unexpected source sheet {sh}")

    hdr_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    hdr_font = Font(bold=True, color="FFFFFF")
    sec_font = Font(bold=True, size=11, color="1E3A5F")

    def _append_section(ws: Any, title: str, rows: Sequence[Mapping[str, Any]]) -> None:
        if ws.max_row > 1:
            ws.append([])
        ws.append([title])
        ws.cell(ws.max_row, 1).font = sec_font
        if not rows:
            return
        cols = list(rows[0].keys())
        ws.append(cols)
        for ci in range(1, len(cols) + 1):
            c = ws.cell(ws.max_row, ci)
            c.fill = hdr_fill
            c.font = hdr_font
        for r in rows:
            ws.append([r.get(k, "") for k in cols])

    ws1 = wb.create_sheet("MR30_Swarm_Sync_Motion")
    _append_section(ws1, "SYNTHETIC SWARM SIMULATION — Final Candidate Comparison (Systems A-G, Static + Moving)", final_rows)
    _append_section(ws1, "SYNTHETIC SWARM SIMULATION — Fixed 16-View vs Equal-Duration Drone Count Scaling", swarm_cfg_rows)
    _append_section(ws1, "SYNTHETIC SWARM SIMULATION — Target Velocity (0-3 m/s), Turning & Motion Compensation", vel_rows)
    _append_section(ws1, "SYNTHETIC SWARM SIMULATION — Camera Synchronization Jitter Sensitivity (0-300 ms)", jit_rows)

    ws2 = wb.create_sheet("MR30_Form_Track_SAHI_Audit")
    _append_section(ws2, "OFFICIAL DATASET AUDIT — Zenodo 7472380 Drone Swarms + Nathan et al. (2023/2024)", official_rows)
    _append_section(ws2, "SYNTHETIC SWARM SIMULATION — Swarm Formation & Physical Visibility Comparison (60% Occ)", form_rows)
    _append_section(ws2, "SYNTHETIC SWARM SIMULATION — Aperture Radius (2.0 / 5.5 / 9.0 m) vs Dense Canopy (60-85%)", ap_rows)
    _append_section(ws2, "SYNTHETIC SWARM SIMULATION — Multi-Timestep Temporal Tracking & IAOS Comparison", track_rows)
    _append_section(ws2, "SYNTHETIC SWARM SIMULATION — Moving High-Altitude 2x2 SAHI & Environmental Interactions", sahi_rows)
    _append_section(ws2, "SYNTHETIC SWARM SIMULATION — Moving Environmental Stress Summary (Rocks & Hot 310 K)", env_rows)

    _append_section(ws2, "Geometric visibility and blind spots", visibility_rows)
    _append_section(ws2, "Pair-specific calibration at 0.425 FP/image", calibration_rows)
    _append_section(ws2, "Matched RGB and thermal alternatives", pair_rows)
    dst_wb.parent.mkdir(parents=True, exist_ok=True)
    if len(wb.sheetnames) != 77 or dst_wb.exists():
        raise ValueError("Expected 75 source sheets and a new destination")
    for ws in (ws1, ws2):
        ws.freeze_panes = "B3"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(58, max(14, max(len(str(c.value or "")) for c in col) + 2))
    wb.save(dst_wb)
    return len(wb.sheetnames)


# ---------------------------------------------------------------------------
# Main Execution Orchestrator
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MR-30 AOS Drone Swarm Simulation Benchmark")
    p.add_argument("--data-root", type=str, default=None, help="External LogXY root containing outputs/, models/, .venv-yolo")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "mps", "cuda", "cpu"))
    p.add_argument("--seed", type=int, default=30261213)
    add_wandb_arguments(p)
    return p.parse_args()


def _write_csv(path, rows):
    """Preserve completed exports on a cache resume, including their timestamps."""
    import tempfile
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        _write_table(staged, rows)
        if path.exists():
            if path.read_bytes() != staged.read_bytes():
                raise FileExistsError(f"Different export already exists at {path}")
        else:
            staged.rename(path)


def _resume_views(infer, checkpoint, items, device, path, **kwargs):
    """Reuse identical frames and persist independent batches before merging."""
    import hashlib
    if path.exists() or len(items) < 2:
        return infer(checkpoint, items, device, path, **kwargs)
    unique, aliases = {}, {}
    for key, frame in items:
        digest = (frame.shape, frame.dtype.str, hashlib.sha256(frame.tobytes()).digest())
        if key in aliases:
            raise ValueError(f"Duplicate cache key {key}")
        aliases[key] = unique.setdefault(digest, (key, frame))[0]
    frames = list(unique.values())
    preds, elapsed, peak = {}, 0., 0.
    for i in range(0, len(frames), 256):
        chunk = frames[i:i+256]
        part = path.with_suffix(f".{i}.json")
        result = infer(checkpoint, chunk, device, part, **kwargs)
        if set(result[0]) != {k for k, _ in chunk}:
            raise ValueError(f"Incomplete prediction shard {part}")
        preds.update(result[0])
        elapsed += result[1] * len(chunk)
        if len(result) == 3:
            peak = max(peak, result[2])
        print(f"    {path.stem}: {len(preds)}/{len(frames)} unique images", flush=True)
    latency = elapsed / len(frames)
    payload = dict(predictions={k: preds[v] for k, v in aliases.items()},
                   mean_latency_ms=latency, ms_per_image=latency, peak_mem_mb=peak)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(payload))
    tmp.rename(path)
    return infer(checkpoint, [], device, path, **kwargs)


def main() -> None:
    args = parse_args()
    assert_mr30_split_allowed("synthetic_swarm_cal")
    assert_mr30_split_allowed("synthetic_swarm_eval")

    t_start = time.perf_counter()
    paths = ProjectPaths.from_environment(root=_REPO_ROOT)
    data_root = Path(args.data_root).expanduser().resolve() if args.data_root else paths.data.parent
    device = _resolve_device(args.device)
    yolo_py = data_root / ".venv-yolo" / "bin" / "python"

    out_root = data_root / "outputs" / "mr30_aos_drone_swarm_simulation"
    cache_dir = out_root / "cache"
    vis_dir = out_root / "visualizations"
    mr29_cache_dir = data_root / "outputs" / "mr29_multiview_multimodal_simulation" / "cache"
    repo_bench_dir = _REPO_ROOT / "docs" / "benchmarks" / "mr30_aos_drone_swarm_simulation_20261213"
    for d in (out_root, cache_dir, vis_dir, repo_bench_dir):
        d.mkdir(parents=True, exist_ok=True)

    if (out_root / "LogXY_Benchmark_20261213_mr30.xlsx").exists() or (repo_bench_dir / "mr30_summary.json").exists():
        raise FileExistsError("MR-30 workbook or summary already exists")
    print(f"=== MR-30 AOS Drone Swarm Simulation (device={device}) ===", flush=True)
    ckpts = _verify_all_checkpoints(data_root)
    print(f"[0] Verified {len(ckpts)} fixed SHA-256 checkpoints (zero retraining).", flush=True)

    units = build_mr30_units(seed_base=args.seed)
    wcfg = wandb_config_from_args(args)
    if wcfg.mode != "online" or device.type != "mps" or args.seed != 30261213:
        raise ValueError("MR-30 requires online tracking, MPS and the fixed cache seed")
    tracker = ExperimentTracker.start(
        wcfg, config={"work_item": "MR-30", "device": str(device), "n_units": len(units),
                      "seed": args.seed, "synthetic_domain": True, "retraining": False},
        job_type="evaluation",
    )
    if not tracker.run_id or tracker._run.settings.mode != "online":
        raise RuntimeError("Online W&B required before calibration")

    # 1. Official Swarm Dataset Inventory (CSV #1)
    official_rows = official_aos_swarm_dataset_audit()
    audit_csv = repo_bench_dir / "mr30_official_swarm_dataset_audit.csv"
    _write_csv(audit_csv, official_rows)
    print(f"[1] Audited official Zenodo 7472380 swarm dataset ({len(official_rows)} rows; 10.86 GiB NOT downloaded).", flush=True)

    # 2. Calibration setup (reusing MR-29's exact 12 calibration scenes + cached predictions!)
    cal_specs_29, _ = build_mr29_design(seed_base=20261213)
    cal_ids: list[str] = []
    cal_scene_objs: dict[str, PairedRGBThermalScene] = {}
    cal_gts: list[EvaluationGroundTruth] = []
    cal_gts_by_id: dict[str, list[EvaluationGroundTruth]] = {}
    for i, sp in enumerate(cal_specs_29):
        sid = f"cal_{i:02d}_{sp['regime']}"
        cal_ids.append(sid)
        ps = generate_paired_rgb_thermal_scene(
            scene_id=sid, seed=int(sp["seed"]), target_occ_nominal=float(sp.get("occ", 0.40)),
            num_views=16, num_persons=int(sp.get("num_persons", 3)),
            include_non_person_anomaly=bool(sp.get("warm_rocks", False)), img_w=512, img_h=512,
        )
        cal_scene_objs[sid] = ps
        gs = [EvaluationGroundTruth(sid, b["target_id"], b["box_xyxy"]) for b in project_paired_person_boxes(ps, view_idx=0)]
        cal_gts_by_id[sid] = gs
        cal_gts.extend(gs)

    mr29_th_cal = json.loads((mr29_cache_dir / "th_dino_unet_pseudo_all_views.json").read_text())["predictions"]
    mr29_rgb_cal = json.loads((mr29_cache_dir / "rgb_lora_mvr_all_views.json").read_text())["predictions"]
    mr29_rgb_int_cal = json.loads((mr29_cache_dir / "rgb_lora_mvr_integrals.json").read_text())["predictions"]

    expected = {f"{sid}__v{vi:02d}" for sid in cal_ids for vi in range(16)}
    if not (expected <= mr29_th_cal.keys() and expected <= mr29_rgb_cal.keys()
            and set(cal_ids) <= mr29_rgb_int_cal.keys()):
        raise ValueError("Incomplete MR-29 calibration cache")
    if {sp["seed"] for sp in cal_specs_29} & ({u["seed"] for u in units} | {args.seed+9000, args.seed+9073}):
        raise ValueError("Calibration seed overlap")

    # Fit score calibrators strictly on MR-29's 12 calibration scenes
    cal_th_mv_map: dict[str, list[dict[str, Any]]] = {}
    for sid in cal_ids:
        sc = cal_scene_objs[sid].base_scene
        Ms = np.stack(sc.Ms_used, axis=0)
        per_th = {
            vi: [EvaluationPrediction(sid, list(d["box"]), float(d["confidence"])) for d in mr29_th_cal.get(f"{sid}__v{vi:02d}", [])]
            for vi in range(sc.num_views)
        }
        fused, _, _ = run_canonical_mr25_exact(
            per_th, view_indices=list(range(sc.num_views)), extrinsics_m3x4=Ms, ref_index=0, K=sc.K,
            distance_d=sc.altitude_m, tilt_x_deg=0.0, tilt_y_deg=0.0, image_id=sid,
            source_conf_floor=0.50, single_view_rescue_conf=0.995,
        )
        cal_th_mv_map[sid] = [{"box": list(p.box), "confidence": float(p.confidence)} for p in fused]

    th_calibrator = fit_modality_score_calibrator(cal_th_mv_map, cal_gts_by_id, cal_ids, iou_threshold=0.25)
    rgb_calibrator = fit_modality_score_calibrator({sid: mr29_rgb_cal.get(f"{sid}__v00", []) for sid in cal_ids}, cal_gts_by_id, cal_ids, iou_threshold=0.25)
    rgb_int_calibrator = fit_modality_score_calibrator({sid: mr29_rgb_int_cal.get(sid, []) for sid in cal_ids}, cal_gts_by_id, cal_ids, iou_threshold=0.25)

    cal_sched = build_swarm_observation_schedule(num_drones=16, total_views=16, dt_round_s=0.15, sync_jitter_s=0.0)
    cal_fused_by_unit: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for sid in cal_ids:
        th_vp = {vi: mr29_th_cal.get(f"{sid}__v{vi:02d}", []) for vi in range(16)}
        rgb_vp = {vi: mr29_rgb_cal.get(f"{sid}__v{vi:02d}", []) for vi in range(16)}
        cal_fused_by_unit[sid] = _fuse_view_subset_for_unit(
            cal_scene_objs[sid], cal_sched, th_vp, rgb_vp, mr29_rgb_int_cal.get(sid, []),
            unit_id=sid, th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
        )

    cal_sys_maps = {
        "rgb_single": {sid: cal_fused_by_unit[sid]["rgb_single"] for sid in cal_ids},
        "thermal_single": {sid: cal_fused_by_unit[sid]["thermal_single"] for sid in cal_ids},
        "thermal_mv": {sid: cal_fused_by_unit[sid]["thermal_mv"] for sid in cal_ids},
        "single_rgbt": {sid: cal_fused_by_unit[sid]["single_rgbt"] for sid in cal_ids},
        "mv_mm_max_recall": {sid: cal_fused_by_unit[sid]["mv_mm_max_recall"] for sid in cal_ids},
        "mv_mm_wbf": {sid: cal_fused_by_unit[sid]["mv_mm_wbf"] for sid in cal_ids},
        "mv_mm_max_loc": {sid: cal_fused_by_unit[sid]["mv_mm_max_loc"] for sid in cal_ids},
    }
    cal_thrs = _calibrate_system_thresholds(cal_sys_maps, cal_gts, cal_ids, fp_budget=0.425)
    print("[2] Calibrated operating thresholds (<=0.425 FP/img on 12 cal scenes):", {k: (v["threshold"], v["cal_r25"], v["cal_fp25"]) for k, v in cal_thrs.items()}, flush=True)

    if any(t["cal_fp25"] > 0.425 for t in cal_thrs.values()):
        raise ValueError("Primary calibration exceeded 0.425 FP/image")
    # 3. Build all MR-30 evaluation units + 2 multi-timestep tracking episodes

    print(f"[3] Preparing {len(units)} swarm evaluation units + 2 10-step tracking episodes ...", flush=True)

    unit_scenes: dict[str, PairedRGBThermalScene] = {}
    unit_scheds: dict[str, SwarmSchedule] = {}
    unit_gts: dict[str, list[EvaluationGroundTruth]] = {}
    unit_ora: dict[str, dict[str, Any]] = {}
    unit_dep_cov: dict[str, dict[str, Any]] = {}

    th_cache_path = cache_dir / "mr30_th_pseudo_views.json"
    rgb_cache_path = cache_dir / "mr30_rgb_lora_views.json"
    int_cache_path = cache_dir / "mr30_rgb_lora_integrals.json"
    cov_cache_path = cache_dir / "mr30_coverage_meta.json"
    need_render = not (th_cache_path.is_file() and rgb_cache_path.is_file() and int_cache_path.is_file())

    th_view_items: list[tuple[str, np.ndarray]] = []
    rgb_view_items: list[tuple[str, np.ndarray]] = []
    rgb_int_items: list[tuple[str, np.ndarray]] = []
    raw_vis_frames: dict[str, dict[str, Any]] = {}
    aperture_clear_samples: dict[str, np.ndarray] = {}

    t_r0 = time.perf_counter()
    for ui, u in enumerate(units):
        uid = u["unit_id"]
        ps0 = generate_paired_rgb_thermal_scene(
            scene_id=uid, seed=int(u["seed"]), target_occ_nominal=float(u["occ"]),
            altitude_m=float(u["alt"]), fov_deg=float(u["fov"]), aperture_radius_m=float(u["R"]),
            num_views=int(u["N"]), num_persons=int(u["num_persons"]), person_pose=str(u["pose"]),
            person_contrast=str(u["contrast"]), ambient_temp_k=float(u["temp_k"]),
            tree_top_temp_k=float(u["tree_temp_k"]), moving_speed_mps=float(u["speed"]),
            include_non_person_anomaly=bool(u["warm_rocks"]), img_w=512, img_h=512,
        )
        ps = apply_formation_to_scene(ps0, formation=str(u["formation"]), num_views=int(u["N"]), aperture_radius_m=float(u["R"]))
        sched = build_swarm_observation_schedule(
            num_drones=int(u["M"]), total_views=int(u["N"]), dt_round_s=0.15, sync_jitter_s=float(u["jitter_s"]), seed=int(u["seed"]),
        )
        unit_scenes[uid] = ps
        unit_scheds[uid] = sched
        gts = [
            EvaluationGroundTruth(uid, b["target_id"], b["box_xyxy"])
            for b in project_person_boxes_at_timestamp(ps, timestamp_s=sched.ref_timestamp_s, view_idx=0, trajectory_mode=str(u["traj"]))
        ]
        unit_gts[uid] = gts

        # Compute oracle coverage cleanly (fast vector ray cast)
        ora = compute_oracle_and_simple_coverage(ps.base_scene, grid_n=20)
        unit_ora[uid] = ora
        if u["group"] == "stage3_aperture" and u["rep"] == 0 and abs(u["occ"] - 0.75) < 1e-4:
            aperture_clear_samples[f"{u['R']:.1f}"] = ora["oracle_clear_count"]
        elif u["label"] == "form_baseline_diverse_occ60" and u["rep"] == 0:
            pass

        is_vis_u = (u["rep"] == 0 and u["label"] in ("mv12_M01_seq", "mv12_M16_sync"))
        if need_render or is_vis_u:
            rend = render_scheduled_swarm_views(ps, sched, trajectory_mode=str(u["traj"]))
            th_vs = rend["thermal_views"]
            rgb_vs = rend["rgb_views"]
            Ms_used = np.stack(ps.base_scene.Ms_used, axis=0)
            rgb_int = render_matched_rgb_integral_frame(
                [rgb_vs[vi] for vi in range(int(u["N"]))], Ms_used, ref_local_idx=0, K=ps.base_scene.K,
                distance_d=ps.base_scene.altitude_m, tilt_x_deg=0.0, tilt_y_deg=0.0, device=device,
            )
            if u["group"] == "stage3_formation":
                dep = estimate_deployable_coverage_and_uncertainty(ps.base_scene, th_vs, view_indices=list(range(int(u["N"]))), grid_n=20)
                unit_dep_cov[uid] = evaluate_deployable_vs_oracle_blindspots(ora, dep, risk_threshold=0.50)

            for vi in range(int(u["N"])):
                vk = f"{uid}__v{vi:02d}"
                th_view_items.append((vk, _to_u8(th_vs[vi])))
                rgb_view_items.append((vk, rgb_vs[vi]))
            rgb_int_items.append((uid, rgb_int))

            if is_vis_u:
                raw_vis_frames[u["label"]] = {"uid": uid, "rgb0": rgb_vs[0].copy(), "th0": _to_u8(th_vs[0]), "rgb_int": rgb_int.copy(), "gt_boxes": [g.box for g in gts]}

        if (ui + 1) % 25 == 0 or (ui + 1) == len(units):
            print(f"    prepared {ui + 1}/{len(units)} swarm units ({time.perf_counter() - t_r0:.1f}s)", flush=True)

    # Also prepare 2 multi-timestep tracking episodes (T=10 steps, dt_step=0.50s -> 5.0s each)
    # Episode has: person 1 (moving straight 1.2 m/s), person 2 (straight 1.2 m/s), person 3 (stationary 0.0 m/s)
    track_episodes: list[dict[str, Any]] = []
    tr_th_cache_path = cache_dir / "mr30_tracking_th_views.json"
    tr_rgb_cache_path = cache_dir / "mr30_tracking_rgb_views.json"
    tr_int_cache_path = cache_dir / "mr30_tracking_rgb_ints.json"
    need_tr_render = not (tr_th_cache_path.is_file() and tr_rgb_cache_path.is_file() and tr_int_cache_path.is_file())
    tr_th_items: list[tuple[str, np.ndarray]] = []
    tr_rgb_items: list[tuple[str, np.ndarray]] = []
    tr_int_items: list[tuple[str, np.ndarray]] = []
    iaos_seq_frames: dict[str, list[np.ndarray]] = {}
    first_ep_gt_paths: list[list[tuple[float, float]]] = []
    first_ep_rgb0: np.ndarray | None = None

    for ep_i in range(2):
        ep_seed = int(args.seed) + 9000 + ep_i * 73
        ep_id = f"tr_ep{ep_i}"
        ps_ep = generate_paired_rgb_thermal_scene(
            scene_id=ep_id, seed=ep_seed, target_occ_nominal=0.45, altitude_m=35.0, fov_deg=50.0,
            aperture_radius_m=5.5, num_views=16, num_persons=3, person_pose="lying", moving_speed_mps=1.2, img_w=512, img_h=512,
        )
        # Set person index 2 to stationary (0 m/s) so tracking must handle BOTH moving & stationary targets!
        new_ext = []
        p_idx = 0
        for t in ps_ep.targets_ext:
            if t.is_person:
                if p_idx == 2:
                    new_ext.append(replace(t, vx_mps=0.0, vy_mps=0.0))
                else:
                    new_ext.append(t)
                p_idx += 1
            else:
                new_ext.append(t)
        ps_ep = replace(ps_ep, targets_ext=new_ext)
        sched_sync = build_swarm_observation_schedule(num_drones=16, total_views=16, dt_round_s=0.15)
        sched_seq = build_swarm_observation_schedule(num_drones=1, total_views=16, dt_round_s=0.15)
        Ms_used = np.stack(ps_ep.base_scene.Ms_used, axis=0)

        gt_per_frame: list[list[dict[str, Any]]] = []
        ep_frames_th0: list[np.ndarray] = []
        ep_paths_tmp: list[list[tuple[float, float]]] = [[], [], []]

        for step_t in range(10):
            t_off = float(step_t) * 0.50
            bxs_t = project_person_boxes_at_timestamp(ps_ep, timestamp_s=t_off, view_idx=0, trajectory_mode="straight")
            f_gts = []
            for bi, bx in enumerate(bxs_t):
                b = bx["box_xyxy"]
                if ep_i == 0 and bi < 3:
                    ep_paths_tmp[bi].append((0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])))
                f_gts.append({"box": b, "track_id": int(bx["target_id"]), "is_moving": bool(bi < 2), "visible": True})
            gt_per_frame.append(f_gts)

            if need_tr_render or not (cache_dir / f"iaos_{ep_id}.json").exists() or (ep_i == 0 and step_t == 0):
                r_sync = render_scheduled_swarm_views(ps_ep, sched_sync, base_time_offset_s=t_off)
                if need_tr_render:
                    r_seq = render_scheduled_swarm_views(ps_ep, sched_seq, base_time_offset_s=t_off)
                ep_frames_th0.append(r_sync["thermal_views"][0])
                if ep_i == 0 and step_t == 0:
                    first_ep_rgb0 = r_sync["rgb_views"][0].copy()
                if need_tr_render:
                    # Save sync views (t_off) & seq views (t_off + sched_seq)
                    for mode_tag, r_obj in (("sync", r_sync), ("seq", r_seq)):
                        for vi in range(16):
                            vk = f"{ep_id}__{mode_tag}__t{step_t:02d}__v{vi:02d}"
                            tr_th_items.append((vk, _to_u8(r_obj["thermal_views"][vi])))
                            tr_rgb_items.append((vk, r_obj["rgb_views"][vi]))
                    rgb_int_t = render_matched_rgb_integral_frame(
                        [r_sync["rgb_views"][vi] for vi in range(16)], Ms_used, ref_local_idx=0, K=ps_ep.base_scene.K,
                        distance_d=ps_ep.base_scene.altitude_m, tilt_x_deg=0.0, tilt_y_deg=0.0, device=device,
                    )
                    tr_int_items.append((f"{ep_id}__sync__t{step_t:02d}", rgb_int_t))

        if ep_i == 0:
            first_ep_gt_paths = ep_paths_tmp
        if ep_frames_th0:
            iaos_seq_frames[ep_id] = ep_frames_th0
        track_episodes.append({"ep_id": ep_id, "scene": ps_ep, "sched_sync": sched_sync, "sched_seq": sched_seq, "gt_per_frame": gt_per_frame})

    if cov_cache_path.is_file():
        unit_dep_cov = json.loads(cov_cache_path.read_text())
    elif unit_dep_cov:
        cov_cache_path.write_text(json.dumps(unit_dep_cov), encoding="utf-8")

    # 4. Run cached fixed-checkpoint inference on all MR-30 swarm units & tracking frames
    print(f"[4] Running cached fixed-checkpoint inference ({len(th_view_items)} unit views + {len(tr_th_items)} tracking views) ...", flush=True)
    th_all, lat_th = _resume_views(_run_dino_unet_pseudo_cached, Path(ckpts["dino_unet_pseudo_16c7"]["path"]), th_view_items, device, th_cache_path)
    rgb_all, lat_rgb, _ = _resume_views(_run_mvr_rgb_on_images, Path(ckpts["rgb_lora_full_mvr"]["path"]), rgb_view_items, device, rgb_cache_path)
    rgb_int_all, _, _ = _resume_views(_run_mvr_rgb_on_images, Path(ckpts["rgb_lora_full_mvr"]["path"]), rgb_int_items, device, int_cache_path)

    tr_th_all, _ = _resume_views(_run_dino_unet_pseudo_cached, Path(ckpts["dino_unet_pseudo_16c7"]["path"]), tr_th_items, device, tr_th_cache_path)
    tr_rgb_all, _, _ = _resume_views(_run_mvr_rgb_on_images, Path(ckpts["rgb_lora_full_mvr"]["path"]), tr_rgb_items, device, tr_rgb_cache_path)
    tr_int_all, _, _ = _resume_views(_run_mvr_rgb_on_images, Path(ckpts["rgb_lora_full_mvr"]["path"]), tr_int_items, device, tr_int_cache_path)

    for mapping, keys in (
        (th_all, {f"{s}__v{i:02d}" for s in unit_scenes for i in range(16)}),
        (rgb_all, set(th_all)), (rgb_int_all, set(unit_scenes)),
        (tr_th_all, {f"tr_ep{e}__{mode}__t{t:02d}__v{i:02d}" for e in range(2)
                     for mode in ("seq", "sync") for t in range(10) for i in range(16)}),
        (tr_rgb_all, set(tr_th_all)),
        (tr_int_all, {f"tr_ep{e}__sync__t{t:02d}" for e in range(2) for t in range(10)}),
    ):
        if mapping.keys() != keys:
            raise ValueError("MR-30 prediction cache key mismatch")

    # Compute Fused Predictions for every unit (Systems A-H)
    unit_fused: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for u in units:
        uid = u["unit_id"]
        ps = unit_scenes[uid]
        sched = unit_scheds[uid]
        th_vp = {vi: th_all.get(f"{uid}__v{vi:02d}", []) for vi in range(int(u["N"]))}
        rgb_vp = {vi: rgb_all.get(f"{uid}__v{vi:02d}", []) for vi in range(int(u["N"]))}
        unit_fused[uid] = _fuse_view_subset_for_unit(
            ps, sched, th_vp, rgb_vp, rgb_int_all.get(uid, []),
            unit_id=uid, th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
            trajectory_mode=str(u["traj"]),
        )

    # Save visual overlay boxes for Figure 2
    for lbl_v, m_k in [("mv12_M01_seq", "mv_mm_max_recall"), ("mv12_M16_sync", "mv_mm_max_recall")]:
        if lbl_v in raw_vis_frames:
            uid = raw_vis_frames[lbl_v]["uid"]
            raw_vis_frames[lbl_v]["mr25_boxes"] = [d["box"] for d in unit_fused[uid]["thermal_mv"] if d["confidence"] >= cal_thrs["thermal_mv"]["threshold"]]
            raw_vis_frames[lbl_v]["fusion_boxes"] = [d["box"] for d in unit_fused[uid][m_k] if d["confidence"] >= cal_thrs[m_k]["threshold"]]
            raw_vis_frames[lbl_v]["loc_boxes"] = [d["box"] for d in unit_fused[uid]["mv_mm_max_loc"] if d["confidence"] >= cal_thrs["mv_mm_max_loc"]["threshold"]]

    # Helper to evaluate a list of unit_ids cleanly
    def _eval_unit_group(sids: Sequence[str], sys_key: str, *, custom_map: Mapping[str, list[dict[str, Any]]] | None = None, custom_thr: float | None = None, prefix: int = 16) -> dict[str, Any]:
        gts_g = [g for s in sids for g in unit_gts[s]]
        pmap = custom_map if custom_map is not None else {s: unit_fused[s][sys_key] for s in sids}
        thr = float(custom_thr) if custom_thr is not None else cal_thrs[sys_key if sys_key in cal_thrs else "thermal_mv"]["threshold"]
        m = _sar_summary(gts_g, pmap, sids, thr=thr)
        schedules = {s: replace(unit_scheds[s], observations=unit_scheds[s].observations[:prefix]) for s in sids}
        g = _aggregate_ghost_metrics(unit_scenes, schedules, pmap, sids, thr=thr, traj_mode_by_sid={s: next(u["traj"] for u in units if u["unit_id"] == s) for s in sids})
        return {**m, **g, "threshold": thr}

    # 5. Generate Stage 2 CSVs: Swarm Config, Sequential vs Synchronized, Drone Count Analysis
    print("[5] Exporting Stage 2-4 CSV benchmarks (Swarm Count, Formations, Aperture, Velocity, Jitter, Ghosts) ...", flush=True)
    swarm_cfg_rows: list[dict[str, Any]] = []
    seq_sync_rows: list[dict[str, Any]] = []
    drone_count_rows: list[dict[str, Any]] = []

    def _subset_fused_map(base_label: str, sub_views: Sequence[int], *, dt_r: float = 0.15, n_d: int = 1) -> dict[str, dict[str, list[dict[str, Any]]]]:
        # Subset views on fixed static/moving scene predictions to isolate N vs M cleanly!
        sub_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for rep in range(3):
            uid = f"u_{base_label}_r{rep}"
            ps = unit_scenes[uid]
            sub_sc = build_swarm_observation_schedule(num_drones=n_d, total_views=len(sub_views), dt_round_s=dt_r, sync_jitter_s=0.0)
            # Re-map observation indices cleanly to actual sub_views
            th_vp = {idx_s: th_all.get(f"{uid}__v{vi:02d}", []) for idx_s, vi in enumerate(sub_views)}
            rgb_vp = {idx_s: rgb_all.get(f"{uid}__v{vi:02d}", []) for idx_s, vi in enumerate(sub_views)}
            # Adjust Ms_used to sub_views indices
            Ms_sub = [ps.base_scene.Ms_used[vi] for vi in sub_views]
            Mt_sub = [ps.base_scene.Ms_true[vi] for vi in sub_views]
            ps_sub = replace(ps, base_scene=replace(ps.base_scene, num_views=len(sub_views), Ms_true=Mt_sub, Ms_used=Ms_sub, ref_idx=0))
            sub_out[uid] = _fuse_view_subset_for_unit(
                ps_sub, sub_sc, th_vp, rgb_vp, [], unit_id=uid,
                th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
            )
        return sub_out

    # Static M=1..16 shares exact st_M16_sync renders; Equal duration T=0.45s Moving shares prefixes!
    mv_prefix_4 = _subset_fused_map("mv12_M01_seq", [0, 1, 2, 3], n_d=1)
    mv_prefix_8 = _subset_fused_map("mv12_M02_8r", list(range(8)), n_d=2)

    # Fixed 16-view configs (Static & Moving 1.2 m/s)
    fixed_specs = [
        ("fixed_16_views_static", 1, 16, 2.25, "sequential_single_drone", "st_M16_sync", None),
        ("fixed_16_views_static", 2, 8, 1.05, "sync_multi_round", "st_M16_sync", None),
        ("fixed_16_views_static", 4, 4, 0.45, "sync_multi_round", "st_M16_sync", None),
        ("fixed_16_views_static", 8, 2, 0.15, "sync_multi_round", "st_M16_sync", None),
        ("fixed_16_views_static", 16, 1, 0.00, "instant_sync_swarm", "st_M16_sync", None),
        ("fixed_16_views_static", 16, 1, 0.00, "adaptive_geom_swarm", "st_M16_adapt", None),
        ("fixed_16_views_moving_1p2", 1, 16, 2.25, "sequential_single_drone", "mv12_M01_seq", None),
        ("fixed_16_views_moving_1p2", 2, 8, 1.05, "sync_multi_round", "mv12_M02_8r", None),
        ("fixed_16_views_moving_1p2", 4, 4, 0.45, "sync_multi_round", "mv12_M04_4r", None),
        ("fixed_16_views_moving_1p2", 8, 2, 0.15, "sync_multi_round", "mv12_M08_2r", None),
        ("fixed_16_views_moving_1p2", 16, 1, 0.00, "instant_sync_swarm", "mv12_M16_sync", None),
        ("fixed_16_views_moving_1p2", 16, 1, 0.00, "partial_sync_100ms_jitter", "mv12_M16_jit100", None),
        ("fixed_16_views_moving_1p2", 16, 1, 0.00, "adaptive_geom_swarm", "mv12_M16_adapt", None),
        # Equal duration T=0.45s (moving 1.2 m/s): M=1 -> 4 views, M=2 -> 8 views, M=4 -> 16 views, M=16 -> 16 views
        ("equal_duration_0p45s_moving_1p2", 1, 4, 0.45, "eq_dur_M1_4views", "mv12_M01_seq", mv_prefix_4),
        ("equal_duration_0p45s_moving_1p2", 2, 4, 0.45, "eq_dur_M2_8views", "mv12_M02_8r", mv_prefix_8),
        ("equal_duration_0p45s_moving_1p2", 4, 4, 0.45, "eq_dur_M4_16views", "mv12_M04_4r", None),
        ("equal_duration_0p45s_moving_1p2", 16, 1, 0.00, "eq_dur_M16_16views", "mv12_M16_sync", None),
    ]
    for cmode, m_d, n_rnd, dur_s, sch_lbl, lbl_base, sub_dict in fixed_specs:
        sids = [f"u_{lbl_base}_r{r}" for r in range(3)]
        total_v = 4 if sch_lbl == "eq_dur_M1_4views" else (8 if sch_lbl == "eq_dur_M2_8views" else 16)
        for sys_k in ("thermal_mv", "mv_mm_max_recall", "mv_mm_wbf", "mv_mm_max_loc"):
            cmap = {s: sub_dict[s][sys_k] for s in sids} if sub_dict is not None else None
            st = _eval_unit_group(sids, sys_k, custom_map=cmap, prefix=total_v)
            row = {
                "comparison_mode": cmode,
                "schedule_type": sch_lbl,
                "num_drones": m_d,
                "num_rounds": n_rnd,
                "total_views": total_v,
                "acquisition_duration_s": float(np.mean([max(o.timestamp_s for o in unit_scheds[s].observations) for s in sids])) if "jitter" in sch_lbl else dur_s,
                "system": sys_k,
                "descriptive_system": DESCRIPTIVE_SYSTEM_LABELS.get("F1_sync_mv_mm_max_recall" if sys_k == "mv_mm_max_recall" else sys_k, sys_k),
                **st,
            }
            swarm_cfg_rows.append(row)
            if sch_lbl in ("sequential_single_drone", "instant_sync_swarm", "partial_sync_100ms_jitter", "adaptive_geom_swarm"):
                seq_sync_rows.append(row)
            if cmode.startswith("fixed_16_views"):
                drone_count_rows.append(row)
    _write_csv(repo_bench_dir / "mr30_swarm_configuration_benchmark.csv", swarm_cfg_rows)
    _write_csv(repo_bench_dir / "mr30_sequential_vs_synchronized.csv", seq_sync_rows)
    _write_csv(repo_bench_dir / "mr30_drone_count_analysis.csv", drone_count_rows)

    # Stage 3 CSVs: Formation Comparison + Aperture Sensitivity + Visibility Coverage
    form_rows: list[dict[str, Any]] = []
    vis_rows: list[dict[str, Any]] = []
    for form in ("linear", "circular", "grid", "baseline_diverse", "random", "adaptive_geom", "oracle_formation"):
        sids = [f"u_form_{form}_occ60_r{r}" for r in range(3)]
        fov_cov = round(float(np.mean([unit_ora[s]["frac_fov_ge1"] for s in sids])), 4)
        ora_ge1 = round(float(np.mean([unit_ora[s]["frac_oracle_clear_ge1"] for s in sids])), 4)
        ora_ge2 = round(float(np.mean([unit_ora[s]["frac_oracle_clear_ge2_multi"] for s in sids])), 4)
        blind0 = round(float(np.mean([unit_ora[s]["frac_oracle_clear_0_blindspot"] for s in sids])), 4)
        tgt_occ = round(float(np.mean([unit_ora[s]["mean_target_specific_occlusion"] for s in sids])), 4)
        dep_au = [unit_dep_cov[s].get("blindspot_auroc") for s in sids if s in unit_dep_cov and unit_dep_cov[s].get("blindspot_auroc") is not None]
        mean_au = round(float(np.mean(dep_au)), 4) if dep_au else None
        vis_rows.append({
            "sweep": "formation_occ60_R5p5",
            "config": form,
            "is_oracle_selector": (form == "oracle_formation"),
            "simple_fov_ge1": fov_cov,
            "oracle_clear_ge1": ora_ge1,
            "oracle_clear_ge2": ora_ge2,
            "physical_blindspot_ratio": blind0,
            "target_specific_occlusion": tgt_occ,
            "deployable_blindspot_auroc": mean_au if mean_au is not None else "",
        })
        for sys_k in ("thermal_mv", "mv_mm_max_recall", "mv_mm_wbf", "mv_mm_max_loc"):
            st = _eval_unit_group(sids, sys_k)
            form_rows.append({
                "formation": form,
                "is_oracle_selector": (form == "oracle_formation"),
                "simple_fov_ge1": fov_cov,
                "oracle_clear_ge1": ora_ge1,
                "physical_blindspot_ratio": blind0,
                "system": sys_k,
                **st,
            })
    _write_csv(repo_bench_dir / "mr30_formation_comparison.csv", form_rows)

    ap_rows: list[dict[str, Any]] = []
    for occ_v in (0.60, 0.75, 0.85):
        for r_v in (2.0, 5.5, 9.0):
            lbl = "form_baseline_diverse_occ60" if (abs(occ_v - 0.60) < 1e-4 and abs(r_v - 5.5) < 1e-4) else f"ap_R{str(r_v).replace('.','p')}_occ{int(occ_v*100)}"
            sids = [f"u_{lbl}_r{r}" for r in range(3)]
            ora_ge1 = round(float(np.mean([unit_ora[s]["frac_oracle_clear_ge1"] for s in sids])), 4)
            blind0 = round(float(np.mean([unit_ora[s]["frac_oracle_clear_0_blindspot"] for s in sids])), 4)
            vis_rows.append({
                "sweep": f"aperture_occ{int(occ_v*100)}",
                "config": f"R={r_v:.1f}m",
                "is_oracle_selector": False,
                "simple_fov_ge1": round(float(np.mean([unit_ora[s]["frac_fov_ge1"] for s in sids])), 4),
                "oracle_clear_ge1": ora_ge1,
                "oracle_clear_ge2": round(float(np.mean([unit_ora[s]["frac_oracle_clear_ge2_multi"] for s in sids])), 4),
                "physical_blindspot_ratio": blind0,
                "target_specific_occlusion": round(float(np.mean([unit_ora[s]["mean_target_specific_occlusion"] for s in sids])), 4),
                "deployable_blindspot_auroc": "",
            })
            for sys_k in ("thermal_mv", "mv_mm_max_recall", "mv_mm_wbf", "mv_mm_max_loc"):
                st = _eval_unit_group(sids, sys_k)
                ap_rows.append({"occ_nominal": occ_v, "aperture_R_m": r_v, "oracle_clear_ge1": ora_ge1, "physical_blindspot_ratio": blind0, "system": sys_k, **st})
    _write_csv(repo_bench_dir / "mr30_aperture_sensitivity.csv", ap_rows)
    _write_csv(repo_bench_dir / "mr30_visibility_coverage_analysis.csv", vis_rows)

    # Stage 4 CSVs: Moving Person Analysis + Sync Sensitivity + Ghost Detection Analysis
    vel_rows: list[dict[str, Any]] = []
    ghost_rows: list[dict[str, Any]] = []
    vel_map_spec = [
        (0.0, "straight", "st_M16_sync", "st_M16_sync", "st_M16_sync"),
        (0.5, "straight", "v05_M01_seq", "v05_M04_4r", "v05_M16_sync"),
        (1.2, "straight", "mv12_M01_seq", "mv12_M04_4r", "mv12_M16_sync"),
        (2.0, "straight", "v20_M01_seq", "v20_M04_4r", "v20_M16_sync"),
        (3.0, "straight", "v30_M01_seq", "v30_M04_4r", "v30_M16_sync"),
        (1.2, "turning", "turn12_M01_seq", "turn12_M01_seq", "turn12_M16_sync"),
    ]
    for spd, traj_m, l_seq, l_m4, l_sync in vel_map_spec:
        sids_seq = [f"u_{l_seq}_r{r}" for r in range(3)]
        sids_m4 = [f"u_{l_m4}_r{r}" for r in range(3)]
        sids_sync = [f"u_{l_sync}_r{r}" for r in range(3)]
        arms_cfg = [
            ("thermal_single_fallback", sids_sync, "thermal_single", False),
            ("seq_thermal_mv", sids_seq, "thermal_mv", False),
            ("seq_mv_mm_max_recall", sids_seq, "mv_mm_max_recall", False),
            ("swarm4_thermal_mv", sids_m4, "thermal_mv", False),
            ("sync_thermal_swarm", sids_sync, "thermal_mv", False),
            ("sync_mv_mm_max_recall", sids_sync, "mv_mm_max_recall", False),
            ("sync_mv_mm_wbf", sids_sync, "mv_mm_wbf", False),
            ("sync_mv_mm_max_loc", sids_sync, "mv_mm_max_loc", False),
            ("motion_comp_dep_m1", sids_seq, "motion_comp_dep", False),
            ("motion_comp_ora_m1", sids_seq, "motion_comp_ora", True),
        ]
        for arm_id, use_sids, f_key, is_ora in arms_cfg:
            if spd == 1.2 and traj_m == "turning" and arm_id == "swarm4_thermal_mv":
                continue
            st = _eval_unit_group(use_sids, f_key)
            r_dict = {"speed_mps": spd, "trajectory": traj_m, "arm": arm_id, "is_oracle_motion": is_ora, **st}
            vel_rows.append(r_dict)
            if spd > 0.0:
                ghost_rows.append(r_dict)
    _write_csv(repo_bench_dir / "mr30_moving_person_analysis.csv", vel_rows)
    _write_csv(repo_bench_dir / "mr30_ghost_detection_analysis.csv", ghost_rows)

    jit_rows: list[dict[str, Any]] = []
    for jms, lbl_j in [(0, "mv12_M16_sync"), (50, "jit050_M16"), (100, "mv12_M16_jit100"), (150, "jit150_M16"), (300, "jit300_M16")]:
        sids = [f"u_{lbl_j}_r{r}" for r in range(3)]
        for sys_k in ("thermal_mv", "mv_mm_max_recall", "mv_mm_wbf", "mv_mm_max_loc"):
            st = _eval_unit_group(sids, sys_key=sys_k)
            jit_rows.append({"sync_jitter_ms": jms, "system": sys_k, **st})
    _write_csv(repo_bench_dir / "mr30_synchronization_sensitivity.csv", jit_rows)

    # Stage 5: Systems A-G Pooled + Secondary Reference Model Pairs (Static + Moving)
    print("[6] Evaluating Multimodal Fusion Benchmark, Secondary Model Pairs, Temporal Tracking, and Moving Env/SAHI ...", flush=True)
    # Pooled evaluation spans static occ=40% + static occ=60% + moving 1.2 m/s straight + moving 1.2 m/s turning (12 paired scenes, 36 GTs)
    # Paired comparison matches sequential units (st_M16_sync, form_baseline_diverse_occ60, mv12_M01_seq, turn12_M01_seq) vs sync units (st_M16_sync, form_baseline_diverse_occ60, mv12_M16_sync, turn12_M16_sync)
    seq_pool_ids = [f"u_{l}_r{r}" for l in ("st_M16_sync", "form_baseline_diverse_occ60", "mv12_M01_seq", "turn12_M01_seq") for r in range(3)]
    sync_pool_ids = [f"u_{l}_r{r}" for l in ("st_M16_sync", "form_baseline_diverse_occ60", "mv12_M16_sync", "turn12_M16_sync") for r in range(3)]
    adapt_pool_ids = [f"u_{l}_r{r}" for l in ("st_M16_adapt", "form_adaptive_geom_occ60", "mv12_M16_adapt", "turn12_M16_sync") for r in range(3)]
    stat_pool_ids = [f"u_{l}_r{r}" for l in ("st_M16_sync", "form_baseline_diverse_occ60") for r in range(3)]
    mov_seq_ids = [f"u_{l}_r{r}" for l in ("mv12_M01_seq", "turn12_M01_seq") for r in range(3)]
    mov_sync_ids = [f"u_{l}_r{r}" for l in ("mv12_M16_sync", "turn12_M16_sync") for r in range(3)]
    mov_adapt_ids = [f"u_{l}_r{r}" for l in ("mv12_M16_adapt", "turn12_M16_sync") for r in range(3)]

    def _pair_cis(sids_sys: Sequence[str], fkey: str, sids_ref: Sequence[str], rkey: str) -> tuple[dict[str, float], dict[str, float]]:
        if [unit_scenes[s].base_scene.seed for s in sids_sys] != [unit_scenes[s].base_scene.seed for s in sids_ref]:
            raise ValueError("Unmatched simulation seeds in paired bootstrap")
        gts_s = [g for s in sids_sys for g in unit_gts[s]]
        gts_r = [g for s in sids_ref for g in unit_gts[s]]
        v_s = _per_scene_recall25(gts_s, {s: unit_fused[s][fkey] for s in sids_sys}, sids_sys, thr=cal_thrs[fkey]["threshold"], iou_thr=0.25)
        v_r = _per_scene_recall25(gts_r, {s: unit_fused[s][rkey] for s in sids_ref}, sids_ref, thr=cal_thrs[rkey]["threshold"], iou_thr=0.25)
        v50_s = _per_scene_recall25(gts_s, {s: unit_fused[s][fkey] for s in sids_sys}, sids_sys, thr=cal_thrs[fkey]["threshold"], iou_thr=0.50)
        v50_r = _per_scene_recall25(gts_r, {s: unit_fused[s][rkey] for s in sids_ref}, sids_ref, thr=cal_thrs[rkey]["threshold"], iou_thr=0.50)
        return paired_scene_delta_ci(v_s, v_r), paired_scene_delta_ci(v50_s, v50_r)

    final_candidates_spec = [
        ("A_rgb_single", "RGB Single", "rgb_single", sync_pool_ids, stat_pool_ids, mov_sync_ids),
        ("B_thermal_single", "Thermal Single", "thermal_single", sync_pool_ids, stat_pool_ids, mov_sync_ids),
        ("C_seq_thermal_mv", "Seq Thermal MV", "thermal_mv", seq_pool_ids, stat_pool_ids, mov_seq_ids),
        ("D_sync_thermal_swarm", "Sync Thermal Swarm", "thermal_mv", sync_pool_ids, stat_pool_ids, mov_sync_ids),
        ("E_seq_mv_mm_rescue", "Seq MV+MM Rescue", "mv_mm_max_recall", seq_pool_ids, stat_pool_ids, mov_seq_ids),
        ("F1_sync_mv_mm_max_recall", "Sync Swarm Max-Recall", "mv_mm_max_recall", sync_pool_ids, stat_pool_ids, mov_sync_ids),
        ("F2_sync_mv_mm_wbf", "Sync Swarm WBF (LowC)", "mv_mm_wbf", sync_pool_ids, stat_pool_ids, mov_sync_ids),
        ("F3_sync_mv_mm_max_loc", "Sync Swarm Max-Loc", "mv_mm_max_loc", sync_pool_ids, stat_pool_ids, mov_sync_ids),
        ("G_adaptive_swarm_mv_mm", "Adaptive Swarm MV+MM", "mv_mm_max_recall", adapt_pool_ids, [f"u_{l}_r{r}" for l in ("st_M16_adapt", "form_adaptive_geom_occ60") for r in range(3)], mov_adapt_ids),
    ]
    final_rows: list[dict[str, Any]] = []
    for sys_id, sh_lbl, f_key, pool_s, st_s, mv_s in final_candidates_spec:
        st_pool = _eval_unit_group(pool_s, f_key)
        st_stat = _eval_unit_group(st_s, f_key)
        st_mov = _eval_unit_group(mv_s, f_key)
        ci25_c, ci50_c = _pair_cis(pool_s, f_key, seq_pool_ids, "thermal_mv")
        ci25_d, _ = _pair_cis(pool_s, f_key, sync_pool_ids, "thermal_mv")
        motion_ci, _ = _pair_cis(mv_s, f_key, mov_seq_ids, "thermal_mv")
        # Multimodal complementarity across pooled evaluation
        comp = analyze_mr28_complementarity(
            single_th_op={s: [d for d in unit_fused[s]["thermal_single"] if d["confidence"] >= cal_thrs["thermal_single"]["threshold"]] for s in pool_s},
            mv_th_mr25_op={s: [d for d in unit_fused[s]["thermal_mv"] if d["confidence"] >= cal_thrs["thermal_mv"]["threshold"]] for s in pool_s},
            rgb_branch_op={s: [d for d in unit_fused[s]["rgb_mv_branch"] if d["confidence"] >= cal_thrs[f_key]["threshold"]] for s in pool_s},
            single_mm_op={s: [d for d in unit_fused[s]["single_rgbt"] if d["confidence"] >= cal_thrs["single_rgbt"]["threshold"]] for s in pool_s},
            mv_mm_op={s: [d for d in unit_fused[s][f_key] if d["confidence"] >= cal_thrs[f_key]["threshold"]] for s in pool_s},
            gts_by_img={s: unit_gts[s] for s in pool_s},
            image_ids=pool_s,
        )
        final_rows.append({
            "system_id": sys_id,
            "short_label": sh_lbl,
            "descriptive_name": DESCRIPTIVE_SYSTEM_LABELS[sys_id],
            "pooled_AP25": st_pool["AP25"],
            "pooled_AP50": st_pool["AP50"],
            "pooled_AP75": st_pool["AP75"],
            "pooled_AR100": st_pool["AR100"],
            "pooled_R25": st_pool["R25"],
            "pooled_P25": st_pool["P25"],
            "pooled_FP25": st_pool["FP25"],
            "pooled_FROC25": st_pool["FROC25_0425"],
            "pooled_FROC50": st_pool["FROC50_0425"],
            "pooled_mean_iou25": st_pool["mean_iou25"],
            "static_FROC25": st_stat["FROC25_0425"],
            "static_AP50": st_stat["AP50"],
            "moving_FROC25": st_mov["FROC25_0425"],
            "moving_R25": st_mov["R25"],
            "moving_delta_R25_vs_SeqTh": motion_ci["mean_diff"],
            "moving_delta_CI95_low": motion_ci["ci_lo"],
            "moving_delta_CI95_high": motion_ci["ci_hi"],
            "moving_FP25": st_mov["FP25"],
            "moving_background_fp_img": st_mov["bg_fp_per_img"],
            "moving_R50": st_mov["R50"],
            "moving_AP50": st_mov["AP50"],
            "moving_ghost_fp_img": st_mov["ghost_fp_per_img"],
            "moving_ghost_count": st_mov["ghost_fp_total"],
            "moving_tp": st_mov["moving_tp_count"],
            "moving_n_gt": st_mov["n_gt"],
            "delta_R25_vs_SeqTh": ci25_c["mean_diff"],
            "delta_R25_vs_SeqTh_CI95": f"[{ci25_c['ci_lo']:+.3f}, {ci25_c['ci_hi']:+.3f}]",
            "delta_R50_vs_SeqTh": ci50_c["mean_diff"],
            "delta_R50_vs_SyncTh": ci25_d["mean_diff"],
            "mm_rescued_over_th_mv": comp["additional_persons_recovered_over_mr25"],
            "th_mv_lost_in_fusion": comp["mr25_tps_lost_after_adding_rgb"],
            "boxes_improved_by_rgb": comp["boxes_improved_gt_0p02"],
            "boxes_degraded_by_rgb": comp["boxes_degraded_gt_0p02"],
        })
    _write_csv(repo_bench_dir / "mr30_final_candidate_comparison.csv", final_rows)

    # Secondary Reference Model Pairs (Frozen MVR / YOLO11s RGB + Thermal MVR/YOLO11s on st_M16_sync + mv12_M01_seq + mv12_M16_sync = 9 units = 144 views)
    ref_sids = [f"u_{l}_r{r}" for l in ("st_M16_sync", "mv12_M01_seq", "mv12_M16_sync") for r in range(3)]
    ref_vmap_rgb = dict(rgb_view_items); ref_vmap_th = dict(th_view_items); ref_imap_rgb = dict(rgb_int_items)
    # Build view tuples cleanly from cache render if restarted
    ref_rgb_items = [(f"{s}__v{vi:02d}", ref_vmap_rgb[f"{s}__v{vi:02d}"]) for s in ref_sids for vi in range(16) if f"{s}__v{vi:02d}" in ref_vmap_rgb]
    ref_th_items = [(f"{s}__v{vi:02d}", ref_vmap_th[f"{s}__v{vi:02d}"]) for s in ref_sids for vi in range(16) if f"{s}__v{vi:02d}" in ref_vmap_th]
    ref_int_items = [(s, ref_imap_rgb[s]) for s in ref_sids if s in ref_imap_rgb]
    ref_names = ("rgb_frozen", "rgb_frozen_int", "rgb_yolo", "rgb_yolo_int", "th_lora", "th_yolo")
    if len(ref_rgb_items) < len(ref_sids) * 16 and not all((cache_dir / f"ref_{n}.json").exists() for n in ref_names):
        ref_rgb_items, ref_th_items, ref_int_items = [], [], []
        for s in ref_sids:
            rr = render_scheduled_swarm_views(unit_scenes[s], unit_scheds[s])
            for vi in range(16):
                ref_rgb_items.append((f"{s}__v{vi:02d}", rr["rgb_views"][vi]))
                ref_th_items.append((f"{s}__v{vi:02d}", _to_u8(rr["thermal_views"][vi])))
            ref_int_items.append((s, render_matched_rgb_integral_frame(
                [rr["rgb_views"][vi] for vi in range(16)], np.stack(unit_scenes[s].base_scene.Ms_used, axis=0), 0, unit_scenes[s].base_scene.K,
                distance_d=unit_scenes[s].base_scene.altitude_m, tilt_x_deg=0.0, tilt_y_deg=0.0, device=device,
            )))

    # Reuse MR-29 secondary RGB calibration. The two alternative thermal
    # heads have only compatibility pilots in MR-29, no calibration views.
    def yolo_head(checkpoint, items, device, path):
        return _run_yolo_rgb_on_images(yolo_py, checkpoint, items, path, device=device.type)

    def secondary(head, model, items, name):
        return _resume_views(head, Path(ckpts[model]["path"]), items, device, cache_dir / f"{name}.json")[0]

    def cached_rgb(model, kind):
        data = json.loads((mr29_cache_dir / f"pair_rgb_{model}_{kind}.json").read_text())["predictions"]
        return {k: data[k] for k in (cal_ids if kind == "ints" else expected)}

    print("[6] Secondary model pairs and calibration", flush=True)
    pair_rgb_froz = cached_rgb("frozen", "views") | secondary(_run_mvr_rgb_on_images, "rgb_frozen_full_mvr", ref_rgb_items, "ref_rgb_frozen")
    pair_rgb_froz_int = cached_rgb("frozen", "ints") | secondary(_run_mvr_rgb_on_images, "rgb_frozen_full_mvr", ref_int_items, "ref_rgb_frozen_int")
    pair_rgb_yolo = cached_rgb("yolo", "views") | secondary(yolo_head, "rgb_yolo11s_train5000", ref_rgb_items, "ref_rgb_yolo")
    pair_rgb_yolo_int = cached_rgb("yolo", "ints") | secondary(yolo_head, "rgb_yolo11s_train5000", ref_int_items, "ref_rgb_yolo_int")
    all_th_items = list(ref_th_items)
    if not all((cache_dir / f"ref_th_{head}.json").exists() for head in ("lora", "yolo")):
        for sid in cal_ids:
            views = render_paired_rgb_thermal_views(cal_scene_objs[sid])["thermal_views"]
            all_th_items.extend((f"{sid}__v{i:02d}", _to_u8(views[i])) for i in range(16))
    pair_th_lora = secondary(_run_thermal_mvr_cached, "thermal_lora_full_mvr", all_th_items, "ref_th_lora")
    pair_th_yolo = secondary(yolo_head, "thermal_yolo11s", [(k, np.stack([v]*3, axis=-1)) for k,v in all_th_items], "ref_th_yolo")
    pair_calibration = []
    mm_bench_rows: list[dict[str, Any]] = []
    for pair_name, th_src, th_fl, th_rs, rgb_src, rgb_int_src, r_fl, r_rs in [
        ("RGB LoRA MVR + Thermal DinoUNet Pseudo (Primary)", th_all, 0.50, 0.995, rgb_all, rgb_int_all, 0.12, 0.65),
        ("RGB Frozen MVR + Thermal DinoUNet Pseudo", th_all, 0.50, 0.995, pair_rgb_froz, pair_rgb_froz_int, 0.12, 0.65),
        ("RGB YOLO11s + Thermal DinoUNet Pseudo", th_all, 0.50, 0.995, pair_rgb_yolo, pair_rgb_yolo_int, 0.02, 0.40),
        ("Symmetric LoRA MVR (RGB+Thermal)", pair_th_lora, 0.12, 0.70, rgb_all, rgb_int_all, 0.12, 0.65),
        ("Symmetric YOLO11s (RGB+Thermal)", pair_th_yolo, 0.005, 0.35, pair_rgb_yolo, pair_rgb_yolo_int, 0.02, 0.40),
    ]:
        if th_src is th_all:
            th_src = {**th_src, **{k: mr29_th_cal[k] for k in expected}}
        if rgb_src is rgb_all:
            rgb_src = {**rgb_src, **{k: mr29_rgb_cal[k] for k in expected}}
            rgb_int_src = {**rgb_int_src, **{k: mr29_rgb_int_cal[k] for k in cal_ids}}
        def fit(scores):
            return fit_modality_score_calibrator(scores, cal_gts_by_id, cal_ids, iou_threshold=0.25)

        pair_rgb_cal = fit({s: rgb_src[f"{s}__v00"] for s in cal_ids})
        pair_int_cal = fit({s: rgb_int_src[s] for s in cal_ids})
        def pair_fuse(s, thermal_cal):
            return _fuse_view_subset_for_unit(
                cal_scene_objs[s] if s in cal_ids else unit_scenes[s],
                cal_sched if s in cal_ids else unit_scheds[s],
                {vi: th_src[f"{s}__v{vi:02d}"] for vi in range(16)},
                {vi: rgb_src[f"{s}__v{vi:02d}"] for vi in range(16)},
                rgb_int_src[s], unit_id=s, th_calibrator=thermal_cal,
                rgb_calibrator=pair_rgb_cal, rgb_int_calibrator=pair_int_cal,
                th_conf_floor=th_fl, th_rescue_conf=th_rs, rgb_conf_floor=r_fl, rgb_rescue_conf=r_rs,
            )
        # Raw thermal MV is independent of the score transform.
        pair_th_cal = fit({s: pair_fuse(s, th_calibrator)["thermal_mv"] for s in cal_ids})
        profiles = ("thermal_mv", "mv_mm_max_recall", "mv_mm_max_loc")
        cal_pair = {s: pair_fuse(s, pair_th_cal) for s in cal_ids}
        thresholds = _calibrate_system_thresholds(
            {k: {s: cal_pair[s][k] for s in cal_ids} for k in profiles}, cal_gts, cal_ids, fp_budget=0.425)
        for k in profiles:
            if thresholds[k]["cal_fp25"] > 0.425:
                raise ValueError("Pair calibration exceeded 0.425 FP/image")
            pair_calibration.append({"model_pair": pair_name, "profile": k, **thresholds[k]})
        for sub_lbl, label in [("Sequential_Moving_1p2", "mv12_M01_seq"),
                               ("Synchronized_Swarm_Moving_1p2", "mv12_M16_sync"),
                               ("Synchronized_Swarm_Static", "st_M16_sync")]:
            sub_ids = [f"u_{label}_r{r}" for r in range(3)]
            fused_sub = {s: pair_fuse(s, pair_th_cal) for s in sub_ids}
            for sk_p in profiles:
                st = _eval_unit_group(sub_ids, sk_p, custom_map={s: fused_sub[s][sk_p] for s in sub_ids},
                                      custom_thr=thresholds[sk_p]["threshold"])
                mm_bench_rows.append({"model_pair": pair_name, "regime": sub_lbl, "profile": sk_p, **st})
    _write_csv(repo_bench_dir / "mr30_pair_calibration.csv", pair_calibration)
    _write_csv(repo_bench_dir / "mr30_multimodal_fusion_benchmark.csv", mm_bench_rows)

    # Stage 6: Temporal Tracking + IAOS Comparison across 2 10-step episodes
    track_methods: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in track_episodes:
        ep_id = ep["ep_id"]; ps_ep = ep["scene"]; gtf = ep["gt_per_frame"]
        img_ids_ep = [f"{ep_id}_t{t:02d}" for t in range(10)]

        per_t_seq_th, per_t_sync_th, per_t_sync_mm, per_t_single_th = [], [], [], []
        iaos_frames_raw = iaos_seq_frames.get(ep_id, [])
        for t_i in range(10):
            th_vp_sync = {vi: tr_th_all.get(f"{ep_id}__sync__t{t_i:02d}__v{vi:02d}", []) for vi in range(16)}
            rgb_vp_sync = {vi: tr_rgb_all.get(f"{ep_id}__sync__t{t_i:02d}__v{vi:02d}", []) for vi in range(16)}
            th_vp_seq = {vi: tr_th_all.get(f"{ep_id}__seq__t{t_i:02d}__v{vi:02d}", []) for vi in range(16)}
            rgb_vp_seq = {vi: tr_rgb_all.get(f"{ep_id}__seq__t{t_i:02d}__v{vi:02d}", []) for vi in range(16)}

            fu_sync = _fuse_view_subset_for_unit(
                ps_ep, ep["sched_sync"], th_vp_sync, rgb_vp_sync, tr_int_all.get(f"{ep_id}__sync__t{t_i:02d}", []),
                unit_id=img_ids_ep[t_i], th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
            )
            fu_seq = _fuse_view_subset_for_unit(
                ps_ep, ep["sched_seq"], th_vp_seq, rgb_vp_seq, [], unit_id=img_ids_ep[t_i],
                th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
            )
            per_t_seq_th.append([EvaluationPrediction(img_ids_ep[t_i], d["box"], d["confidence"]) for d in fu_seq["thermal_mv"]])
            per_t_sync_th.append([EvaluationPrediction(img_ids_ep[t_i], d["box"], d["confidence"]) for d in fu_sync["thermal_mv"]])
            per_t_sync_mm.append([EvaluationPrediction(img_ids_ep[t_i], d["box"], d["confidence"]) for d in fu_sync["mv_mm_max_recall"]])
            per_t_single_th.append([EvaluationPrediction(img_ids_ep[t_i], d["box"], d["confidence"]) for d in fu_sync["thermal_single"]])

        # Trackers using mr20b_tracking cleanly
        from forestpersons.mr20b_tracking import TrackObservation
        def _static_no_track(p_frames: list[list[EvaluationPrediction]], thr_f: float) -> list[list[TrackObservation]]:
            out_f = []
            nxt = 1
            for fi, ps_l in enumerate(p_frames):
                obs = []
                for p in ps_l:
                    if p.confidence >= thr_f:
                        obs.append(TrackObservation(fi, img_ids_ep[fi], nxt, list(p.box), float(p.confidence), True))
                        nxt += 1
                out_f.append(obs)
            return out_f

        cand_tracks = [
            ("Sequential Single-Drone MV (No Tracking)", _static_no_track(per_t_seq_th, cal_thrs["thermal_mv"]["threshold"])),
            ("Synchronized Swarm MV+MM (No Tracking)", _static_no_track(per_t_sync_mm, cal_thrs["mv_mm_max_recall"]["threshold"])),
            ("Synchronized Swarm Thermal MV + Kalman Center (T1)", run_tracker_on_sequence(per_frame_dets=per_t_sync_th, image_ids=img_ids_ep, tracker_type="T1_kalman_center", high_thr=cal_thrs["thermal_mv"]["threshold"], low_thr=0.25, min_hits=1, max_age=3)),
            ("Synchronized Swarm MV+MM + ByteTrack-inspired (T3)", run_tracker_on_sequence(per_frame_dets=per_t_sync_mm, image_ids=img_ids_ep, tracker_type="T3_bytetrack_inspired", high_thr=cal_thrs["mv_mm_max_recall"]["threshold"], low_thr=0.25, min_hits=1, max_age=3)),
            ("Single-Frame Thermal Fallback + ByteTrack-inspired (T3)", run_tracker_on_sequence(per_frame_dets=per_t_single_th, image_ids=img_ids_ep, tracker_type="T3_bytetrack_inspired", high_thr=cal_thrs["thermal_single"]["threshold"], low_thr=0.25, min_hits=1, max_age=3)),
        ]
        for mlbl, preds_seq in cand_tracks:
            m_obs = evaluate_mot_metrics(gt_per_frame=gtf, pred_per_frame=preds_seq, iou_threshold=0.25, include_predicted=False)
            m_pred = evaluate_mot_metrics(gt_per_frame=gtf, pred_per_frame=preds_seq, iou_threshold=0.25, include_predicted=True)
            track_methods[mlbl].append({
                "obs_MOTA": m_obs["MOTA"], "obs_IDF1": m_obs["IDF1"], "obs_HOTA": m_obs["HOTA"],
                "obs_IDSW": m_obs["IDSW"], "obs_Frag": m_obs["Frag"], "obs_FP_frame": m_obs["FP_per_frame"],
                "obs_mov_R": m_obs["mov_R"], "obs_stat_R": m_obs["stat_R"], "obs_reacq": m_obs["reacq_rate"],
                "extrap_IDF1": m_pred["IDF1"], "extrap_mov_R": m_pred["mov_R"],
            })

        # Ten stationary-camera samples at 2 Hz, aligned to the first timestamp.
        iaos_path = cache_dir / f"iaos_{ep_id}.json"
        if iaos_path.exists():
            iaos_res = json.loads(iaos_path.read_text())["predictions"]
        else:
            # IAOS accumulates step shifts to the last frame. Reverse for t=0.
            frames = [_to_u8(x).astype(np.float32) for x in reversed(iaos_frames_raw)]
            est = estimate_motion_blind_window(frames, fps=2., drone_height_m=35., fov_deg=50., stabilize_camera=False)
            steps = [(0., 0.)] + [(est["dx_px"], est["dy_px"])] * 9
            img = iaos_integrate_window(frames, steps, radon_mode="post_integral", motion_angles_deg=[est["angle_deg"]])
            iaos_res, _ = _run_dino_unet_pseudo_cached(Path(ckpts["dino_unet_pseudo_16c7"]["path"]),
                [(f"{ep_id}_iaos", np.rint(img).astype(np.uint8))], device, iaos_path)
        if iaos_res:
            # Evaluate at ref t=0
            dets_iaos = [EvaluationPrediction(f"{ep_id}_t00", d["box"], d["confidence"]) for d in iaos_res.get(f"{ep_id}_iaos", []) if d["confidence"] >= cal_thrs["thermal_single"]["threshold"]]
            gts0 = [EvaluationGroundTruth(f"{ep_id}_t00", g["track_id"], g["box"]) for g in gtf[0]]
            ms0 = _match_predictions_at_iou(gts0, dets_iaos, 0.25)
            hit_tids = {int(mgt.annotation_id) for _, mgt, _ in ms0 if mgt is not None}
            m_hit = sum(1 for g in gtf[0] if g["is_moving"] and int(g["track_id"]) in hit_tids) / 2.0
            s_hit = sum(1 for g in gtf[0] if (not g["is_moving"]) and int(g["track_id"]) in hit_tids) / 1.0
            track_methods["Stationary Camera IAOS + Radon Reference (W=10, Ref t=0)"].append({
                "obs_FP_frame": sum(1 for _, mgt, _ in ms0 if mgt is None), "obs_mov_R": m_hit, "obs_stat_R": s_hit,
            })

    track_rows: list[dict[str, Any]] = []
    for mlbl, recs in track_methods.items():
        agg = {k: round(float(np.mean([r[k] for r in recs if r[k] is not None])), 4) for k in recs[0].keys() if any(r[k] is not None for r in recs)}
        track_rows.append({"method_label": mlbl, **agg})
    _write_csv(repo_bench_dir / "mr30_temporal_tracking_analysis.csv", track_rows)

    # Stage 7: High-Altitude 2x2 SAHI (Static MR-29 Reference + Moving 50m Swarm) & Moving Env Stress
    alt50_sids = [f"u_mv12_alt50m_M16_r{r}" for r in range(3)]
    alt50_th_items, alt50_rgb_items, alt50_int_items = [], [], []
    if not all((cache_dir / name).exists() for name in ("sahi_mv_th.json","sahi_mv_rgb.json","sahi_mv_rgb_int.json")):
        for s in alt50_sids:
            rr = render_scheduled_swarm_views(unit_scenes[s], unit_scheds[s])
            for vi in range(16):
                alt50_th_items.append((f"{s}__v{vi:02d}", _to_u8(rr["thermal_views"][vi])))
                alt50_rgb_items.append((f"{s}__v{vi:02d}", rr["rgb_views"][vi]))
            alt50_int_items.append((s, render_matched_rgb_integral_frame(
                [rr["rgb_views"][vi] for vi in range(16)], np.stack(unit_scenes[s].base_scene.Ms_used, axis=0), 0, unit_scenes[s].base_scene.K,
                distance_d=unit_scenes[s].base_scene.altitude_m, tilt_x_deg=0.0, tilt_y_deg=0.0, device=device,
            )))

    sahi_mv_th, _ = _resume_views(_run_dino_unet_pseudo_cached, Path(ckpts["dino_unet_pseudo_16c7"]["path"]), alt50_th_items, device, cache_dir / "sahi_mv_th.json", sahi_2x2=True)
    sahi_mv_rgb, _ = _run_mvr_rgb_sahi_2x2_cached(Path(ckpts["rgb_lora_full_mvr"]["path"]), alt50_rgb_items, device, cache_dir / "sahi_mv_rgb.json")
    sahi_mv_int, _ = _run_mvr_rgb_sahi_2x2_cached(Path(ckpts["rgb_lora_full_mvr"]["path"]), alt50_int_items, device, cache_dir / "sahi_mv_rgb_int.json")

    sahi_mv_fused = {}
    for s in alt50_sids:
        sahi_mv_fused[s] = _fuse_view_subset_for_unit(
            unit_scenes[s], unit_scheds[s],
            {vi: sahi_mv_th.get(f"{s}__v{vi:02d}", []) for vi in range(16)},
            {vi: sahi_mv_rgb.get(f"{s}__v{vi:02d}", []) for vi in range(16)},
            sahi_mv_int.get(s, []), unit_id=s, th_calibrator=th_calibrator, rgb_calibrator=rgb_calibrator, rgb_int_calibrator=rgb_int_calibrator,
        )

    sahi_rows: list[dict[str, Any]] = []
    # Include MR-29 cached pooled static SAHI summary rows cleanly labeled, plus MR-30 Moving 50m Swarm Full vs SAHI!
    mr29_sahi_csv = _REPO_ROOT / "docs" / "benchmarks" / "mr29_multiview_multimodal_simulation_20261213" / "mr29_sahi_high_altitude.csv"
    for r in csv.DictReader(mr29_sahi_csv.open()):
        if r["regime"] == "POOLED_HIGH_ALT_WIDE_FOV":
            sahi_rows.append({
                "condition": "MR29_Static_50_70m_75deg", "arm_id": r["arm"], "arm_label": r["arm_name"],
                "AP25": float(r["AP25"]), "AP50": float(r["AP50"]), "R25": float(r["R25"]), "FP25": float(r["FP25"]),
                "FROC25_0425": float(r["FROC25_0425"]), "FROC50_0425": float(r["FROC50_0425"]),
            })
    for a_lbl, fmap, sk in [
        ("Sync Thermal Swarm Full", unit_fused, "thermal_mv"),
        ("Sync Thermal Swarm + 2x2 SAHI", sahi_mv_fused, "thermal_mv"),
        ("Sync Swarm Max-Recall Full", unit_fused, "mv_mm_max_recall"),
        ("Sync Swarm Max-Recall + 2x2 SAHI", sahi_mv_fused, "mv_mm_max_recall"),
        ("Sync Swarm Max-Loc Full", unit_fused, "mv_mm_max_loc"),
        ("Sync Swarm Max-Loc + 2x2 SAHI", sahi_mv_fused, "mv_mm_max_loc"),
    ]:
        st = _eval_unit_group(alt50_sids, sk, custom_map={s: fmap[s][sk] for s in alt50_sids})
        sahi_rows.append({"condition": "MR30_Moving_1p2mps_50m", "arm_id": sk, "arm_label": a_lbl, "AP25": st["AP25"], "AP50": st["AP50"], "R25": st["R25"], "FP25": st["FP25"], "FROC25_0425": st["FROC25_0425"], "FROC50_0425": st["FROC50_0425"]})
    _write_csv(repo_bench_dir / "mr30_sahi_comparison.csv", sahi_rows)

    env_rows: list[dict[str, Any]] = []
    for cond_lbl, sids in [
        ("Moving 1.2m/s Nominal (40% Occ, 286 K)", [f"u_mv12_M16_sync_r{r}" for r in range(3)]),
        ("Moving 1.2m/s + Warm Rocks Distractors", [f"u_mv12_warmrocks_M16_r{r}" for r in range(3)]),
        ("Moving 1.2m/s + Hot 310 K Low Contrast", [f"u_mv12_hot310K_M16_r{r}" for r in range(3)]),
        ("Moving 1.2m/s High Altitude (50 m) Full", alt50_sids),
    ]:
        for sk in ("thermal_mv", "mv_mm_max_recall", "mv_mm_wbf", "mv_mm_max_loc"):
            st = _eval_unit_group(sids, sk)
            env_rows.append({"condition": cond_lbl, "system": sk, **st})
    # Append MR-29 static environmental reference highlights cleanly labeled as MR29_Static_Ref
    mr29_env_csv = _REPO_ROOT / "docs" / "benchmarks" / "mr29_multiview_multimodal_simulation_20261213" / "mr29_environmental_sensitivity.csv"
    for r in csv.DictReader(mr29_env_csv.open()):
        if r["regime"] in ("pose_standing_occ40", "rgb_camouflage_occ40", "temp_hot_310K_low_contrast", "warm_rocks_occ40") and r["system"] in ("D_thermal_mv_mr25", "F_mv_mm_max_recall", "G_mv_mm_wbf_align_tol", "H_mm_mv_max_loc"):
            env_rows.append({"condition": f"MR29_Static_Ref_{r['regime']}", "system": r["system"], "AP25": float(r["AP25"]), "AP50": float(r["AP50"]), "R25": float(r["R25"]), "FP25": float(r["FP25"]), "FROC25_0425": float(r["FROC25_0425"]), "FROC50_0425": float(r["FROC50_0425"]), "ghost_fp_per_img": ""})
    _write_csv(repo_bench_dir / "mr30_environmental_sensitivity.csv", env_rows)

    # 8. Generate 10 Visualizations
    print("[7] Generating 10 synthetic-labeled visualizations ...", flush=True)
    if any(vis_dir.glob("*.png")):
        vis_dir = vis_dir / tracker.run_id
        vis_dir.mkdir(exist_ok=False)
    vis_payload = {
        "formation_centers": {
            fk: np.stack([-m[:, 3] for m in unit_scenes[f"u_form_{fk}_occ60_r0"].base_scene.Ms_true], axis=0)
            for fk in ("linear", "circular", "grid", "baseline_diverse", "adaptive_geom")
        },
        "seq_vs_sync": {"seq": raw_vis_frames["mv12_M01_seq"], "sync": raw_vis_frames["mv12_M16_sync"]},
        "tracking_plot": {"frame0_rgb": first_ep_rgb0, "gt_paths_px": first_ep_gt_paths},
        "aperture_clear_grids": aperture_clear_samples,
    }
    vis_files = generate_mr30_visualizations(
        vis_dir, vis_payload=vis_payload, swarm_cfg_rows=swarm_cfg_rows, form_rows=form_rows,
        ap_rows=ap_rows, vel_rows=vel_rows, jit_rows=jit_rows, track_rows=track_rows, sahi_rows=sahi_rows, final_rows=final_rows,
    )

    # 9. Extend 75-sheet workbook -> 77 sheets
    src_wb = data_root / "outputs" / "mr29_multiview_multimodal_simulation" / "LogXY_Benchmark_20261213_mr29.xlsx"
    dst_wb = out_root / "LogXY_Benchmark_20261213_mr30.xlsx"
    staged_wb = cache_dir / f"workbook_{tracker.run_id}.xlsx"
    n_sheets = extend_workbook_75_to_77(
        src_wb, staged_wb,
        official_rows=official_rows, final_rows=final_rows, swarm_cfg_rows=swarm_cfg_rows,
        vel_rows=vel_rows, jit_rows=jit_rows, form_rows=form_rows, ap_rows=ap_rows,
        track_rows=track_rows, sahi_rows=sahi_rows, env_rows=env_rows,
        pair_rows=mm_bench_rows, calibration_rows=pair_calibration, visibility_rows=vis_rows,
    )
    print(f"[8] Extended cumulative workbook: 75 -> {n_sheets} sheets ({dst_wb.name}).", flush=True)

    # 10. Publish aggregate metrics and link the finished run.
    elapsed_s = round(time.perf_counter() - t_start, 2)
    summary = {
        "work_item": "MR-30",
        "title": "AOS Drone Swarm Simulation — Synchronized Multi-View & Multi-Modal RGB-Thermal Human Detection",
        "date": "2026-12-13",
        "device": str(device),
        "elapsed_seconds": elapsed_s,
        "duration_scope": "current invocation only, excludes earlier cache production",
        "seed": args.seed,
        "fp_budget": 0.425,
        "calibration_scenes": len(cal_ids),
        "evaluation_units": len(units),
        "distinct_evaluation_seeds": len({u["seed"] for u in units}),
        "evaluation_views": len(th_all),
        "tracking_views": len(tr_th_all),
        "checkpoints_verified_sha256_12": {k:v["sha256_12"] for k,v in ckpts.items()},
        "visualization_directory": str(vis_dir.relative_to(out_root)),
        "peak_rss_mib": _rss_mib(),
        "workbook_sheets": n_sheets,
        "calibration_thresholds": cal_thrs,
        "final_candidate_comparison": final_rows,
        "temporal_tracking_summary": track_rows,
        "visualizations": vis_files,
        "guardrails": {"zero_retraining": True, "monolithic_zenodo_7472380_not_downloaded": True, "protected_test_blocked": True, "synthetic_domain_strictly_labeled": True},
    }
    print("[9] Logging aggregate-only metrics, tables & native bar charts to online W&B ...", flush=True)
    by_s = {r["system_id"]: r for r in final_rows}
    wb_metrics = {
        "mr30/seq_th_moving_froc25": float(by_s["C_seq_thermal_mv"]["moving_FROC25"]),
        "mr30/seq_th_moving_ghost_fp": float(by_s["C_seq_thermal_mv"]["moving_ghost_fp_img"]),
        "mr30/sync_th_swarm_moving_froc25": float(by_s["D_sync_thermal_swarm"]["moving_FROC25"]),
        "mr30/sync_th_swarm_moving_ghost_fp": float(by_s["D_sync_thermal_swarm"]["moving_ghost_fp_img"]),
        "mr30/sync_max_recall_pooled_froc25": float(by_s["F1_sync_mv_mm_max_recall"]["pooled_FROC25"]),
        "mr30/sync_max_recall_moving_froc25": float(by_s["F1_sync_mv_mm_max_recall"]["moving_FROC25"]),
        "mr30/sync_max_loc_pooled_ap50": float(by_s["F3_sync_mv_mm_max_loc"]["pooled_AP50"]),
        "mr30/sync_max_loc_moving_ap50": float(by_s["F3_sync_mv_mm_max_loc"]["moving_AP50"]),
        "mr30/adaptive_swarm_pooled_froc25": float(by_s["G_adaptive_swarm_mv_mm"]["pooled_FROC25"]),
        "mr30/workbook_sheets": n_sheets,
        "mr30/elapsed_seconds": elapsed_s,
    }
    wb_metrics.update({
        "mr30/seq_moving_recall_locked": by_s["C_seq_thermal_mv"]["moving_R25"],
        "mr30/sync_moving_recall_locked": by_s["D_sync_thermal_swarm"]["moving_R25"],
        "mr30/sync_moving_fp_locked": by_s["D_sync_thermal_swarm"]["moving_FP25"],
        "mr30/evaluation_units": len(units),
        "mr30/calibration_scenes": len(cal_ids),
    })
    tracker.log(wb_metrics, step=1)
    tracker.update_summary(wb_metrics)
    t_cand = tracker.log_table(
        "mr30_final_candidate_comparison",
        columns=["descriptive_name", "pooled_AP25", "pooled_AP50", "pooled_FROC25", "static_FROC25", "moving_FROC25", "moving_ghost_fp_img"],
        rows=[[r["descriptive_name"], _clean_wandb_val(r["pooled_AP25"]), _clean_wandb_val(r["pooled_AP50"]), _clean_wandb_val(r["pooled_FROC25"]), _clean_wandb_val(r["static_FROC25"]), _clean_wandb_val(r["moving_FROC25"]), _clean_wandb_val(r["moving_ghost_fp_img"])] for r in final_rows],
    )
    tracker.log_table(
        "mr30_velocity_and_ghosts",
        columns=["arm", "speed_mps", "trajectory", "FROC25_0425", "AP50", "ghost_fp_per_img"],
        rows=[[f"{r['arm']}_{r['trajectory']}", _clean_wandb_val(r["speed_mps"]), r["trajectory"], _clean_wandb_val(r["FROC25_0425"]), _clean_wandb_val(r["AP50"]), _clean_wandb_val(r["ghost_fp_per_img"])] for r in vel_rows],
    )
    tracker.log_table(
        "mr30_formation_comparison",
        columns=["formation", "system", "oracle_clear_ge1", "physical_blindspot_ratio", "AP50", "FROC25_0425"],
        rows=[[r["formation"], r["system"], _clean_wandb_val(r["oracle_clear_ge1"]), _clean_wandb_val(r["physical_blindspot_ratio"]), _clean_wandb_val(r["AP50"]), _clean_wandb_val(r["FROC25_0425"])] for r in form_rows if r["system"] in ("thermal_mv", "mv_mm_max_recall", "mv_mm_max_loc")],
    )
    tracker.log_table(
        "mr30_temporal_tracking",
        columns=["method_label", "obs_MOTA", "obs_IDF1", "obs_HOTA", "obs_IDSW", "obs_mov_R", "obs_stat_R"],
        rows=[[r["method_label"], _clean_wandb_val(r.get("obs_MOTA")), _clean_wandb_val(r.get("obs_IDF1")), _clean_wandb_val(r.get("obs_HOTA")), _clean_wandb_val(r.get("obs_IDSW")), _clean_wandb_val(r.get("obs_mov_R")), _clean_wandb_val(r.get("obs_stat_R"))] for r in track_rows],
    )
    if t_cand is not None:
        tracker.log_native_bar("mr30_chart_moving_froc25", t_cand, label="descriptive_name", value="moving_FROC25", title="MR-30 Moving 1.2 m/s FROC25@0.425: Sequential vs Synchronized Swarm")
        tracker.log_native_bar("mr30_chart_moving_ghost_fp", t_cand, label="descriptive_name", value="moving_ghost_fp_img", title="MR-30 Moving 1.2 m/s Ghost False Positives / Image")
        tracker.log_native_bar("mr30_chart_pooled_ap50", t_cand, label="descriptive_name", value="pooled_AP50", title="MR-30 Pooled Localization AP50 Across Systems A-G")

    run_obj = getattr(tracker, "_run", None)
    wb_info = {"run_id": getattr(run_obj, "id", None), "run_name": getattr(run_obj, "name", None), "run_url": getattr(run_obj, "url", None)}
    tracker.finish()
    staged_wb.rename(dst_wb)
    summary["wandb"] = wb_info
    (repo_bench_dir / "mr30_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"=== MR-30 COMPLETE in {elapsed_s:.1f}s | workbook={n_sheets} sheets | W&B={wb_info.get('run_id')} ({wb_info.get('run_url')}) ===", flush=True)


if __name__ == "__main__":
    main()
