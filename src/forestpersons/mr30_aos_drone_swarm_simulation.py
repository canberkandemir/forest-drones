"""MR-30: AOS Drone Swarm Simulation — Synchronized Multi-View & Multi-Modal RGB-Thermal Detection.

Extends the verified MR-22 & MR-29 3D volumetric forest RGB+Thermal AOS simulator with:
1. Primary-source audit inventory of the official Zenodo 7472380 ("Synthetic Aperture Sensing
   for Occlusion Removal with Drone Swarms", Nathan, Kurmi & Bimber 2023, Nature Comms Eng)
   and JKU-ICG/AOS Drone Swarms codebase (`droneswarms.ipynb` + `AOS-Simulator`).
2. Virtual multi-drone observation scheduler cleanly separating drone count (M in {1,2,4,8,16}),
   total observation budget (fixed 16 images vs. equal-duration), acquisition rounds, and
   synchronization jitter (0, 50, 100, 150, 300 ms) with explicit reference timestamps.
3. Five configurable swarm camera formations (linear, circular, grid, baseline_diverse,
   deployable MR-22 D_geom_coverage adaptive) plus strictly separated Oracle visibility reference.
4. Straight and turning/curved target trajectories (`0.0` to `3.0 m/s`), motion-induced ghost
   detection attribution, deployable estimated-motion compensation vs. separated Oracle
   GT-motion compensation, and multi-timestep synchronized swarm tracking reusing MR-20B's
   Kalman/ByteTrack trackers (`mr20b_tracking.py`) and MR-20A's IAOS (`iaos.py`).

Guardrails:
- Preserves MR-22, MR-25, MR-28, and MR-29 modules strictly unmodified.
- All results are explicitly labeled synthetic; protected real-world TEST splits hard-blocked.
- Monolithic 10.86 GiB Zenodo 7472380 `data.zip` (`Accept-Ranges: None`) is NOT downloaded
  automatically; official paper/code facts are kept strictly separated from internal simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from . import aos_visibility as av
from .detection import box_iou
from .evaluation import EvaluationGroundTruth, EvaluationPrediction, _match_predictions_at_iou
from .mr22_simulation_coverage import (
    compute_oracle_and_simple_coverage,
    select_viewpoints_strategy,
)
from .mr25_multiview_fusion import (
    ProjectedDetection,
    fuse_projected_detections,
    project_multiview_detections,
)
from .mr29_multiview_multimodal_simulation import (
    ExtendedTargetSpec,
    PairedRGBThermalScene,
    _paint_paired_targets,
    _sample_ground_z,
    _trace_canopy_rays_paired,
    assert_mr29_split_allowed,
)


def assert_mr30_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard split-isolation guard blocking all protected real-world TEST partitions."""

    assert_mr29_split_allowed(split_name, scene)


# ---------------------------------------------------------------------------
# 1. Primary-Source Official AOS Drone Swarm Dataset & Code Audit
# ---------------------------------------------------------------------------


def official_aos_swarm_dataset_audit() -> list[dict[str, Any]]:
    """Primary-source-verified inventory of Zenodo 7472380 & JKU-ICG/AOS Drone Swarms."""

    base_meta = {
        "zenodo_doi": "10.5281/zenodo.7472380",
        "publication": "Nathan, Kurmi & Bimber (2023), Nature Communications Engineering (s44172-023-00104-0)",
        "license": "Data: CC-BY-4.0; Code: MIT",
        "archive_name": "data.zip",
        "archive_size_gb": 11.66,
        "archive_md5": "9b41784bcc94dcfbf310b9740a15c161",
        "http_range_supported": False,
        "local_download_status": "NOT_DOWNLOADED (monolithic 10.86 GiB ZIP, Accept-Ranges: None; exceeds safe free disk after extraction)",
        "simulator_stack": "Three.js WebGL browser (AOS-Simulator) + Selenium Chrome + Windows C++/Python 3.7.9 pyaos.lfr (not runnable natively on macOS ARM64)",
        "modalities_in_archive": "RGB(single_images) + RGB_integral (+history) + Thermal(single_images) + Thermal_integral (+history) + masked_integral + stage_images",
        "official_detector": "Unsupervised Reed-Xiaoli (RX) anomaly detector (rxthreshold=0.9998) + adapted PSO objective (metric_area.json)",
        "person_bbox_gt_available": "NO standard COCO bounding-box JSON; contains Info.txt drone/leader logs, stage_images, binarized masked_integral, metric_area.json, time_taken.json",
    }

    scenarios = [
        ("Sequentially_sampling_single_camera_drone", 1, "sequential_single_drone", "static", "300-500 (default)", "Baseline sequential sampling single drone (blind waypoints)"),
        ("Parallelly_sampling_camera_array", 10, "parallel_fixed_array", "static", "300-500 (default)", "Synchronized 10-camera parallel array without PSO adaptation"),
        ("Swarm_of_three_camera_drones", 3, "pso_adaptive_swarm", "static", "300-500 (default)", "3-drone PSO-adapted swarm formation"),
        ("Swarm_of_five_camera_drones", 5, "pso_adaptive_swarm", "static", "300-500 (default)", "5-drone PSO-adapted swarm formation"),
        ("Swarm_of_ten_camera_drones_density_300", 10, "pso_adaptive_swarm", "static", "300 trees (Three.js forest)", "10-drone PSO swarm under sparse-moderate forest density 300"),
        ("Swarm_of_ten_camera_drones_density_400", 10, "pso_adaptive_swarm", "static", "400 trees (Three.js forest)", "10-drone PSO swarm under moderate-dense forest density 400"),
        ("Swarm_of_ten_camera_drones_density_500", 10, "pso_adaptive_swarm", "static", "500 trees (Three.js forest)", "10-drone PSO swarm under dense forest density 500"),
        ("Motion_tracking_linearpath", 10, "pso_adaptive_swarm", "moving_linear (up to 4 m/s)", "300-500 (default)", "Swarm tracking target moving along linear trajectory"),
        ("Motion_tracking_circularpath", 10, "pso_adaptive_swarm", "moving_circular", "300-500 (default)", "Swarm tracking target moving along circular/turning trajectory"),
    ]

    rows: list[dict[str, Any]] = []
    for sname, n_drones, sampling, target_state, veg, notes in scenarios:
        rows.append(
            {
                "scenario_folder": sname,
                "num_drones": n_drones,
                "sampling_mode": sampling,
                "target_motion": target_state,
                "vegetation_config": veg,
                "camera_config_official": "staggered alt 35-44 m, FoV 50 deg, drone_speed 10 m/s, min_drone_dist 4.2 m",
                "subfolders_per_scenario": 12,
                "fair_coco_comparison_feasible": False,
                "mr30_role": "Primary-source design benchmark & literature alignment; supervised RGB+T COCO/SAR evaluation conducted on internal MR-29 volumetric simulator",
                "notes": notes,
                **base_meta,
            }
        )

    rows.append(
        {
            "scenario_folder": "RELATED_FIELD_PAPER_arXiv_2407_10754_Zenodo_12720784",
            "num_drones": 6,
            "sampling_mode": "real_6_drone_dji_mavic_3t_pso_swarm",
            "target_motion": "static_and_moving_anomalies",
            "vegetation_config": "Real dense forest (Poecking / DLR field site)",
            "camera_config_official": "6 DJI Mavic 3T + DLR RTX 4090 ground station (80 ms RTT, 600 ms/formation step)",
            "subfolders_per_scenario": 0,
            "fair_coco_comparison_feasible": False,
            "mr30_role": "Field-reference benchmark context (published 93.2% precision, 95.9% recall, 0.39 m positional accuracy — anomaly-based, not supervised COCO AP)",
            "notes": "Nathan et al. (2024) follow-up field study; NOT downloaded; physical drones outside active scope",
            **{
                **base_meta,
                "zenodo_doi": "10.5281/zenodo.12720784",
                "publication": "Nathan, Strand, Mehrwald, Shutin & Bimber (2024), arXiv:2407.10754",
                "archive_name": "external_field_release",
                "archive_size_gb": 0.0,
                "archive_md5": "not_queried_out_of_scope",
                "local_download_status": "NOT_DOWNLOADED (physical field follow-up reference only)",
            },
        }
    )
    return rows


# ---------------------------------------------------------------------------
# 2. Configurable Swarm Formations & Camera Geometry
# ---------------------------------------------------------------------------


def build_swarm_formation_poses(
    *,
    formation: str,
    num_views: int = 16,
    aperture_radius_m: float = 5.5,
    seed: int = 20261213,
    pose_noise_t_m: float = 0.0,
    pose_noise_rot_deg: float = 0.0,
    base_scene_for_adaptive: PairedRGBThermalScene | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Generate downward-looking camera poses (always anchoring ref_idx=0 at (0,0,0)).

    Formations:
      - ``linear``: 1D line along X spanning [-R, +R] (1D drone array / line flight)
      - ``circular``: ref at center + (N-1) cameras uniformly spaced on circle of radius R
      - ``grid``: 2D square lattice inside [-R, +R]^2
      - ``baseline_diverse``: Vogel golden-angle phyllotaxis disk of radius R (MR-22/29 reference)
      - ``random``: seeded uniform random positions inside disk of radius R
      - ``adaptive_geom``: deployable MR-22 ``D_geom_coverage`` selecting N views from a 32-view
        candidate pool maximizing baseline spread + oblique incidence + FoV coverage (zero hidden GT!)
      - ``oracle_formation``: strictly separated Oracle upper bound using true ray-voxel visibility
        (evaluation/diagnostic ONLY — never deployable!)
    """

    n = max(1, int(num_views))
    R = float(aperture_radius_m)
    rng = np.random.default_rng(int(seed) + 313)

    if formation in ("adaptive_geom", "oracle_formation") and base_scene_for_adaptive is not None:
        pool_n = max(32, n)
        pool_true, pool_used, _ = build_swarm_formation_poses(
            formation="baseline_diverse",
            num_views=pool_n,
            aperture_radius_m=R,
            seed=seed,
            pose_noise_t_m=pose_noise_t_m,
            pose_noise_rot_deg=pose_noise_rot_deg,
        )
        pool_base = replace(
            base_scene_for_adaptive.base_scene,
            num_views=pool_n,
            aperture_radius_m=R,
            Ms_true=pool_true,
            Ms_used=pool_used,
            ref_idx=0,
        )
        ora_pool = compute_oracle_and_simple_coverage(pool_base, grid_n=20)
        strat = "D_geom_coverage" if formation == "adaptive_geom" else "O_oracle_upper_bound"
        picked = select_viewpoints_strategy(
            pool_base, all_views={}, oracle_full=ora_pool, strategy=strat, k_views=n, seed=seed
        )
        return [pool_true[i] for i in picked], [pool_used[i] for i in picked], 0

    coords_xy: list[tuple[float, float]] = [(0.0, 0.0)]
    if n > 1:
        if formation == "linear":
            xs = np.linspace(-R, R, n, dtype=np.float64)
            rem = [float(x) for x in xs if abs(x) > 1e-6]
            while len(rem) < n - 1:
                rem.append(float(R * (len(rem) + 1) / n))
            coords_xy = [(0.0, 0.0)] + [(x, 0.0) for x in rem[: n - 1]]
        elif formation == "circular":
            for k in range(n - 1):
                ang = 2.0 * math.pi * float(k) / float(n - 1)
                coords_xy.append((R * math.cos(ang), R * math.sin(ang)))
        elif formation == "grid":
            side = int(math.ceil(math.sqrt(float(n))))
            lin = np.linspace(-R, R, side, dtype=np.float64)
            pts = [(float(x), float(y)) for y in lin for x in lin]
            pts.sort(key=lambda p: p[0] ** 2 + p[1] ** 2)
            coords_xy = [(0.0, 0.0)] + pts[1:n]
        elif formation == "random":
            for _ in range(n - 1):
                rad = R * math.sqrt(float(rng.uniform(0.05, 1.0)))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                coords_xy.append((rad * math.cos(ang), rad * math.sin(ang)))
        elif formation in ("baseline_diverse", "adaptive_geom", "oracle_formation"):
            golden = math.pi * (3.0 - math.sqrt(5.0))
            for k in range(1, n):
                frac = math.sqrt(float(k) / float(n - 1))
                r_k = R * frac
                ang = k * golden
                coords_xy.append((r_k * math.cos(ang), r_k * math.sin(ang)))
        else:
            raise ValueError(f"Unknown swarm formation: {formation!r}")

    Ms_true: list[np.ndarray] = []
    for cx, cy in coords_xy[:n]:
        M = np.zeros((3, 4), dtype=np.float64)
        M[:, :3] = np.eye(3, dtype=np.float64)
        M[:, 3] = np.array([-cx, -cy, 0.0], dtype=np.float64)
        Ms_true.append(M)

    if pose_noise_t_m > 0.0 or pose_noise_rot_deg > 0.0:
        from . import aos_pose_correction as apc

        pert, _ = apc.perturb_extrinsics(
            np.stack(Ms_true, axis=0),
            anchor_index=0,
            trans_sigma_xy=float(pose_noise_t_m),
            trans_sigma_z=float(pose_noise_t_m) * 0.5,
            rot_sigma_xy_deg=float(pose_noise_rot_deg),
            rot_sigma_z_deg=float(pose_noise_rot_deg),
            seed=int(seed) + 77,
        )
        Ms_used = [pert[i] for i in range(n)]
    else:
        Ms_used = [M.copy() for M in Ms_true]
    return Ms_true, Ms_used, 0


def apply_formation_to_scene(
    paired: PairedRGBThermalScene,
    *,
    formation: str,
    num_views: int = 16,
    aperture_radius_m: float = 5.5,
    pose_noise_t_m: float = 0.0,
    pose_noise_rot_deg: float = 0.0,
) -> PairedRGBThermalScene:
    """Attach a swarm formation to an existing MR-29 scene without altering ground/canopy/targets."""

    Ms_true, Ms_used, ref_idx = build_swarm_formation_poses(
        formation=formation,
        num_views=num_views,
        aperture_radius_m=aperture_radius_m,
        seed=paired.base_scene.seed,
        pose_noise_t_m=pose_noise_t_m,
        pose_noise_rot_deg=pose_noise_rot_deg,
        base_scene_for_adaptive=paired if formation in ("adaptive_geom", "oracle_formation") else None,
    )
    new_base = replace(
        paired.base_scene,
        num_views=int(num_views),
        aperture_radius_m=float(aperture_radius_m),
        Ms_true=Ms_true,
        Ms_used=Ms_used,
        ref_idx=ref_idx,
        pose_noise_t_m=float(pose_noise_t_m),
        pose_noise_rot_deg=float(pose_noise_rot_deg),
    )
    return replace(paired, base_scene=new_base)


# ---------------------------------------------------------------------------
# 3. Virtual Multi-Drone Observation Scheduler (Sequential, Sync, Partial-Sync)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduledObservation:
    obs_idx: int
    drone_id: int
    round_idx: int
    view_idx: int
    timestamp_s: float


@dataclass(frozen=True)
class SwarmSchedule:
    schedule_name: str
    num_drones: int
    num_rounds: int
    total_views: int
    dt_round_s: float
    sync_jitter_s: float
    ref_timestamp_s: float
    total_duration_s: float
    observations: tuple[ScheduledObservation, ...]


def build_swarm_observation_schedule(
    *,
    num_drones: int,
    total_views: int = 16,
    dt_round_s: float = 0.15,
    sync_jitter_s: float = 0.0,
    seed: int = 20261213,
    ref_mode: str = "ref_view_zero",
) -> SwarmSchedule:
    """Schedule ``total_views`` observations across ``num_drones`` simulated cameras."""

    m = max(1, min(int(num_drones), int(total_views)))
    n = int(total_views)
    n_rounds = int(math.ceil(float(n) / float(m)))
    rng = np.random.default_rng(int(seed) + m * 97 + int(round(sync_jitter_s * 1000.0)))

    obs: list[ScheduledObservation] = []
    for vi in range(n):
        r_idx = vi // m
        d_id = vi % m
        t_base = float(r_idx) * float(dt_round_s)
        if vi == 0 or sync_jitter_s <= 1e-9:
            t_obs = t_base
        else:
            jitter = float(rng.uniform(-sync_jitter_s, sync_jitter_s))
            t_obs = max(0.0, t_base + jitter)
        obs.append(ScheduledObservation(obs_idx=vi, drone_id=d_id, round_idx=r_idx, view_idx=vi, timestamp_s=round(t_obs, 5)))

    ts = [o.timestamp_s for o in obs]
    ref_t = 0.0 if ref_mode == "ref_view_zero" else float(np.median(ts))
    dur = float(max(ts) - min(ts)) if ts else 0.0
    name = f"M{m}_N{n}_R{n_rounds}_jit{int(round(sync_jitter_s*1000))}ms"
    return SwarmSchedule(
        schedule_name=name,
        num_drones=m,
        num_rounds=n_rounds,
        total_views=n,
        dt_round_s=float(dt_round_s),
        sync_jitter_s=float(sync_jitter_s),
        ref_timestamp_s=round(ref_t, 5),
        total_duration_s=round(dur, 5),
        observations=tuple(obs),
    )


# ---------------------------------------------------------------------------
# 4. Scheduled Rendering & Straight / Turning Target Trajectory Kinematics
# ---------------------------------------------------------------------------


def target_position_at_time(
    tgt: ExtendedTargetSpec,
    t_s: float,
    *,
    trajectory_mode: str = "straight",
    turn_rate_rad_s: float = 0.45,
) -> tuple[float, float]:
    """Exact 2D ground coordinates of ``tgt`` at timestamp ``t_s`` (supports straight & turning paths)."""

    speed = math.hypot(tgt.vx_mps, tgt.vy_mps)
    if speed < 1e-6 or abs(t_s) < 1e-9:
        return float(tgt.wx), float(tgt.wy)
    if trajectory_mode == "turning" and abs(turn_rate_rad_s) > 1e-5:
        theta0 = math.atan2(tgt.vy_mps, tgt.vx_mps)
        w = float(turn_rate_rad_s)
        dx = (speed / w) * (math.sin(theta0 + w * t_s) - math.sin(theta0))
        dy = -(speed / w) * (math.cos(theta0 + w * t_s) - math.cos(theta0))
        return float(tgt.wx + dx), float(tgt.wy + dy)
    return float(tgt.wx + tgt.vx_mps * t_s), float(tgt.wy + tgt.vy_mps * t_s)


def _scene_shifted_to_time(
    paired: PairedRGBThermalScene,
    t_s: float,
    *,
    trajectory_mode: str = "straight",
    turn_rate_rad_s: float = 0.45,
) -> PairedRGBThermalScene:
    """Return a lightweight view of ``paired`` with targets moved to exact position at ``t_s`` (vx=vy=0)."""

    new_ext: list[ExtendedTargetSpec] = []
    for tgt in paired.targets_ext:
        nx, ny = target_position_at_time(tgt, t_s, trajectory_mode=trajectory_mode, turn_rate_rad_s=turn_rate_rad_s)
        new_ext.append(replace(tgt, wx=nx, wy=ny, vx_mps=0.0, vy_mps=0.0))
    return replace(paired, targets_ext=new_ext)


def project_person_boxes_at_timestamp(
    paired: PairedRGBThermalScene,
    *,
    timestamp_s: float,
    view_idx: int = 0,
    trajectory_mode: str = "straight",
    turn_rate_rad_s: float = 0.45,
) -> list[dict[str, Any]]:
    """Project exact 3D ground-truth person bounding boxes at ``timestamp_s`` into ``view_idx``."""

    from .mr29_multiview_multimodal_simulation import project_paired_person_boxes

    shifted = _scene_shifted_to_time(paired, timestamp_s, trajectory_mode=trajectory_mode, turn_rate_rad_s=turn_rate_rad_s)
    return project_paired_person_boxes(shifted, view_idx=view_idx, view_time_s=0.0)


def render_scheduled_swarm_views(
    paired: PairedRGBThermalScene,
    schedule: SwarmSchedule,
    *,
    trajectory_mode: str = "straight",
    turn_rate_rad_s: float = 0.45,
    base_time_offset_s: float = 0.0,
) -> dict[str, Any]:
    """Render exact paired RGB (`uint8`) and Thermal (`float32 [0,1]`) views following ``schedule``."""

    sc = paired.base_scene
    H, W = sc.img_h, sc.img_w
    K = sc.K
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    d_cam = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones((H, W), dtype=np.float64)], axis=-1)

    th_views: dict[int, np.ndarray] = {}
    rgb_views: dict[int, np.ndarray] = {}
    timestamps_by_view: dict[int, float] = {}
    sx_px, sy_px = paired.rgb_shift_px

    for obs in schedule.observations:
        vi = obs.view_idx
        t_abs = float(base_time_offset_s) + float(obs.timestamp_s)
        timestamps_by_view[vi] = t_abs
        paired_t = _scene_shifted_to_time(paired, t_abs, trajectory_mode=trajectory_mode, turn_rate_rad_s=turn_rate_rad_s)

        M = sc.Ms_true[vi]
        R = M[:, :3]
        cam_c = av.camera_center_from_m3x4(M)
        dirs_w = np.einsum("ij,hwj->hwi", R.T, d_cam)
        dz = np.where(np.abs(dirs_w[..., 2]) > 1e-6, dirs_w[..., 2], 1e-6)

        t_g = (sc.altitude_m - cam_c[2]) / dz
        wx_g = cam_c[0] + dirs_w[..., 0] * t_g
        wy_g = cam_c[1] + dirs_w[..., 1] * t_g
        if abs(paired.terrain_relief_m) > 1e-4:
            z_g = _sample_ground_z(paired, wx_g, wy_g)
            t_g = (z_g - cam_c[2]) / dz
            wx_g = cam_c[0] + dirs_w[..., 0] * t_g
            wy_g = cam_c[1] + dirs_w[..., 1] * t_g

        th_g, rgb_g, _, _, _ = _paint_paired_targets(paired_t, wx_g, wy_g, cam_c, dirs_w, view_time_s=0.0)
        hit_c, temp_c, rgb_c = _trace_canopy_rays_paired(paired, cam_c, dirs_w)

        th_im = ndimage.gaussian_filter(np.where(hit_c, temp_c, th_g), sigma=0.65)
        rgb_im = np.where(hit_c[:, :, None], rgb_c, rgb_g)
        for c in range(3):
            rgb_im[:, :, c] = ndimage.gaussian_filter(rgb_im[:, :, c], sigma=0.45)

        rng_v = np.random.default_rng(sc.seed * 1009 + vi * 37 + int(round(t_abs * 100)) * 7 + 13)
        th_im = np.clip(th_im + rng_v.normal(0.0, 0.014, size=th_im.shape), 0.0, 1.0).astype(np.float32)
        rgb_im = np.clip(rgb_im + rng_v.normal(0.0, 0.012, size=rgb_im.shape), 0.0, 1.0).astype(np.float32)

        if abs(sx_px) > 1e-4 or abs(sy_px) > 1e-4:
            for c in range(3):
                rgb_im[:, :, c] = ndimage.shift(rgb_im[:, :, c], shift=(sy_px, sx_px), order=1, mode="nearest")

        th_views[vi] = th_im
        rgb_views[vi] = np.clip(np.round(rgb_im * 255.0), 0, 255).astype(np.uint8)

    return {
        "thermal_views": th_views,
        "rgb_views": rgb_views,
        "timestamps_by_view": timestamps_by_view,
        "ref_timestamp_s": float(base_time_offset_s) + float(schedule.ref_timestamp_s),
    }


# ---------------------------------------------------------------------------
# 5. Ghost-Detection Attribution & Motion-Compensated Multi-View Fusion
# ---------------------------------------------------------------------------


def analyze_ghost_detections(
    paired: PairedRGBThermalScene,
    schedule: SwarmSchedule,
    preds_at_op: Sequence[dict[str, Any]],
    *,
    image_id: str,
    trajectory_mode: str = "straight",
    turn_rate_rad_s: float = 0.45,
    base_time_offset_s: float = 0.0,
) -> dict[str, Any]:
    """Decompose operating-point FPs into motion-induced GHOST detections vs background FPs."""

    ref_t = float(base_time_offset_s) + float(schedule.ref_timestamp_s)
    gt_ref_dicts = project_person_boxes_at_timestamp(
        paired, timestamp_s=ref_t, view_idx=0, trajectory_mode=trajectory_mode, turn_rate_rad_s=turn_rate_rad_s
    )
    gts_ref = [EvaluationGroundTruth(image_id, d["target_id"], d["box_xyxy"]) for d in gt_ref_dicts]
    ep = [EvaluationPrediction(image_id, list(p["box"]), float(p["confidence"])) for p in preds_at_op]
    matches = _match_predictions_at_iou(gts_ref, ep, 0.25)

    unique_ts = sorted({round(float(base_time_offset_s) + float(o.timestamp_s), 3) for o in schedule.observations})
    trail_boxes: list[list[float]] = []
    for ts in unique_ts:
        if abs(ts - ref_t) < 0.02:
            continue
        for d in project_person_boxes_at_timestamp(
            paired, timestamp_s=ts, view_idx=0, trajectory_mode=trajectory_mode, turn_rate_rad_s=turn_rate_rad_s
        ):
            trail_boxes.append(list(d["box_xyxy"]))

    tp_cnt = 0
    ghost_fp = 0
    bg_fp = 0
    center_errs: list[float] = []
    for pred, mgt, _ in matches:
        if mgt is not None:
            tp_cnt += 1
            pcx, pcy = 0.5 * (pred.box[0] + pred.box[2]), 0.5 * (pred.box[1] + pred.box[3])
            gcx, gcy = 0.5 * (mgt.box[0] + mgt.box[2]), 0.5 * (mgt.box[1] + mgt.box[3])
            center_errs.append(math.hypot(pcx - gcx, pcy - gcy))
        else:
            pb = pred.box
            pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
            is_ghost = False
            for tb in trail_boxes:
                tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
                if float(box_iou(pb, tb)) >= 0.15 or math.hypot(pcx - tcx, pcy - tcy) <= 28.0:
                    is_ghost = True
                    break
            if is_ghost:
                ghost_fp += 1
            else:
                bg_fp += 1

    return {
        "n_gt": len(gts_ref),
        "tp_iou25": tp_cnt,
        "total_fp": ghost_fp + bg_fp,
        "ghost_fp": ghost_fp,
        "background_fp": bg_fp,
        "mean_center_err_px": round(float(np.mean(center_errs)), 3) if center_errs else float("nan"),
    }


def run_motion_compensated_mv_fusion(
    paired: PairedRGBThermalScene,
    schedule: SwarmSchedule,
    per_view_th_preds: Mapping[int, list[EvaluationPrediction]],
    *,
    image_id: str,
    mode: str = "deployable_estimated",
    th_conf_floor: float = 0.50,
    th_rescue_conf: float = 0.995,
    trajectory_mode: str = "straight",
    turn_rate_rad_s: float = 0.45,
) -> list[EvaluationPrediction]:
    """Compensate inter-view target motion in reference-plane coordinates before MR-25 consensus."""

    sc = paired.base_scene
    Ms = np.stack(sc.Ms_used, axis=0)
    vids = [o.view_idx for o in schedule.observations]
    ts_by_view = {o.view_idx: float(o.timestamp_s) for o in schedule.observations}
    ref_t = float(schedule.ref_timestamp_s)

    proj = project_multiview_detections(
        per_view_preds=dict(per_view_th_preds),
        view_indices=vids,
        extrinsics_m3x4=Ms,
        ref_index=sc.ref_idx,
        K=sc.K,
        distance_d=sc.altitude_m,
        tilt_x_deg=0.0,
        tilt_y_deg=0.0,
        projection_mode="center_scale",
        source_conf_floor=th_conf_floor,
    )
    if not proj:
        return []

    px_per_m = float(sc.K[0, 0]) / max(float(sc.altitude_m), 1.0)
    compensated: list[ProjectedDetection] = []

    if mode == "oracle_gt_motion":
        gt_by_tid_t0 = {t.target_id: t for t in paired.targets_ext if t.is_person}
        for p in proj:
            t_obs = ts_by_view.get(int(p.view_index), ref_t)
            dt = t_obs - ref_t
            bx = list(p.box_ref)
            if abs(dt) > 1e-5 and gt_by_tid_t0:
                pcx, pcy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                best_shift = (0.0, 0.0)
                best_dist = 1e9
                for tgt in gt_by_tid_t0.values():
                    tx_obs, ty_obs = target_position_at_time(tgt, t_obs, trajectory_mode=trajectory_mode, turn_rate_rad_s=turn_rate_rad_s)
                    tx_ref, ty_ref = target_position_at_time(tgt, ref_t, trajectory_mode=trajectory_mode, turn_rate_rad_s=turn_rate_rad_s)
                    u_obs = sc.K[0, 0] * tx_obs / sc.altitude_m + sc.K[0, 2]
                    v_obs = sc.K[1, 1] * ty_obs / sc.altitude_m + sc.K[1, 2]
                    u_ref = sc.K[0, 0] * tx_ref / sc.altitude_m + sc.K[0, 2]
                    v_ref = sc.K[1, 1] * ty_ref / sc.altitude_m + sc.K[1, 2]
                    d = math.hypot(pcx - u_obs, pcy - v_obs)
                    if d < best_dist and d <= 45.0:
                        best_dist = d
                        best_shift = (u_ref - u_obs, v_ref - v_obs)
                bx = [
                    float(np.clip(bx[0] + best_shift[0], 0.0, sc.img_w)),
                    float(np.clip(bx[1] + best_shift[1], 0.0, sc.img_h)),
                    float(np.clip(bx[2] + best_shift[0], 0.0, sc.img_w)),
                    float(np.clip(bx[3] + best_shift[1], 0.0, sc.img_h)),
                ]
            compensated.append(replace(p, box_ref=bx))
    elif mode == "deployable_estimated":
        by_t: dict[float, list[ProjectedDetection]] = {}
        for p in proj:
            by_t.setdefault(ts_by_view.get(int(p.view_index), ref_t), []).append(p)
        sorted_ts = sorted(by_t.keys())
        vel_samples: list[tuple[float, float]] = []
        for i in range(len(sorted_ts) - 1):
            t1, t2 = sorted_ts[i], sorted_ts[i + 1]
            dt = t2 - t1
            if dt < 0.02:
                continue
            for p1 in by_t[t1]:
                c1x, c1y = 0.5 * (p1.box_ref[0] + p1.box_ref[2]), 0.5 * (p1.box_ref[1] + p1.box_ref[3])
                best_d, best_v = 1e9, None
                max_step = max(12.0, 4.5 * px_per_m * dt)
                for p2 in by_t[t2]:
                    c2x, c2y = 0.5 * (p2.box_ref[0] + p2.box_ref[2]), 0.5 * (p2.box_ref[1] + p2.box_ref[3])
                    d = math.hypot(c2x - c1x, c2y - c1y)
                    if d < best_d and d <= max_step:
                        best_d = d
                        best_v = ((c2x - c1x) / dt, (c2y - c1y) / dt)
                if best_v is not None:
                    vel_samples.append(best_v)
        if len(vel_samples) >= 3:
            vx_est = float(np.median([v[0] for v in vel_samples]))
            vy_est = float(np.median([v[1] for v in vel_samples]))
        else:
            vx_est, vy_est = 0.0, 0.0
        for p in proj:
            dt = ts_by_view.get(int(p.view_index), ref_t) - ref_t
            bx = [
                float(np.clip(p.box_ref[0] - vx_est * dt, 0.0, sc.img_w)),
                float(np.clip(p.box_ref[1] - vy_est * dt, 0.0, sc.img_h)),
                float(np.clip(p.box_ref[2] - vx_est * dt, 0.0, sc.img_w)),
                float(np.clip(p.box_ref[3] - vy_est * dt, 0.0, sc.img_h)),
            ]
            compensated.append(replace(p, box_ref=bx))
    else:
        raise ValueError(f"Unknown motion-compensation mode: {mode!r}")

    fused, _ = fuse_projected_detections(
        compensated,
        image_id=image_id,
        method="F_mv_consensus",
        all_view_indices=vids,
        extrinsics_m3x4=Ms,
        ref_index=sc.ref_idx,
        K=sc.K,
        distance_d=sc.altitude_m,
        tilt_x_deg=0.0,
        tilt_y_deg=0.0,
        assoc_iou=0.25,
        center_dist_px=18.0,
        baseline_length_scale=0.65,
        min_distinct_views=2,
        single_view_rescue_conf=th_rescue_conf,
    )
    return fused


__all__ = [
    "ScheduledObservation",
    "SwarmSchedule",
    "analyze_ghost_detections",
    "apply_formation_to_scene",
    "assert_mr30_split_allowed",
    "build_swarm_formation_poses",
    "build_swarm_observation_schedule",
    "official_aos_swarm_dataset_audit",
    "project_person_boxes_at_timestamp",
    "render_scheduled_swarm_views",
    "run_motion_compensated_mv_fusion",
    "target_position_at_time",
]
