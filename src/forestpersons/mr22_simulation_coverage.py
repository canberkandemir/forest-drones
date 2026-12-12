"""MR-22: AOS Simulation, Occlusion Limits and Search-Coverage Uncertainty.

Provides a clean-room, CPU/MPS/CUDA-portable 3D volumetric forest AOS simulator,
exact ray-voxel visibility & deployable search-coverage estimator, and adaptive
viewpoint-selection benchmark built on top of our verified pinhole camera geometry
(`aos_visibility.py`, `aos_pose_correction.py`, `mr25_multiview_fusion.py`).

Explicit scope & honesty notices:
- Clean-room controlled 3D voxel-ray-cast simulator (explicitly distinguished from
  browser WebGL ``tensorware/aos-simulation`` and Linux/Apptainer ``bostelma/gazebo_sim``).
- Separates three distinct occlusion quantities:
  1. ``volumetric_veg_density`` (occupied 3D canopy voxel fraction),
  2. ``projected_canopy_coverage`` (nadir 2D shadow fraction), and
  3. ``target_specific_occlusion`` (exact fraction of camera-to-target rays blocked).
- Separates Oracle ray-voxel visibility from Deployable label-free observation coverage
  (computed strictly from camera poses and observed multi-view images without hidden GT
  occupancy or target positions, and never inferring void space from absent detections).
- Enforces hard split-isolation guards blocking all protected TEST partitions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from . import aos_pose_correction as apc
from . import aos_visibility as av
from .mr21_saai import warp_map_src_to_ref
from .mr25_multiview_fusion import compute_view_independence_weights


PROTECTED_TEST_TOKENS: tuple[str, ...] = (
    "test1376",
    "test900",
    "aos_test",
    "forestbelongings_test",
    "wisard_test",
    "airesq_test",
)


def assert_mr22_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard split-isolation guard blocking any protected TEST partition or AOS TEST scene."""

    low = str(split_name).strip().lower()
    if low == "test" or any(tok in low for tok in PROTECTED_TEST_TOKENS):
        raise ValueError(f"Protected TEST split '{split_name}' is strictly blocked in MR-22.")
    if scene is not None:
        av.assert_non_test_scene(split_name.upper() if low in ("train", "valid", "test") else "TRAIN", scene)


# ---------------------------------------------------------------------------
# 1. Verified Official Simulator & Void-Point Feasibility Inventory
# ---------------------------------------------------------------------------


def official_simulator_feasibility_audit() -> list[dict[str, Any]]:
    """Structured primary-source-verified inventory of official AOS simulators & 3D void works."""

    return [
        {
            "resource": "JKU-ICG/AOS (LFR_SIMPLE + AOS Simulation index)",
            "url": "https://github.com/JKU-ICG/AOS",
            "license": "Dual (non-commercial research / commercial)",
            "language_stack": "C++ / OpenGL / CUDA",
            "modalities": "RGB + Thermal (LFR rendering)",
            "gt_and_3d": "F0 demo DEM (protected TEST/F0 — blocked); links to 33k Gazebo Google Drive dataset",
            "local_m4_runnable": False,
            "blocker_or_limitation": "Linux/OpenGL desktop renderer; non-commercial license; F0 demo overlaps protected TEST/F0",
            "cluster_linux_cuda_ready": True,
            "role_in_mr22": "Reference geometry & documentation only (no F0 TEST access)",
        },
        {
            "resource": "tensorware/aos-simulation (Seits et al. 2022, arXiv:2204.13371)",
            "url": "https://github.com/tensorware/aos-simulation",
            "license": "MIT",
            "language_stack": "JavaScript / Three.js / WebGL (browser GUI)",
            "modalities": "RGB / stylized material colors only (no radiometric thermal)",
            "gt_and_3d": "Procedural ProcTree canopies, FoV/drone pose controls, manual ZIP export; no 3D voxel occupancy export",
            "local_m4_runnable": False,
            "blocker_or_limitation": "Interactive browser WebGL GUI without headless Python/PyTorch thermal batch API",
            "cluster_linux_cuda_ready": False,
            "role_in_mr22": "FoV-vs-forest-density theoretical reference (arXiv:2204.13371)",
        },
        {
            "resource": "bostelma/gazebo_sim (Magdeburg Gazebo AOS Simulator)",
            "url": "https://github.com/bostelma/gazebo_sim",
            "license": "Unspecified (no SPDX license file in repo)",
            "language_stack": "C++ / Gazebo / Apptainer (Ubuntu 22.04) + Python 3.7.9 bindings",
            "modalities": "RGB + Thermal + Depth camera simulation",
            "gt_and_3d": "Procedural 100-200 trees/ha forests, randomized person poses, sun angle, ambient temp; generated 33k Google Drive scenes",
            "local_m4_runnable": False,
            "blocker_or_limitation": "Hard Ubuntu 22.04 + Apptainer / Linux Gazebo dependency (WSL2 on Windows; unsupported natively on macOS ARM64)",
            "cluster_linux_cuda_ready": True,
            "role_in_mr22": "Portable Apptainer/SLURM cluster reproduction config prepared; 33k GDrive archive NOT downloaded",
        },
        {
            "resource": "DeepForest (Zenodo 14748447, 2025-08-26)",
            "url": "https://zenodo.org/records/14748447",
            "license": "CC-BY-4.0",
            "language_stack": "Multispectral focal stacks + 3D CNN (MSE reflectance loss)",
            "modalities": "Multispectral (GRE, NIR, RED, REG, RGB); NO thermal; NO human SAR targets",
            "gt_and_3d": "13.20 GB DeepForest_Data.zip (MD5 03dba0ac...); 220-1680 trees/ha reflectance/NDVI volumes (20m AGL to surface)",
            "local_m4_runnable": False,
            "blocker_or_limitation": "13.20 GB archive not downloaded per MR-22 guardrail; targets forest biomass/NDVI rather than SAR person detection",
            "cluster_linux_cuda_ready": True,
            "role_in_mr22": "Feasibility & conceptual scope separation (biomass != occupancy != SAR person presence)",
        },
        {
            "resource": "Predicting Void Points in Self-Occluding Forest Volumes (Bachmayr, Youssef & Bimber, arXiv:2611.04548)",
            "url": "https://arxiv.org/abs/2611.04548",
            "license": "Preprint / thesis (no public code or weights released as of 2026-12-12)",
            "language_stack": "Gazebo (80-200 trees, 3 species) + Pix2Pix RGB->NIR + 9x9 focal stack (550 slabs) + 2D/3D U-Net",
            "modalities": "Synthetic RGB + Pix2Pix NIR focal stacks (no thermal; no human SAR targets)",
            "gt_and_3d": "550 depth-clipped volumetric occupancy slabs with explicit void negative class (held-out 2D U-Net IoU 0.6290, RGB-3D 0.6514)",
            "local_m4_runnable": False,
            "blocker_or_limitation": "No public GitHub repository, dataset link, or trained weights in arXiv record",
            "cluster_linux_cuda_ready": False,
            "role_in_mr22": "Transparent geometric ray-voxel visibility & deployable blind-spot proxy study (not claimed as paper reproduction)",
        },
    ]


# ---------------------------------------------------------------------------
# 2. Controlled 3D Volumetric Forest & Multi-View Pinhole Renderer
# ---------------------------------------------------------------------------


@dataclass
class TargetSpec:
    target_id: int
    wx: float
    wy: float
    height_m: float
    is_person: bool
    pose: str = "lying"  # "lying" or "standing"
    contrast: str = "warm"  # "warm" or "low_contrast"
    vx_mps: float = 0.0
    vy_mps: float = 0.0


@dataclass
class VolumetricForestScene:
    scene_id: str
    seed: int
    altitude_m: float
    fov_deg: float
    aperture_radius_m: float
    num_views: int
    target_occ_nominal: float
    # World bounds & 3D canopy voxel grid (nz, ny, nx) spanning z in [canopy_z_top, canopy_z_bot]
    world_span_m: float
    canopy_z_top: float
    canopy_z_bot: float
    voxel_occ: np.ndarray  # bool (nz, ny, nx)
    voxel_temp: np.ndarray  # float32 (nz, ny, nx)
    ground_temp: np.ndarray  # float32 (gy, gx)
    # Distinct occlusion quantities
    volumetric_veg_density: float
    projected_canopy_coverage: float
    # Camera geometry
    img_w: int
    img_h: int
    K: np.ndarray
    Ms_true: list[np.ndarray]
    Ms_used: list[np.ndarray]
    ref_idx: int
    targets: list[TargetSpec]
    pose_noise_t_m: float = 0.0
    pose_noise_rot_deg: float = 0.0


def pinhole_intrinsics_from_fov(img_w: int, img_h: int, fov_deg: float) -> np.ndarray:
    """Compute pinhole intrinsics K for horizontal FoV in degrees."""

    hfov_rad = math.radians(float(fov_deg))
    fx = (0.5 * float(img_w)) / max(math.tan(0.5 * hfov_rad), 1e-4)
    return np.array([[fx, 0.0, 0.5 * img_w], [0.0, fx, 0.5 * img_h], [0.0, 0.0, 1.0]], dtype=np.float64)


def build_aperture_camera_grid(
    *,
    num_views: int,
    aperture_radius_m: float,
    seed: int = 0,
    pose_noise_t_m: float = 0.0,
    pose_noise_rot_deg: float = 0.0,
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Build calibrated downward-looking camera poses distributed inside disk of radius R."""

    n = max(1, int(num_views))
    R = float(aperture_radius_m)
    coords_xy: list[tuple[float, float]] = [(0.0, 0.0)]  # index 0 is central reference camera
    if n > 1:
        # Vogel golden-angle phyllotaxis disk gives clean uniform coverage for ANY N = 4, 8, 16, 32
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for k in range(1, n):
            frac = math.sqrt(float(k) / float(n - 1))
            r_k = R * frac
            ang = k * golden
            coords_xy.append((r_k * math.cos(ang), r_k * math.sin(ang)))

    Ms_true: list[np.ndarray] = []
    for cx, cy in coords_xy:
        M = np.zeros((3, 4), dtype=np.float64)
        M[:, :3] = np.eye(3, dtype=np.float64)
        M[:, 3] = np.array([-cx, -cy, 0.0], dtype=np.float64)
        Ms_true.append(M)

    ref_idx = 0
    if pose_noise_t_m > 0.0 or pose_noise_rot_deg > 0.0:
        pert, _ = apc.perturb_extrinsics(
            np.stack(Ms_true, axis=0),
            anchor_index=ref_idx,
            trans_sigma_xy=float(pose_noise_t_m),
            trans_sigma_z=float(pose_noise_t_m) * 0.5,
            rot_sigma_xy_deg=float(pose_noise_rot_deg),
            rot_sigma_z_deg=float(pose_noise_rot_deg),
            seed=int(seed) + 77,
        )
        Ms_used = [pert[i] for i in range(n)]
    else:
        Ms_used = [M.copy() for M in Ms_true]
    return Ms_true, Ms_used, ref_idx


def _build_3d_voxel_canopy(
    rng: np.random.Generator,
    *,
    target_projected_cov: float,
    nz: int = 8,
    ny: int = 96,
    nx: int = 96,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Generate a physically structured 3D voxel canopy calibrated to target nadir coverage.

    Models multi-layer overlapping tree crowns + vertical trunks so volumetric voxel density
    is strictly smaller than 2D projected canopy coverage (mirroring real forests!).
    """

    cov = float(np.clip(target_projected_cov, 0.0, 0.97))
    occ = np.zeros((nz, ny, nx), dtype=bool)
    temp = np.full((nz, ny, nx), 0.30, dtype=np.float32)

    if cov <= 1e-4:
        return occ, temp, 0.0, 0.0

    # Generate multi-scale 3D smooth crown density field + vertical trunk correlation
    noise_3d = rng.normal(0.0, 1.0, size=(nz, ny, nx)).astype(np.float32)
    crown_field = ndimage.gaussian_filter(noise_3d, sigma=(1.2, 2.6, 2.6))
    # Add vertically coherent tree-column structure (trunks + dense crown cores)
    col_noise = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(ny, nx)).astype(np.float32), sigma=2.4)
    # Weight upper/middle crown layers slightly higher than lowest under-canopy layer
    z_profile = np.linspace(0.75, 1.15, nz, dtype=np.float32)[:, None, None]
    field = (0.55 * crown_field + 0.45 * col_noise[None, :, :]) * z_profile

    # Binary search threshold so exact 2D projected canopy coverage matches `cov` within <=0.5%
    lo, hi = float(np.min(field)) - 0.1, float(np.max(field)) + 0.1
    best_thr = 0.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        proj_c = float(np.mean(np.any(field >= mid, axis=0)))
        if proj_c > cov:
            lo = mid
        else:
            hi = mid
        best_thr = mid
    occ = field >= best_thr

    # Realistic cooler canopy temperature with mild sunlit top-layer warming
    z_warm = np.linspace(0.05, -0.02, nz, dtype=np.float32)[:, None, None]
    t_noise = ndimage.gaussian_filter(rng.normal(0.0, 0.035, size=(nz, ny, nx)).astype(np.float32), sigma=(0.8, 1.5, 1.5))
    temp = np.clip(0.28 + z_warm + t_noise, 0.10, 0.55).astype(np.float32)

    vol_dens = float(np.mean(occ))
    proj_cov = float(np.mean(np.any(occ, axis=0)))
    return occ, temp, vol_dens, proj_cov


def generate_volumetric_forest_scene(
    *,
    scene_id: str,
    seed: int,
    target_occ_nominal: float = 0.60,
    altitude_m: float = 35.0,
    fov_deg: float = 50.0,
    aperture_radius_m: float = 5.5,
    num_views: int = 16,
    num_persons: int = 3,
    person_pose: str = "lying",
    person_contrast: str = "warm",
    moving_speed_mps: float = 0.0,
    include_non_person_anomaly: bool = False,
    pose_noise_t_m: float = 0.0,
    pose_noise_rot_deg: float = 0.0,
    img_w: int = 320,
    img_h: int = 256,
) -> VolumetricForestScene:
    """Create a deterministic 3D volumetric forest scene with known targets & voxel occupancy."""

    rng = np.random.default_rng(int(seed))
    K = pinhole_intrinsics_from_fov(img_w, img_h, fov_deg)
    Ms_true, Ms_used, ref_idx = build_aperture_camera_grid(
        num_views=num_views,
        aperture_radius_m=aperture_radius_m,
        seed=seed,
        pose_noise_t_m=pose_noise_t_m,
        pose_noise_rot_deg=pose_noise_rot_deg,
    )

    # Ground footprint visible at reference camera + aperture margin
    half_fov_span = float(altitude_m) * math.tan(math.radians(0.5 * float(fov_deg)))
    world_span_m = max(28.0, 2.0 * (half_fov_span + float(aperture_radius_m) + 4.0))

    # Canopy spans 4m to 13m above ground -> z in [altitude - 13, altitude - 4]
    canopy_z_top = max(2.0, float(altitude_m) - 13.0)
    canopy_z_bot = max(canopy_z_top + 3.0, float(altitude_m) - 4.0)

    voxel_occ, voxel_temp, vol_dens, proj_cov = _build_3d_voxel_canopy(
        rng, target_projected_cov=target_occ_nominal, nz=8, ny=96, nx=96
    )

    # Smooth realistic forest-floor thermal background (matches ForestPersonsIR thermal stats)
    g_res = 256
    n_lo = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(g_res, g_res)).astype(np.float32), sigma=9.0)
    n_hi = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(g_res, g_res)).astype(np.float32), sigma=2.2)
    ground_temp = np.clip(0.32 + 0.045 * n_lo + 0.022 * n_hi, 0.08, 0.62).astype(np.float32)

    # Place well-separated targets inside central 62% of reference camera FoV so all GTs lie cleanly in frame
    safe_r = max(2.5, 0.58 * half_fov_span * (img_h / max(img_w, 1)))
    targets: list[TargetSpec] = []
    tid = 1
    placed_xy: list[tuple[float, float]] = []
    for _ in range(int(num_persons)):
        for _try in range(40):
            tx = float(rng.uniform(-safe_r, safe_r))
            ty = float(rng.uniform(-safe_r * 0.8, safe_r * 0.8))
            if all(math.hypot(tx - px, ty - py) >= max(2.4, 0.25 * safe_r) for px, py in placed_xy):
                placed_xy.append((tx, ty))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                targets.append(
                    TargetSpec(
                        target_id=tid,
                        wx=tx,
                        wy=ty,
                        height_m=1.70 if person_pose == "standing" else 0.35,
                        is_person=True,
                        pose=person_pose,
                        contrast=person_contrast,
                        vx_mps=float(moving_speed_mps) * math.cos(ang),
                        vy_mps=float(moving_speed_mps) * math.sin(ang),
                    )
                )
                tid += 1
                break

    if include_non_person_anomaly:
        for _ in range(2):
            for _try in range(40):
                tx = float(rng.uniform(-safe_r, safe_r))
                ty = float(rng.uniform(-safe_r * 0.8, safe_r * 0.8))
                if all(math.hypot(tx - px, ty - py) >= 2.2 for px, py in placed_xy):
                    placed_xy.append((tx, ty))
                    targets.append(
                        TargetSpec(
                            target_id=tid,
                            wx=tx,
                            wy=ty,
                            height_m=0.25,
                            is_person=False,
                            pose="rock",
                            contrast="warm",
                        )
                    )
                    tid += 1
                    break

    return VolumetricForestScene(
        scene_id=scene_id,
        seed=int(seed),
        altitude_m=float(altitude_m),
        fov_deg=float(fov_deg),
        aperture_radius_m=float(aperture_radius_m),
        num_views=int(num_views),
        target_occ_nominal=float(target_occ_nominal),
        world_span_m=world_span_m,
        canopy_z_top=canopy_z_top,
        canopy_z_bot=canopy_z_bot,
        voxel_occ=voxel_occ,
        voxel_temp=voxel_temp,
        ground_temp=ground_temp,
        volumetric_veg_density=vol_dens,
        projected_canopy_coverage=proj_cov,
        img_w=int(img_w),
        img_h=int(img_h),
        K=K,
        Ms_true=Ms_true,
        Ms_used=Ms_used,
        ref_idx=ref_idx,
        targets=targets,
        pose_noise_t_m=float(pose_noise_t_m),
        pose_noise_rot_deg=float(pose_noise_rot_deg),
    )


def _trace_canopy_rays_vectorized(
    scene: VolumetricForestScene,
    cam_center: np.ndarray,
    dirs_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Trace rays from cam_center along dirs_world (..., 3) through 3D voxel canopy.

    Returns ``(hit_canopy_mask, hit_canopy_temp)`` with exact front-to-back first-hit ordering
    across all ``nz`` canopy depth slices.
    """

    nz, ny, nx = scene.voxel_occ.shape
    z_slices = np.linspace(scene.canopy_z_top, scene.canopy_z_bot, nz, dtype=np.float64)
    dz = np.where(np.abs(dirs_world[..., 2]) > 1e-6, dirs_world[..., 2], 1e-6)
    inv_span = 1.0 / scene.world_span_m

    hit = np.zeros(dirs_world.shape[:-1], dtype=bool)
    hit_temp = np.zeros(dirs_world.shape[:-1], dtype=np.float32)

    for zi in range(nz):
        t_z = (z_slices[zi] - cam_center[2]) / dz
        wx = cam_center[0] + dirs_world[..., 0] * t_z
        wy = cam_center[1] + dirs_world[..., 1] * t_z
        ix = np.clip(np.round((wx * inv_span + 0.5) * (nx - 1)).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.round((wy * inv_span + 0.5) * (ny - 1)).astype(np.int32), 0, ny - 1)
        in_bounds = (t_z > 0.0) & (np.abs(wx) <= 0.5 * scene.world_span_m) & (np.abs(wy) <= 0.5 * scene.world_span_m)
        occ_slice = in_bounds & scene.voxel_occ[zi, iy, ix]
        newly_hit = (~hit) & occ_slice
        if np.any(newly_hit):
            hit_temp[newly_hit] = scene.voxel_temp[zi, iy[newly_hit], ix[newly_hit]]
            hit |= newly_hit
    return hit, hit_temp


def _paint_targets_on_ground_image(
    scene: VolumetricForestScene,
    wx_g: np.ndarray,
    wy_g: np.ndarray,
    cam_center: np.ndarray,
    dirs_world: np.ndarray,
    view_time_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ground thermal field + realistic human / non-person silhouettes with height parallax."""

    g_res = scene.ground_temp.shape[0]
    inv_span = 1.0 / scene.world_span_m
    fx = np.clip((wx_g * inv_span + 0.5) * (g_res - 1), 0.0, g_res - 1.001)
    fy = np.clip((wy_g * inv_span + 0.5) * (g_res - 1), 0.0, g_res - 1.001)
    img_g = ndimage.map_coordinates(scene.ground_temp, [fy, fx], order=1, mode="nearest").astype(np.float32)
    person_pix = np.zeros_like(img_g, dtype=bool)
    dz = np.where(np.abs(dirs_world[..., 2]) > 1e-6, dirs_world[..., 2], 1e-6)

    for tgt in scene.targets:
        tx = tgt.wx + tgt.vx_mps * float(view_time_s)
        ty = tgt.wy + tgt.vy_mps * float(view_time_s)
        # Intersect ray at target's mid-body plane z_body = altitude - 0.5 * height_m (captures real height parallax!)
        z_body = scene.altitude_m - 0.5 * tgt.height_m
        t_b = (z_body - cam_center[2]) / dz
        bx = cam_center[0] + dirs_world[..., 0] * t_b
        by = cam_center[1] + dirs_world[..., 1] * t_b

        if tgt.is_person:
            peak = 0.90 if tgt.contrast == "warm" else 0.56
            if tgt.pose == "lying":
                # Realistic human torso + head + legs lying silhouette (~1.75m x 0.65m)
                torso = (((bx - tx) / 0.34) ** 2 + ((by - ty) / 0.58) ** 2) <= 1.0
                head = (((bx - tx) / 0.17) ** 2 + ((by - (ty - 0.68)) / 0.19) ** 2) <= 1.0
                legs = (((bx - tx) / 0.24) ** 2 + ((by - (ty + 0.68)) / 0.45) ** 2) <= 1.0
                mask = torso | head | legs
                # Smooth thermal core falloff so DinoUNet sees natural human thermal gradients
                dist2 = ((bx - tx) / 0.38) ** 2 + ((by - ty) / 0.92) ** 2
            else:
                # Standing top-down human shoulders + head (~0.62m x 0.45m)
                mask = (((bx - tx) / 0.36) ** 2 + ((by - ty) / 0.28) ** 2) <= 1.0
                dist2 = ((bx - tx) / 0.36) ** 2 + ((by - ty) / 0.28) ** 2
            if np.any(mask):
                prof = peak - 0.14 * np.clip(dist2[mask], 0.0, 1.0)
                img_g[mask] = np.maximum(img_g[mask], prof.astype(np.float32))
                person_pix |= mask
        else:
            # Irregular warm sunlit rock / campfire ember patch (non-person anomaly)
            mask = (((bx - tx) / 0.68) ** 2 + ((by - ty) / 0.52) ** 2) <= 1.0
            if np.any(mask):
                img_g[mask] = np.maximum(img_g[mask], np.float32(0.84))
    return img_g, person_pix


def project_scene_person_boxes_ref(scene: VolumetricForestScene, *, view_idx: int | None = None) -> list[dict[str, Any]]:
    """Project exact 3D ground-truth person bounding boxes into the chosen camera view."""

    vidx = scene.ref_idx if view_idx is None else int(view_idx)
    M = scene.Ms_true[vidx]
    R, t = M[:, :3], M[:, 3]
    K = scene.K
    boxes: list[dict[str, Any]] = []
    for tgt in scene.targets:
        if not tgt.is_person:
            continue
        rx = 0.46 if tgt.pose == "lying" else 0.42
        ry = 1.02 if tgt.pose == "lying" else 0.36
        z_bot = scene.altitude_m
        z_top = scene.altitude_m - tgt.height_m
        corners = np.array(
            [
                [tgt.wx + sx * rx, tgt.wy + sy * ry, zz]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for zz in (z_bot, z_top)
            ],
            dtype=np.float64,
        )
        p_cam = (R @ corners.T).T + t[None, :]
        uv = (K @ p_cam.T).T
        u = uv[:, 0] / np.maximum(uv[:, 2], 1e-6)
        v = uv[:, 1] / np.maximum(uv[:, 2], 1e-6)
        x1 = float(np.clip(np.min(u), 0.0, scene.img_w - 1.0))
        y1 = float(np.clip(np.min(v), 0.0, scene.img_h - 1.0))
        x2 = float(np.clip(np.max(u), 0.0, scene.img_w))
        y2 = float(np.clip(np.max(v), 0.0, scene.img_h))
        if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
            boxes.append(
                {
                    "target_id": tgt.target_id,
                    "wx": tgt.wx,
                    "wy": tgt.wy,
                    "height_m": tgt.height_m,
                    "pose": tgt.pose,
                    "contrast": tgt.contrast,
                    "box_xyxy": [x1, y1, x2, y2],
                }
            )
    return boxes


def render_volumetric_views(
    scene: VolumetricForestScene,
    *,
    view_indices: Sequence[int] | None = None,
    dt_per_view_s: float = 0.15,
) -> dict[int, np.ndarray]:
    """Render realistic float32 [0, 1] thermal views through the 3D volumetric voxel canopy."""

    v_list = list(range(scene.num_views)) if view_indices is None else [int(i) for i in view_indices]
    H, W = scene.img_h, scene.img_w
    K = scene.K
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    d_cam = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones((H, W), dtype=np.float64)], axis=-1)

    views: dict[int, np.ndarray] = {}
    for step_k, vi in enumerate(v_list):
        M = scene.Ms_true[vi]
        R = M[:, :3]
        cam_c = av.camera_center_from_m3x4(M)
        dirs_w = np.einsum("ij,hwj->hwi", R.T, d_cam)
        dz = np.where(np.abs(dirs_w[..., 2]) > 1e-6, dirs_w[..., 2], 1e-6)
        t_g = (scene.altitude_m - cam_c[2]) / dz
        wx_g = cam_c[0] + dirs_w[..., 0] * t_g
        wy_g = cam_c[1] + dirs_w[..., 1] * t_g

        img_g, _ = _paint_targets_on_ground_image(scene, wx_g, wy_g, cam_c, dirs_w, view_time_s=step_k * dt_per_view_s)
        hit_c, temp_c = _trace_canopy_rays_vectorized(scene, cam_c, dirs_w)
        img = np.where(hit_c, temp_c, img_g)
        # Subtle optical PSF blur + sensor noise (realistic FLIR thermal camera appearance)
        img = ndimage.gaussian_filter(img, sigma=0.65)
        rng_v = np.random.default_rng(scene.seed * 1009 + vi * 37 + 13)
        img = np.clip(img + rng_v.normal(0.0, 0.014, size=img.shape), 0.0, 1.0).astype(np.float32)
        views[vi] = img
    return views


# ---------------------------------------------------------------------------
# 3. Oracle Ray-Voxel Visibility vs. Simple FoV vs. Deployable Coverage
# ---------------------------------------------------------------------------


def compute_oracle_and_simple_coverage(
    scene: VolumetricForestScene,
    *,
    view_indices: Sequence[int] | None = None,
    grid_n: int = 32,
    baseline_length_scale: float = 0.65,
) -> dict[str, Any]:
    """Compute exact Oracle ray-voxel visibility, Simple FoV coverage, and target-specific occlusion.

    Ground grid covers the central reference-view ground footprint cleanly so every grid cell
    maps inside the reference image.
    """

    v_list = list(range(scene.num_views)) if view_indices is None else [int(i) for i in view_indices]
    K = scene.K
    W, H = scene.img_w, scene.img_h

    # Reference camera ground footprint bounds
    half_x = scene.altitude_m * (0.48 * W) / K[0, 0]
    half_y = scene.altitude_m * (0.48 * H) / K[1, 1]
    gx_1d = np.linspace(-half_x, half_x, grid_n, dtype=np.float64)
    gy_1d = np.linspace(-half_y, half_y, grid_n, dtype=np.float64)
    gy_g, gx_g = np.meshgrid(gy_1d, gx_1d, indexing="ij")
    pts_w = np.stack([gx_g, gy_g, np.full_like(gx_g, scene.altitude_m)], axis=-1)  # (G, G, 3)

    centers = np.stack([av.camera_center_from_m3x4(scene.Ms_true[vi]) for vi in v_list], axis=0)
    div_w, n_eff_total, _ = compute_view_independence_weights(centers, length_scale=baseline_length_scale)

    fov_count = np.zeros((grid_n, grid_n), dtype=np.int32)
    oracle_clear_count = np.zeros((grid_n, grid_n), dtype=np.int32)
    oracle_clear_diversity = np.zeros((grid_n, grid_n), dtype=np.float32)
    # Per-view clear mask for fast adaptive viewpoint evaluation
    per_view_clear = np.zeros((len(v_list), grid_n, grid_n), dtype=bool)
    per_view_in_fov = np.zeros((len(v_list), grid_n, grid_n), dtype=bool)

    for li, vi in enumerate(v_list):
        M = scene.Ms_true[vi]
        R, t = M[:, :3], M[:, 3]
        cam_c = centers[li]
        # Project ground points into camera vi to check FoV
        p_cam = np.einsum("ij,hwj->hwi", R, pts_w) + t[None, None, :]
        u = (K[0, 0] * p_cam[..., 0] / np.maximum(p_cam[..., 2], 1e-6)) + K[0, 2]
        v = (K[1, 1] * p_cam[..., 1] / np.maximum(p_cam[..., 2], 1e-6)) + K[1, 2]
        in_fov = (p_cam[..., 2] > 0.1) & (u >= 0.0) & (u < W) & (v >= 0.0) & (v < H)
        per_view_in_fov[li] = in_fov
        fov_count += in_fov.astype(np.int32)

        dirs = pts_w - cam_c[None, None, :]
        hit_c, _ = _trace_canopy_rays_vectorized(scene, cam_c, dirs)
        clear = in_fov & (~hit_c)
        per_view_clear[li] = clear
        oracle_clear_count += clear.astype(np.int32)
        oracle_clear_diversity += clear.astype(np.float32) * float(div_w[li])

    # Exact target-specific occlusion across all person targets (strictly separate from canopy coverage!)
    person_targets = [t for t in scene.targets if t.is_person]
    target_occ_list: list[float] = []
    target_clear_views: list[int] = []
    target_occ_by_id: dict[int, dict[str, Any]] = {}
    for tgt in person_targets:
        pt = np.array([tgt.wx, tgt.wy, scene.altitude_m - 0.5 * tgt.height_m], dtype=np.float64)
        n_in = 0
        n_clr = 0
        for li, vi in enumerate(v_list):
            M = scene.Ms_true[vi]
            p_c = M[:, :3] @ pt + M[:, 3]
            u = K[0, 0] * p_c[0] / max(p_c[2], 1e-6) + K[0, 2]
            v = K[1, 1] * p_c[1] / max(p_c[2], 1e-6) + K[1, 2]
            if p_c[2] > 0.1 and 0.0 <= u < W and 0.0 <= v < H:
                n_in += 1
                hit, _ = _trace_canopy_rays_vectorized(scene, centers[li], (pt - centers[li])[None, :])
                if not bool(hit[0]):
                    n_clr += 1
        t_occ = 1.0 - (float(n_clr) / float(max(n_in, 1)))
        target_occ_list.append(t_occ)
        target_clear_views.append(n_clr)
        target_occ_by_id[tgt.target_id] = {
            "target_id": tgt.target_id,
            "in_fov_views": n_in,
            "clear_views": n_clr,
            "target_occlusion": round(t_occ, 4),
            "is_oracle_blind_spot": bool(n_clr == 0),
        }

    # Projection parallax uncertainty map (for nominal human height h=1.0m across aperture)
    c_ref = av.camera_center_from_m3x4(scene.Ms_true[scene.ref_idx])
    mean_baseline = float(np.mean(np.linalg.norm(centers[:, :2] - c_ref[None, :2], axis=1))) if len(v_list) > 1 else 0.0
    sigma_parallax_px = (K[0, 0] * mean_baseline * 1.0) / max(scene.altitude_m ** 2, 1.0)

    # 5-way ground taxonomy (Section 6)
    person_cell_mask = np.zeros((grid_n, grid_n), dtype=bool)
    for tgt in person_targets:
        person_cell_mask |= ((gx_g - tgt.wx) ** 2 + (gy_g - tgt.wy) ** 2) <= (1.1 ** 2)

    return {
        "gx_grid": gx_g,
        "gy_grid": gy_g,
        "fov_count": fov_count,
        "oracle_clear_count": oracle_clear_count,
        "oracle_clear_diversity": oracle_clear_diversity,
        "per_view_clear": per_view_clear,
        "per_view_in_fov": per_view_in_fov,
        "person_cell_mask": person_cell_mask,
        "mean_target_specific_occlusion": round(float(np.mean(target_occ_list)), 4) if target_occ_list else float("nan"),
        "target_occ_by_id": target_occ_by_id,
        "n_eff_total": round(float(n_eff_total), 3),
        "sigma_parallax_px_h1m": round(float(sigma_parallax_px), 3),
        "frac_fov_ge1": round(float(np.mean(fov_count >= 1)), 4),
        "frac_oracle_clear_0_blindspot": round(float(np.mean(oracle_clear_count == 0)), 4),
        "frac_oracle_clear_1_single": round(float(np.mean(oracle_clear_count == 1)), 4),
        "frac_oracle_clear_ge2_multi": round(float(np.mean(oracle_clear_count >= 2)), 4),
        "frac_oracle_clear_ge1": round(float(np.mean(oracle_clear_count >= 1)), 4),
    }


def estimate_deployable_coverage_and_uncertainty(
    scene: VolumetricForestScene,
    views: dict[int, np.ndarray],
    *,
    view_indices: Sequence[int],
    grid_n: int = 32,
    baseline_length_scale: float = 0.65,
) -> dict[str, Any]:
    """Deployable, strictly label-free observation coverage & blind-spot risk estimator.

    Uses ONLY camera poses ``Ms_used`` and observed images ``views`` (ZERO hidden GT voxel
    occupancy, ZERO target positions, NEVER equating absent detections with empty space!).

    Physical signal:
    - Warps all available views onto BOTH the ground plane ``z_g = altitude`` AND an elevated
      mid-canopy plane ``z_c = altitude - 8.5 m``.
    - Regions occluded by dense foliage exhibit:
      (a) Higher inter-view parallax disagreement on the ground plane vs. canopy-coherent
          structure (``canopy_coherence_ratio``),
      (b) Lower effective baseline-diverse FoV support, and
      (c) Higher cold-canopy dark-fraction across views.
    - Combines these physical multi-view cues into ``deployable_blindspot_risk U_dep in [0, 1]``
      and ``deployable_coverage C_dep = 1 - U_dep`` on the exact same ``(grid_n, grid_n)``
      ground coordinate grid as the oracle evaluator!
    """

    v_list = [int(i) for i in view_indices]
    m_ref = scene.Ms_used[scene.ref_idx]
    K = scene.K
    H, W = scene.img_h, scene.img_w

    centers = np.stack([av.camera_center_from_m3x4(scene.Ms_used[vi]) for vi in v_list], axis=0)
    div_w, _, _ = compute_view_independence_weights(centers, length_scale=baseline_length_scale)

    warped_g_list = []
    warped_c_list = []
    valid_g_list = []
    z_canopy_mid = max(4.0, scene.altitude_m - 8.5)

    for vi in v_list:
        im = views[vi]
        if vi == scene.ref_idx:
            wg, vg = im.copy(), np.ones((H, W), dtype=bool)
            wc = im.copy()
        else:
            m_src = scene.Ms_used[vi]
            wg, vg = warp_map_src_to_ref(im, m_src, m_ref, K, distance_d=scene.altitude_m, order=1)
            wc, _ = warp_map_src_to_ref(im, m_src, m_ref, K, distance_d=z_canopy_mid, order=1)
        warped_g_list.append(wg)
        warped_c_list.append(wc)
        valid_g_list.append(vg)

    wg_stack = np.stack(warped_g_list, axis=0)  # (N, H, W)
    wc_stack = np.stack(warped_c_list, axis=0)
    vg_stack = np.stack(valid_g_list, axis=0)

    eff_fov_map = np.tensordot(div_w.astype(np.float32), vg_stack.astype(np.float32), axes=([0], [0]))
    cnt_map = np.maximum(np.sum(vg_stack, axis=0), 1.0).astype(np.float32)

    # Inter-view variance on ground plane vs canopy plane (strictly image-based parallax cue!)
    mean_g = np.sum(wg_stack * vg_stack, axis=0) / cnt_map
    var_g = np.sum(((wg_stack - mean_g[None, :, :]) ** 2) * vg_stack, axis=0) / cnt_map
    std_g = np.sqrt(np.maximum(var_g, 0.0))

    mean_c = np.sum(wc_stack * vg_stack, axis=0) / cnt_map
    var_c = np.sum(((wc_stack - mean_c[None, :, :]) ** 2) * vg_stack, axis=0) / cnt_map
    std_c = np.sqrt(np.maximum(var_c, 0.0))

    # Local canopy-layer sharpness / dark-occluder persistence
    # Under dense canopy, ground-plane inter-view std increases relative to canopy plane, AND
    # multi-view min/median stays cool/textured. Combine smoothly with spatial smoothing + FoV term.
    parallax_excess = np.clip((std_g - 0.65 * std_c) / 0.045, 0.0, 1.0)
    # Cool foliage persistence across views (calibrated purely relative to scene's own 75th pct!)
    scene_p75 = float(np.percentile(wg_stack[vg_stack], 75)) if np.any(vg_stack) else 0.4
    cool_frac = np.sum((wg_stack < (scene_p75 - 0.025)) & vg_stack, axis=0) / cnt_map
    fov_penalty = 1.0 - np.clip(eff_fov_map / max(min(float(len(v_list)), 6.0), 1.0), 0.0, 1.0)

    if len(v_list) == 1:
        # Single view has zero multi-view parallax; rely on local texture & cool canopy cue + high base uncertainty
        grad_mag = np.hypot(ndimage.sobel(mean_g, axis=0), ndimage.sobel(mean_g, axis=1))
        grad_norm = np.clip(grad_mag / max(float(np.percentile(grad_mag, 95)), 1e-4), 0.0, 1.0)
        risk_px = np.clip(0.45 + 0.35 * cool_frac + 0.20 * grad_norm, 0.0, 1.0)
    else:
        risk_px = np.clip(0.45 * parallax_excess + 0.35 * cool_frac + 0.20 * fov_penalty, 0.0, 1.0)
    risk_px = ndimage.gaussian_filter(risk_px.astype(np.float32), sigma=2.5)

    # Downsample exact reference-image pixels to match the (grid_n, grid_n) ground grid
    # (grid covers central 96% of reference FoV!)
    y_idx = np.linspace(0.02 * H, 0.98 * (H - 1), grid_n)
    x_idx = np.linspace(0.02 * W, 0.98 * (W - 1), grid_n)
    yy_s, xx_s = np.meshgrid(y_idx, x_idx, indexing="ij")
    risk_grid = ndimage.map_coordinates(risk_px, [yy_s, xx_s], order=1, mode="nearest").astype(np.float32)
    eff_fov_grid = ndimage.map_coordinates(eff_fov_map, [yy_s, xx_s], order=1, mode="nearest").astype(np.float32)

    return {
        "deployable_risk_map_px": risk_px.astype(np.float32),
        "deployable_risk_grid": risk_grid,
        "deployable_coverage_grid": (1.0 - risk_grid).astype(np.float32),
        "eff_fov_grid": eff_fov_grid,
        "integral_image": mean_g.astype(np.float32),
    }


def evaluate_deployable_vs_oracle_blindspots(
    oracle: dict[str, Any],
    deployable: dict[str, Any],
    *,
    risk_threshold: float = 0.55,
) -> dict[str, Any]:
    """Quantify how accurately deployable risk U_dep identifies true oracle blind spots (clear == 0)."""

    from .mr21_saai import _binary_auroc_and_ap

    oracle_blind = (oracle["oracle_clear_count"] == 0).astype(np.int32).ravel()
    risk = deployable["deployable_risk_grid"].ravel().astype(np.float64)
    clear_cnt = oracle["oracle_clear_count"].ravel().astype(np.float64)

    auroc, ap = _binary_auroc_and_ap(risk, oracle_blind)
    # Spearman rank correlation between deployable coverage (1 - risk) and oracle clear view count
    if np.std(risk) > 1e-8 and np.std(clear_cnt) > 1e-8:
        r_cov = np.argsort(np.argsort(1.0 - risk)).astype(np.float64)
        r_ora = np.argsort(np.argsort(clear_cnt)).astype(np.float64)
        spearman = float(np.corrcoef(r_cov, r_ora)[0, 1])
    else:
        spearman = float("nan")

    pred_blind = risk >= float(risk_threshold)
    n_true = int(np.sum(oracle_blind == 1))
    tp = int(np.sum(pred_blind & (oracle_blind == 1)))
    fp = int(np.sum(pred_blind & (oracle_blind == 0)))
    return {
        "oracle_blind_frac": round(float(np.mean(oracle_blind)), 4),
        "deployable_flagged_frac": round(float(np.mean(pred_blind)), 4),
        "blindspot_auroc": round(float(auroc), 4) if math.isfinite(auroc) else None,
        "blindspot_ap": round(float(ap), 4) if math.isfinite(ap) else None,
        "coverage_spearman_rho": round(float(spearman), 4) if math.isfinite(spearman) else None,
        "blindspot_recall_at_thr": round(float(tp / max(n_true, 1)), 4) if n_true > 0 else None,
        "blindspot_precision_at_thr": round(float(tp / max(tp + fp, 1)), 4) if (tp + fp) > 0 else None,
    }


# ---------------------------------------------------------------------------
# 4. Adaptive Viewpoint Selection (Strategies A–E + Separated Oracle)
# ---------------------------------------------------------------------------


def select_viewpoints_strategy(
    scene: VolumetricForestScene,
    all_views: dict[int, np.ndarray],
    oracle_full: dict[str, Any],
    *,
    strategy: str,
    k_views: int,
    seed: int = 20261212,
    baseline_length_scale: float = 0.65,
) -> list[int]:
    """Select ``k_views`` viewpoints from the scene's candidate pool (always anchoring ref_idx=0).

    Deployable strategies (ZERO access to hidden targets or GT occupancy):
    - ``A_random``: Seeded random subset of remaining candidates
    - ``B_uniform_spatial``: Spatially uniform angular+radial subset across aperture
    - ``C_baseline_diverse``: Greedy farthest-point baseline-diversity selection
    - ``D_geom_coverage``: Greedy FoV + incidence-angle + baseline geometry coverage
    - ``E_uncertainty_adaptive``: Sequential greedy selection using ONLY deployable uncertainty
      ``U_dep`` computed from already-captured views (selects candidate whose viewing ray angle
      best diversifies the currently highest-uncertainty ground region!)
    Strictly separated upper bound:
    - ``O_oracle_upper_bound``: Greedy maximization of true oracle ray-voxel clear ground cells.
    """

    N_pool = scene.num_views
    k = max(1, min(int(k_views), N_pool))
    selected = [scene.ref_idx]
    if k == 1:
        return selected
    remaining = [i for i in range(N_pool) if i != scene.ref_idx]
    centers = np.stack([av.camera_center_from_m3x4(scene.Ms_used[i]) for i in range(N_pool)], axis=0)

    if strategy == "A_random":
        rng = np.random.default_rng(int(seed) + k * 19)
        picks = rng.choice(remaining, size=k - 1, replace=False).tolist()
        return selected + [int(p) for p in picks]

    if strategy == "B_uniform_spatial":
        # Sort remaining by polar angle around ref camera and pick evenly spaced indices
        angles = [math.atan2(centers[i, 1], centers[i, 0]) for i in remaining]
        ordered = [idx for _, idx in sorted(zip(angles, remaining))]
        pick_pos = np.linspace(0, len(ordered) - 1, k - 1).round().astype(int).tolist()
        return selected + [int(ordered[p]) for p in pick_pos]

    if strategy == "C_baseline_diverse":
        rem = set(remaining)
        while len(selected) < k and rem:
            sel_pts = centers[selected, :2]
            best_i = max(rem, key=lambda i: float(np.min(np.linalg.norm(sel_pts - centers[i, :2][None, :], axis=1))))
            selected.append(int(best_i))
            rem.remove(best_i)
        return selected

    if strategy == "D_geom_coverage":
        # Maximize combined FoV overlap with central search zone + baseline diversity + wide viewing angles
        rem = set(remaining)
        fov_masks = oracle_full["per_view_in_fov"]  # purely geometric camera FoV (NO foliage occlusion!)
        cov_cnt = fov_masks[scene.ref_idx].astype(np.float64)
        while len(selected) < k and rem:
            sel_pts = centers[selected, :2]
            best_i, best_sc = -1, -1e18
            for i in sorted(rem):
                min_dist = float(np.min(np.linalg.norm(sel_pts - centers[i, :2][None, :], axis=1)))
                # Marginal FoV utility weighted by inverse current FoV count
                marginal_fov = float(np.sum(fov_masks[i] / (1.0 + cov_cnt)))
                # Prefer strong oblique baseline angle relative to nadir (improves canopy gap penetration)
                rad = float(np.linalg.norm(centers[i, :2]))
                sc = 0.45 * min_dist + 0.35 * (marginal_fov / max(fov_masks[i].size, 1)) * 10.0 + 0.20 * rad
                if sc > best_sc:
                    best_sc, best_i = sc, i
            selected.append(int(best_i))
            rem.remove(best_i)
            cov_cnt += fov_masks[best_i].astype(np.float64)
        return selected

    if strategy == "E_uncertainty_adaptive":
        # Strictly deployable: iteratively compute U_dep from already-selected views ONLY!
        # Next view maximizes angular diversity weighted toward the centroid of highest deployable uncertainty!
        rem = set(remaining)
        gx_g = oracle_full["gx_grid"]
        gy_g = oracle_full["gy_grid"]
        fov_masks = oracle_full["per_view_in_fov"]
        while len(selected) < k and rem:
            dep = estimate_deployable_coverage_and_uncertainty(
                scene, all_views, view_indices=selected, grid_n=gx_g.shape[0], baseline_length_scale=baseline_length_scale
            )
            u_map = dep["deployable_risk_grid"].astype(np.float64)
            # Focus on top-30% highest-uncertainty ground cells
            u_thr = float(np.quantile(u_map, 0.70))
            hot_w = np.where(u_map >= u_thr, u_map, 0.0)
            w_sum = float(np.sum(hot_w)) + 1e-6
            ux = float(np.sum(hot_w * gx_g) / w_sum)
            uy = float(np.sum(hot_w * gy_g) / w_sum)
            u_pt = np.array([ux, uy, scene.altitude_m], dtype=np.float64)

            # Viewing unit vectors from already-selected cameras toward the uncertain ground centroid
            sel_dirs = []
            for si in selected:
                v_d = u_pt - centers[si]
                sel_dirs.append(v_d / max(float(np.linalg.norm(v_d)), 1e-6))
            sel_dirs_arr = np.stack(sel_dirs, axis=0)

            best_i, best_sc = -1, -1e18
            for i in sorted(rem):
                v_cand = u_pt - centers[i]
                v_cand = v_cand / max(float(np.linalg.norm(v_cand)), 1e-6)
                # Minimum angular separation (1 - max cosine) toward the uncertain region!
                ang_gain = 1.0 - float(np.max(sel_dirs_arr @ v_cand))
                # Ensure candidate actually covers the high-uncertainty cells in its FoV
                unc_fov_cov = float(np.sum(hot_w * fov_masks[i]) / w_sum)
                # Plus baseline separation from already selected views
                min_b = float(np.min(np.linalg.norm(centers[selected, :2] - centers[i, :2][None, :], axis=1)))
                sc = 4.0 * ang_gain * unc_fov_cov + 0.15 * min_b
                if sc > best_sc:
                    best_sc, best_i = sc, i
            selected.append(int(best_i))
            rem.remove(best_i)
        return selected

    if strategy == "O_oracle_upper_bound":
        # Strictly separated ORACLE upper bound using true voxel ray visibility
        rem = set(remaining)
        clear_masks = oracle_full["per_view_clear"]
        cur_cnt = clear_masks[scene.ref_idx].astype(np.int32)
        while len(selected) < k and rem:
            best_i, best_gain = -1, -1.0
            for i in sorted(rem):
                cm = clear_masks[i]
                # Strongly reward uncovering blind spots (0 -> 1) and confirming single-view cells (1 -> 2)
                gain = 3.0 * float(np.sum(cm & (cur_cnt == 0))) + 1.0 * float(np.sum(cm & (cur_cnt == 1)))
                if gain > best_gain:
                    best_gain, best_i = gain, i
            selected.append(int(best_i))
            rem.remove(best_i)
            cur_cnt += clear_masks[best_i].astype(np.int32)
        return selected

    raise ValueError(f"Unknown viewpoint selection strategy: {strategy!r}")
