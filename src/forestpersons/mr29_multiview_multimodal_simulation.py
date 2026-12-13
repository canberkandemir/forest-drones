"""MR-29: Multi-View + Multi-Modal RGB-Thermal Volumetric AOS Simulation.

Extends the verified MR-22 3D volumetric forest AOS simulator (`mr22_simulation_coverage.py`)
with physically distinct paired RGB + Thermal rendering, shared calibrated camera geometry,
cast canopy shadows, environmental temperature/sunlight/camouflage variation, terrain relief,
and modality-specific visibility diagnostics — while keeping `mr22_simulation_coverage.py`,
`mr25_multiview_fusion.py`, and `mr28_multiview_multimodal_fusion.py` strictly unmodified.

Explicit scientific guardrails:
- Official 33,000-scene AOS Training Database (Google Drive `README.txt` rev 27_10_2023)
  is verified from primary source to be THERMAL-ONLY (`pose_0..10_thermal.png`, fixed 35m
  1D linear aperture, zero RGB, zero depth, zero 2D bbox GT, monolithic 5,500-scene `.7z`).
- Synthetic RGB is rendered from independent physical forest/foliage/clothing/sunlight
  albedo and 3D cast shadows — NEVER by colorizing thermal images.
- Synthetic metrics are always labeled synthetic and never equated to real dense-canopy
  UAV validation; protected real-world TEST splits remain strictly hard-blocked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from . import aos_visibility as av
from .evaluation import EvaluationPrediction
from .mr22_simulation_coverage import (
    TargetSpec,
    VolumetricForestScene,
    _build_3d_voxel_canopy,
    _trace_canopy_rays_vectorized,
    assert_mr22_split_allowed,
    build_aperture_camera_grid,
    compute_oracle_and_simple_coverage,
    estimate_deployable_coverage_and_uncertainty,
    evaluate_deployable_vs_oracle_blindspots,
    pinhole_intrinsics_from_fov,
)
from .mr28_multiview_multimodal_fusion import (
    fuse_mv_thermal_with_rgb_branch,
    run_canonical_mr25_exact,
)


def assert_mr29_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard split-isolation guard blocking all protected real-world TEST partitions."""

    assert_mr22_split_allowed(split_name, scene)


# ---------------------------------------------------------------------------
# 1. Primary-Source Official Simulation Resource Inventory
# ---------------------------------------------------------------------------


def official_multimodal_simulation_audit() -> list[dict[str, Any]]:
    """Primary-source-verified inventory of official AOS simulation assets (incl. 33k GDrive README)."""

    return [
        {
            "resource": "Official AOS Training Database (33,000 Simulated Scenes — Google Drive)",
            "url": "https://drive.google.com/drive/folders/1UC6sGGWkRpJjqyYOnqByaa_mxeucFmqJ",
            "details_url": "https://drive.google.com/file/d/1uOETHrtqDaO0xSOuTF-BduyRNrNKvWNs/view?usp=drive_link",
            "archive_structure": "6 monolithic .7z archives (batch_20230912/20230919/20231027 part1+part2; 5,500 sims each = 33,000 total; 13 files/sim)",
            "modalities": "THERMAL ONLY (R_S_pose_0..10_thermal.png + forest-free R_S_GT_pose_0_thermal.png); ZERO RGB; ZERO depth",
            "camera_geometry": "Fixed 35 m altitude, 1D linear aperture (-5 m to +5 m in 1 m steps, 11 nadir views), Parameters.txt poses",
            "environmental_params": "trees/ha in {0, 100, 200}; pose in {laying, sitting, idle, no person}; ambient 0.5-1.0; sun az 0-45 deg; ground 260-312 K; tree top 295-312 K",
            "person_gt_annotations": "Forest-free thermal image + 3D person pose/rotation text; NO 2D bounding boxes or visibility masks",
            "local_m4_usable_for_rgbt": False,
            "verified_limitation": "Thermal-only (cannot evaluate RGB-thermal fusion), monolithic multi-GB .7z blocks tiny-slice downloads, fixed 35 m 1D aperture",
            "role_in_mr29": "Primary-source environmental parameter ranges (100/200 trees/ha, poses, sun, 260-312 K) mirrored inside our paired RGB+T volumetric simulator",
        },
        {
            "resource": "bostelma/gazebo_sim (Magdeburg Gazebo AOS Simulator)",
            "url": "https://github.com/bostelma/gazebo_sim",
            "details_url": "https://github.com/bostelma/gazebo_sim",
            "archive_structure": "C++ / Gazebo / Apptainer Ubuntu 22.04 container + Python 3.7.9 bindings",
            "modalities": "RGB + Thermal + Depth (Gazebo sensor plugins; source generator for 33k thermal dataset)",
            "camera_geometry": "Configurable virtual drone poses over procedural forest",
            "environmental_params": "100-200 trees/ha, person poses, sunlight angle, ambient temperature",
            "person_gt_annotations": "Gazebo world state / forest-free reference renders",
            "local_m4_usable_for_rgbt": False,
            "verified_limitation": "Hard Linux Ubuntu 22.04 + Apptainer dependency; not runnable natively on Apple M4 macOS ARM64 (cluster script preserved in configs/hpc/mr22_gazebo_sim_cluster.sh)",
            "role_in_mr29": "External Linux/CUDA cluster simulator reference; not executable locally on macOS ARM64",
        },
        {
            "resource": "tensorware/aos-simulation (Seits et al. 2022, arXiv:2204.13371)",
            "url": "https://github.com/tensorware/aos-simulation",
            "details_url": "https://arxiv.org/abs/2204.13371",
            "archive_structure": "MIT JS / Three.js / WebGL browser GUI",
            "modalities": "Stylized RGB / material color renders only; NO radiometric thermal",
            "camera_geometry": "Interactive FoV & drone grid controls, manual ZIP export",
            "environmental_params": "Procedural ProcTree canopies and FoV sweeps",
            "person_gt_annotations": "Manual interactive browser export; no headless batch Python API",
            "local_m4_usable_for_rgbt": False,
            "verified_limitation": "Interactive browser GUI; lacks radiometric thermal channel and Python batch interface",
            "role_in_mr29": "FoV-vs-canopy-density literature baseline",
        },
        {
            "resource": "JKU-ICG/AOS (LFR / LFR_SIMPLE & AOS Data Index)",
            "url": "https://github.com/JKU-ICG/AOS",
            "details_url": "https://github.com/JKU-ICG/AOS/tree/stable_release/AOS%20for%20Drone%20Swarms/LFR",
            "archive_structure": "C++ / OpenGL / CUDA renderer + Windows Visual Studio / Python 3.7.9 Jupyter LFR build",
            "modalities": "RGB + Thermal LFR integral rendering",
            "camera_geometry": "F0 demo DEM overlaps protected real TEST/F0 (strictly blocked)",
            "environmental_params": "Focal-plane offset 0..-3 m above ground",
            "person_gt_annotations": "F0 protected TEST only",
            "local_m4_usable_for_rgbt": False,
            "verified_limitation": "Windows/Linux OpenGL + Python 3.7.9 native extension; non-commercial dual license; F0 is protected TEST",
            "role_in_mr29": "Focal-plane convention reference (0..-3 m above ground); F0 strictly blocked",
        },
        {
            "resource": "AOS with Drone Swarms (Upcoming Next Research Stage — MR-30 Registered)",
            "url": "https://doi.org/10.5281/zenodo.7472380",
            "details_url": "https://zenodo.org/records/7472380",
            "archive_structure": "Zenodo 7472380 (11.66 GB simulated swarm trajectories & renders)",
            "modalities": "Simulated multi-drone swarm AOS",
            "camera_geometry": "Multi-drone coordinated apertures & dynamic trajectories",
            "environmental_params": "Swarm formation, altitude, occlusion, moving/static targets",
            "person_gt_annotations": "Simulated targets (to be audited in MR-30)",
            "local_m4_usable_for_rgbt": False,
            "verified_limitation": "Deferred to upcoming AOS Drone Swarm Simulation stage (MR-30); NOT downloaded or executed in MR-29",
            "role_in_mr29": "Registered in roadmap for MR-30; MR-29 moving-person & aperture findings feed directly into MR-30",
        },
    ]


# ---------------------------------------------------------------------------
# 2. Paired 3D Volumetric RGB + Thermal Scene & Tree-Density Generator
# ---------------------------------------------------------------------------


@dataclass
class ExtendedTargetSpec(TargetSpec):
    rot_z_rad: float = 0.0
    clothing_rgb: tuple[float, float, float] = (0.24, 0.42, 0.66)
    pants_rgb: tuple[float, float, float] = (0.18, 0.24, 0.36)
    skin_rgb: tuple[float, float, float] = (0.76, 0.58, 0.46)
    hair_rgb: tuple[float, float, float] = (0.18, 0.13, 0.09)
    clothing_mode: str = "standard"  # "standard" or "camouflage"
    anomaly_kind: str = "person"  # "person", "warm_rock", "rgb_clutter_log", "rgb_clutter_pack"


@dataclass
class PairedRGBThermalScene:
    base_scene: VolumetricForestScene
    targets_ext: list[ExtendedTargetSpec]
    tree_distribution: str  # "calibrated_canopy", "trees_100_ha", "trees_200_ha", "clumped_canopy"
    trees_per_ha_effective: float
    clothing_mode: str
    ambient_temp_k: float
    tree_top_temp_k: float
    sun_elevation_deg: float
    sun_azimuth_deg: float
    ambient_light: float
    terrain_relief_m: float
    ground_z_grid: np.ndarray  # (g_res, g_res) exact ground z (altitude_m + delta_z)
    ground_rgb_albedo: np.ndarray  # (g_res, g_res, 3) float32 [0, 1]
    ground_shadow_factor: np.ndarray  # (g_res, g_res) float32 [ambient_light, 1.0]
    voxel_rgb: np.ndarray  # (nz, ny, nx, 3) float32 [0, 1]
    rgb_shift_px: tuple[float, float] = (0.0, 0.0)  # residual cross-modal misalignment in pixels


def _build_discrete_tree_canopy(
    rng: np.random.Generator,
    *,
    trees_per_ha: float,
    world_span_m: float,
    clumped: bool = False,
    nz: int = 8,
    ny: int = 160,
    nx: int = 160,
    tree_top_temp_norm: float = 0.32,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Generate 3D canopy voxels from explicit discrete tree stands (e.g. 100 or 200 trees/ha)."""

    area_ha = (float(world_span_m) ** 2) / 10000.0
    n_trees = max(1, int(round(float(trees_per_ha) * area_ha)))
    occ = np.zeros((nz, ny, nx), dtype=bool)

    xs = np.linspace(-0.5 * world_span_m, 0.5 * world_span_m, nx, dtype=np.float32)
    ys = np.linspace(-0.5 * world_span_m, 0.5 * world_span_m, ny, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    centers_xy: list[tuple[float, float]] = []
    if clumped:
        n_clumps = max(2, n_trees // 4)
        clump_centers = rng.uniform(-0.42 * world_span_m, 0.42 * world_span_m, size=(n_clumps, 2))
        for _ in range(n_trees):
            cc = clump_centers[int(rng.integers(0, n_clumps))]
            tx = float(np.clip(cc[0] + rng.normal(0.0, 2.8), -0.48 * world_span_m, 0.48 * world_span_m))
            ty = float(np.clip(cc[1] + rng.normal(0.0, 2.8), -0.48 * world_span_m, 0.48 * world_span_m))
            centers_xy.append((tx, ty))
    else:
        for _ in range(n_trees):
            tx = float(rng.uniform(-0.48 * world_span_m, 0.48 * world_span_m))
            ty = float(rng.uniform(-0.48 * world_span_m, 0.48 * world_span_m))
            centers_xy.append((tx, ty))

    # Realistic conifer/broadleaf crown profile: wider in upper-middle layers, narrow trunk at bottom
    layer_scale = np.array([0.55, 0.85, 1.00, 1.00, 0.90, 0.72, 0.42, 0.18], dtype=np.float32)
    if nz != 8:
        layer_scale = np.interp(np.linspace(0, 7, nz), np.arange(8), layer_scale).astype(np.float32)

    for tx, ty in centers_xy:
        crown_r = float(rng.uniform(2.1, 3.6))
        d2 = (xx - tx) ** 2 + (yy - ty) ** 2
        for zi in range(nz):
            r_z = max(0.35, crown_r * float(layer_scale[zi]))
            # Mild organic crown irregularity
            occ[zi] |= d2 <= (r_z ** 2)

    # Add realistic fine foliage gaps (~10% perforation on crown rims)
    gap_noise = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(nz, ny, nx)).astype(np.float32), sigma=(0.6, 1.0, 1.0))
    occ &= gap_noise > -1.35

    z_warm = np.linspace(0.05, -0.02, nz, dtype=np.float32)[:, None, None]
    t_noise = ndimage.gaussian_filter(rng.normal(0.0, 0.032, size=(nz, ny, nx)).astype(np.float32), sigma=(0.8, 1.5, 1.5))
    temp = np.clip(float(tree_top_temp_norm) + z_warm + t_noise, 0.10, 0.78).astype(np.float32)

    vol_dens = float(np.mean(occ))
    proj_cov = float(np.mean(np.any(occ, axis=0)))
    eff_tpha = float(n_trees) / max(area_ha, 1e-6)
    return occ, temp, vol_dens, proj_cov, eff_tpha


def _kelvin_to_norm_temp(temp_k: float) -> float:
    """Map physical temperature (260..312 K, official 33k Gazebo range) to normalized [0.16..0.72].

    Calibrated so 286 K (official README example) matches MR-22's verified 0.32 ground baseline
    and 310 K (hot summer surface) approaches 0.68, shrinking warm-human (0.90) thermal contrast.
    """

    # 286 K -> 0.32; slope ~ 0.015 per Kelvin
    return float(np.clip(0.32 + 0.015 * (float(temp_k) - 286.0), 0.14, 0.74))


def _compute_sun_cast_shadows(
    voxel_occ: np.ndarray,
    *,
    world_span_m: float,
    altitude_m: float,
    canopy_z_top: float,
    canopy_z_bot: float,
    sun_elevation_deg: float,
    sun_azimuth_deg: float,
    ambient_light: float,
    g_res: int = 256,
) -> np.ndarray:
    """Ray-cast directional sunlight through exact 3D canopy voxels onto the forest floor."""

    if not np.any(voxel_occ):
        return np.ones((g_res, g_res), dtype=np.float32)

    nz, ny, nx = voxel_occ.shape
    z_slices = np.linspace(canopy_z_top, canopy_z_bot, nz, dtype=np.float64)
    elev = math.radians(float(np.clip(sun_elevation_deg, 12.0, 88.0)))
    azim = math.radians(float(sun_azimuth_deg))
    # Horizontal offset per metre of height above ground toward the sun
    cot_elev = 1.0 / max(math.tan(elev), 0.15)
    dx_per_m = cot_elev * math.cos(azim)
    dy_per_m = cot_elev * math.sin(azim)

    coords = np.linspace(-0.5 * world_span_m, 0.5 * world_span_m, g_res, dtype=np.float64)
    gy, gx = np.meshgrid(coords, coords, indexing="ij")
    inv_span = 1.0 / float(world_span_m)

    blocked = np.zeros((g_res, g_res), dtype=np.float32)
    for zi in range(nz):
        h_above_ground = max(0.0, float(altitude_m - z_slices[zi]))
        sx = gx + dx_per_m * h_above_ground
        sy = gy + dy_per_m * h_above_ground
        ix = np.clip(np.round((sx * inv_span + 0.5) * (nx - 1)).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.round((sy * inv_span + 0.5) * (ny - 1)).astype(np.int32), 0, ny - 1)
        in_b = (np.abs(sx) <= 0.5 * world_span_m) & (np.abs(sy) <= 0.5 * world_span_m)
        blocked += (in_b & voxel_occ[zi, iy, ix]).astype(np.float32)

    # Soft penumbra transmission: multi-layer canopy casts deeper shadow than thin twigs
    trans = np.exp(-0.75 * blocked)
    trans = ndimage.gaussian_filter(trans.astype(np.float32), sigma=1.1)
    amb = float(np.clip(ambient_light, 0.25, 0.95))
    return np.clip(amb + (1.0 - amb) * trans, amb, 1.0).astype(np.float32)


def _build_forest_floor_rgb_albedo(
    rng: np.random.Generator,
    *,
    g_res: int = 256,
    sun_elevation_deg: float = 55.0,
) -> np.ndarray:
    """Synthesize realistic multi-scale earthy forest-floor RGB albedo (NOT colorized thermal)."""

    # Broad humus/soil patches + medium leaf litter/moss + fine twig/needle grain
    n_broad = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(g_res, g_res)).astype(np.float32), sigma=11.0)
    n_med = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(g_res, g_res)).astype(np.float32), sigma=3.5)
    n_moss = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(g_res, g_res)).astype(np.float32), sigma=6.0)
    n_fine = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(g_res, g_res)).astype(np.float32), sigma=0.9)

    # Normalize components softly
    n_broad = np.tanh(0.8 * n_broad)
    n_med = np.tanh(0.8 * n_med)
    moss_mask = np.clip(0.5 + 0.5 * np.tanh(1.1 * (n_moss - 0.15)), 0.0, 1.0)

    # Base leaf-litter / dry forest soil RGB (muted earthy browns & ochres, matching ForestPersons/AOS)
    soil_r = 0.34 + 0.065 * n_broad + 0.040 * n_med + 0.025 * n_fine
    soil_g = 0.31 + 0.055 * n_broad + 0.032 * n_med + 0.022 * n_fine
    soil_b = 0.21 + 0.038 * n_broad + 0.022 * n_med + 0.015 * n_fine

    # Understory moss / fern / grass tint
    moss_r = 0.23 + 0.04 * n_med + 0.02 * n_fine
    moss_g = 0.35 + 0.055 * n_med + 0.025 * n_fine
    moss_b = 0.17 + 0.03 * n_med + 0.015 * n_fine

    r = (1.0 - 0.55 * moss_mask) * soil_r + 0.55 * moss_mask * moss_r
    g = (1.0 - 0.55 * moss_mask) * soil_g + 0.55 * moss_mask * moss_g
    b = (1.0 - 0.55 * moss_mask) * soil_b + 0.55 * moss_mask * moss_b

    # Subtle sun-elevation warmth (low sun slightly warmer golden tint)
    warm_shift = 0.035 * max(0.0, 1.0 - float(sun_elevation_deg) / 65.0)
    r = r + warm_shift
    b = b - 0.6 * warm_shift

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.05, 0.78).astype(np.float32)


def _build_canopy_voxel_rgb(
    rng: np.random.Generator,
    voxel_occ: np.ndarray,
    *,
    sun_elevation_deg: float = 55.0,
    ambient_light: float = 0.65,
) -> np.ndarray:
    """Synthesize physically realistic sunlit/shaded 3D tree-canopy + trunk RGB colors."""

    nz, ny, nx = voxel_occ.shape
    n_c = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(nz, ny, nx)).astype(np.float32), sigma=(0.7, 1.5, 1.5))
    n_f = rng.normal(0.0, 0.03, size=(nz, ny, nx)).astype(np.float32)

    # Top crown slices are brighter sunlit conifer/deciduous greens; bottom slice blends into woody trunks
    sun_boost = float(np.clip(0.65 + 0.35 * math.sin(math.radians(sun_elevation_deg)), 0.55, 1.0))
    depth_shade = np.linspace(1.05 * sun_boost, max(0.42, 0.68 * float(ambient_light)), nz, dtype=np.float32)[:, None, None]

    # Natural forest foliage RGB (deep pine + deciduous olive/green)
    r = (0.19 + 0.045 * n_c + n_f) * depth_shade
    g = (0.34 + 0.065 * n_c + n_f) * depth_shade
    b = (0.14 + 0.030 * n_c + 0.6 * n_f) * depth_shade

    # Lowest canopy layer (branches/trunks) shifts toward dark woody bark brown
    if nz >= 2:
        r[-1] = np.clip((0.26 + 0.04 * n_c[-1]) * max(0.45, float(ambient_light)), 0.06, 0.45)
        g[-1] = np.clip((0.20 + 0.03 * n_c[-1]) * max(0.45, float(ambient_light)), 0.05, 0.38)
        b[-1] = np.clip((0.14 + 0.02 * n_c[-1]) * max(0.45, float(ambient_light)), 0.04, 0.30)

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.04, 0.72).astype(np.float32)


def _sample_clothing_palette(
    rng: np.random.Generator,
    clothing_mode: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Sample realistic outdoor hiker clothing (standard vs camouflage) without artificial neon."""

    if clothing_mode == "camouflage":
        jackets = [
            (0.28, 0.33, 0.20),  # olive drab
            (0.32, 0.28, 0.19),  # bark khaki
            (0.24, 0.30, 0.18),  # forest moss
            (0.30, 0.26, 0.20),  # earth brown
        ]
        pants = [
            (0.24, 0.26, 0.18),
            (0.27, 0.23, 0.17),
            (0.22, 0.24, 0.19),
        ]
    else:
        # Realistic European outdoor hiker clothing (matches ForestPersons RGB palettes)
        jackets = [
            (0.22, 0.44, 0.68),  # muted outdoor blue jacket
            (0.68, 0.24, 0.22),  # brick/alpine red fleece
            (0.76, 0.68, 0.52),  # light tan/cream shell
            (0.74, 0.48, 0.20),  # muted amber/rust outdoor jacket
            (0.36, 0.48, 0.60),  # slate steel blue
            (0.66, 0.66, 0.68),  # light grey fleece
        ]
        pants = [
            (0.18, 0.25, 0.38),  # dark denim
            (0.22, 0.22, 0.24),  # charcoal trekking pants
            (0.35, 0.30, 0.23),  # khaki trousers
        ]
    skins = [(0.78, 0.61, 0.49), (0.72, 0.55, 0.44), (0.64, 0.47, 0.36)]
    hairs = [(0.16, 0.12, 0.09), (0.28, 0.20, 0.13), (0.11, 0.10, 0.10)]
    jk = jackets[int(rng.integers(0, len(jackets)))]
    pt = pants[int(rng.integers(0, len(pants)))]
    sk = skins[int(rng.integers(0, len(skins)))]
    hr = hairs[int(rng.integers(0, len(hairs)))]
    return jk, pt, sk, hr


def generate_paired_rgb_thermal_scene(
    *,
    scene_id: str,
    seed: int,
    target_occ_nominal: float = 0.60,
    tree_distribution: str = "calibrated_canopy",  # "calibrated_canopy", "trees_100_ha", "trees_200_ha", "clumped_canopy"
    altitude_m: float = 35.0,
    fov_deg: float = 50.0,
    aperture_radius_m: float = 5.5,
    num_views: int = 16,
    num_persons: int = 3,
    person_pose: str = "lying",  # "lying", "sitting", "standing"
    person_contrast: str = "warm",  # "warm", "low_contrast"
    clothing_mode: str = "standard",  # "standard", "camouflage"
    ambient_temp_k: float = 286.0,
    tree_top_temp_k: float = 296.0,
    sun_elevation_deg: float = 55.0,
    sun_azimuth_deg: float = 224.0,
    ambient_light: float = 0.65,
    terrain_relief_m: float = 0.0,
    moving_speed_mps: float = 0.0,
    include_non_person_anomaly: bool = False,
    rgb_clutter_count: int = 3,
    pose_noise_t_m: float = 0.0,
    pose_noise_rot_deg: float = 0.0,
    rgb_shift_px: tuple[float, float] = (0.0, 0.0),
    img_w: int = 512,
    img_h: int = 512,
) -> PairedRGBThermalScene:
    """Create a deterministic paired 3D volumetric RGB + Thermal forest scene."""

    rng = np.random.default_rng(int(seed))
    K = pinhole_intrinsics_from_fov(img_w, img_h, fov_deg)
    Ms_true, Ms_used, ref_idx = build_aperture_camera_grid(
        num_views=num_views,
        aperture_radius_m=aperture_radius_m,
        seed=seed,
        pose_noise_t_m=pose_noise_t_m,
        pose_noise_rot_deg=pose_noise_rot_deg,
    )

    half_fov_span = float(altitude_m) * math.tan(math.radians(0.5 * float(fov_deg)))
    world_span_m = max(28.0, 2.0 * (half_fov_span + float(aperture_radius_m) + 4.0))
    canopy_z_top = max(2.0, float(altitude_m) - 13.0)
    canopy_z_bot = max(canopy_z_top + 3.0, float(altitude_m) - 4.0)

    ground_t_norm = _kelvin_to_norm_temp(ambient_temp_k)
    canopy_t_norm = _kelvin_to_norm_temp(min(tree_top_temp_k, ambient_temp_k + 12.0)) - 0.04
    canopy_t_norm = float(np.clip(canopy_t_norm, 0.14, 0.72))

    if tree_distribution == "trees_100_ha":
        voxel_occ, voxel_temp, vol_dens, proj_cov, eff_tpha = _build_discrete_tree_canopy(
            rng,
            trees_per_ha=100.0,
            world_span_m=world_span_m,
            clumped=False,
            tree_top_temp_norm=canopy_t_norm,
        )
    elif tree_distribution == "trees_200_ha":
        voxel_occ, voxel_temp, vol_dens, proj_cov, eff_tpha = _build_discrete_tree_canopy(
            rng,
            trees_per_ha=200.0,
            world_span_m=world_span_m,
            clumped=False,
            tree_top_temp_norm=canopy_t_norm,
        )
    elif tree_distribution == "clumped_canopy":
        voxel_occ, voxel_temp, vol_dens, proj_cov, eff_tpha = _build_discrete_tree_canopy(
            rng,
            trees_per_ha=200.0 if target_occ_nominal >= 0.55 else 100.0,
            world_span_m=world_span_m,
            clumped=True,
            tree_top_temp_norm=canopy_t_norm,
        )
    else:
        voxel_occ, voxel_temp_raw, vol_dens, proj_cov = _build_3d_voxel_canopy(
            rng, target_projected_cov=target_occ_nominal, nz=8, ny=160, nx=160
        )
        # Shift MR-22's default 0.28 canopy temp by physical temperature delta
        voxel_temp = np.clip(voxel_temp_raw + (canopy_t_norm - 0.28), 0.10, 0.78).astype(np.float32)
        eff_tpha = round(proj_cov * 320.0, 1)

    g_res = 256
    # Ground thermal field modulated by ambient temperature & subtle sunlit warm patches
    n_lo = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(g_res, g_res)).astype(np.float32), sigma=9.0)
    n_hi = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(g_res, g_res)).astype(np.float32), sigma=2.2)
    ground_shadow = _compute_sun_cast_shadows(
        voxel_occ,
        world_span_m=world_span_m,
        altitude_m=altitude_m,
        canopy_z_top=canopy_z_top,
        canopy_z_bot=canopy_z_bot,
        sun_elevation_deg=sun_elevation_deg,
        sun_azimuth_deg=sun_azimuth_deg,
        ambient_light=ambient_light,
        g_res=g_res,
    )
    # Sunlit patches warm up more on hot days (realistic solar thermal heating!)
    sun_heat = max(0.0, (float(ambient_temp_k) - 278.0) / 34.0) * 0.08 * (ground_shadow - float(ambient_light))
    ground_temp = np.clip(ground_t_norm + 0.045 * n_lo + 0.022 * n_hi + sun_heat, 0.08, 0.78).astype(np.float32)

    # Undulating terrain height grid (flat when terrain_relief_m == 0)
    if abs(float(terrain_relief_m)) > 1e-4:
        t_raw = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(g_res, g_res)).astype(np.float32), sigma=28.0)
        t_norm = t_raw / max(float(np.max(np.abs(t_raw))), 1e-4)
        ground_z_grid = (float(altitude_m) + float(terrain_relief_m) * t_norm).astype(np.float32)
    else:
        ground_z_grid = np.full((g_res, g_res), float(altitude_m), dtype=np.float32)

    ground_rgb_albedo = _build_forest_floor_rgb_albedo(rng, g_res=g_res, sun_elevation_deg=sun_elevation_deg)
    voxel_rgb = _build_canopy_voxel_rgb(
        rng, voxel_occ, sun_elevation_deg=sun_elevation_deg, ambient_light=ambient_light
    )

    safe_r = max(2.8, 0.56 * half_fov_span * (img_h / max(img_w, 1)))
    targets_ext: list[ExtendedTargetSpec] = []
    targets_base: list[TargetSpec] = []
    tid = 1
    placed_xy: list[tuple[float, float]] = []

    height_map = {"lying": 0.35, "sitting": 0.95, "standing": 1.70}
    pose_h = float(height_map.get(person_pose, 0.35))

    for _ in range(int(num_persons)):
        for _try in range(45):
            tx = float(rng.uniform(-safe_r, safe_r))
            ty = float(rng.uniform(-safe_r * 0.85, safe_r * 0.85))
            if all(math.hypot(tx - px, ty - py) >= max(2.6, 0.25 * safe_r) for px, py in placed_xy):
                placed_xy.append((tx, ty))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                rot_z = float(rng.uniform(0.0, 2.0 * math.pi))
                jk, pt, sk, hr = _sample_clothing_palette(rng, clothing_mode)
                t_ext = ExtendedTargetSpec(
                    target_id=tid,
                    wx=tx,
                    wy=ty,
                    height_m=pose_h,
                    is_person=True,
                    pose=person_pose,
                    contrast=person_contrast,
                    vx_mps=float(moving_speed_mps) * math.cos(ang),
                    vy_mps=float(moving_speed_mps) * math.sin(ang),
                    rot_z_rad=rot_z,
                    clothing_rgb=jk,
                    pants_rgb=pt,
                    skin_rgb=sk,
                    hair_rgb=hr,
                    clothing_mode=clothing_mode,
                    anomaly_kind="person",
                )
                targets_ext.append(t_ext)
                targets_base.append(
                    TargetSpec(
                        target_id=tid,
                        wx=tx,
                        wy=ty,
                        height_m=pose_h,
                        is_person=True,
                        pose=person_pose,
                        contrast=person_contrast,
                        vx_mps=t_ext.vx_mps,
                        vy_mps=t_ext.vy_mps,
                    )
                )
                tid += 1
                break

    if include_non_person_anomaly:
        for _ in range(2):
            for _try in range(40):
                tx = float(rng.uniform(-safe_r, safe_r))
                ty = float(rng.uniform(-safe_r * 0.85, safe_r * 0.85))
                if all(math.hypot(tx - px, ty - py) >= 2.2 for px, py in placed_xy):
                    placed_xy.append((tx, ty))
                    t_ext = ExtendedTargetSpec(
                        target_id=tid,
                        wx=tx,
                        wy=ty,
                        height_m=0.30,
                        is_person=False,
                        pose="rock",
                        contrast="warm",
                        rot_z_rad=float(rng.uniform(0.0, math.pi)),
                        clothing_rgb=(0.48, 0.46, 0.43),
                        anomaly_kind="warm_rock",
                    )
                    targets_ext.append(t_ext)
                    targets_base.append(
                        TargetSpec(
                            target_id=tid,
                            wx=tx,
                            wy=ty,
                            height_m=0.30,
                            is_person=False,
                            pose="rock",
                            contrast="warm",
                        )
                    )
                    tid += 1
                    break

    # RGB-only background clutter (fallen logs, pale rocks, small packs) — cool in thermal!
    for ci in range(int(rgb_clutter_count)):
        for _try in range(30):
            tx = float(rng.uniform(-safe_r * 1.1, safe_r * 1.1))
            ty = float(rng.uniform(-safe_r * 1.0, safe_r * 1.0))
            if all(math.hypot(tx - px, ty - py) >= 1.8 for px, py in placed_xy):
                placed_xy.append((tx, ty))
                kind = "rgb_clutter_log" if (ci % 2 == 0) else "rgb_clutter_pack"
                col = (0.31, 0.24, 0.17) if kind == "rgb_clutter_log" else (0.50, 0.44, 0.36)
                targets_ext.append(
                    ExtendedTargetSpec(
                        target_id=tid,
                        wx=tx,
                        wy=ty,
                        height_m=0.25,
                        is_person=False,
                        pose="clutter",
                        contrast="ambient",
                        rot_z_rad=float(rng.uniform(0.0, math.pi)),
                        clothing_rgb=col,
                        anomaly_kind=kind,
                    )
                )
                tid += 1
                break

    base = VolumetricForestScene(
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
        targets=targets_base,
        pose_noise_t_m=float(pose_noise_t_m),
        pose_noise_rot_deg=float(pose_noise_rot_deg),
    )

    return PairedRGBThermalScene(
        base_scene=base,
        targets_ext=targets_ext,
        tree_distribution=tree_distribution,
        trees_per_ha_effective=round(float(eff_tpha), 1),
        clothing_mode=clothing_mode,
        ambient_temp_k=float(ambient_temp_k),
        tree_top_temp_k=float(tree_top_temp_k),
        sun_elevation_deg=float(sun_elevation_deg),
        sun_azimuth_deg=float(sun_azimuth_deg),
        ambient_light=float(ambient_light),
        terrain_relief_m=float(terrain_relief_m),
        ground_z_grid=ground_z_grid,
        ground_rgb_albedo=ground_rgb_albedo,
        ground_shadow_factor=ground_shadow,
        voxel_rgb=voxel_rgb,
        rgb_shift_px=(float(rgb_shift_px[0]), float(rgb_shift_px[1])),
    )


def _sample_ground_z(paired: PairedRGBThermalScene, wx: np.ndarray | float, wy: np.ndarray | float) -> np.ndarray | float:
    g_res = paired.ground_z_grid.shape[0]
    inv_span = 1.0 / paired.base_scene.world_span_m
    is_scalar = np.ndim(wx) == 0 and np.ndim(wy) == 0
    wx_a = np.atleast_1d(np.asarray(wx, dtype=np.float64))
    wy_a = np.atleast_1d(np.asarray(wy, dtype=np.float64))
    fx = np.clip((wx_a * inv_span + 0.5) * (g_res - 1), 0.0, g_res - 1.001)
    fy = np.clip((wy_a * inv_span + 0.5) * (g_res - 1), 0.0, g_res - 1.001)
    vals = ndimage.map_coordinates(paired.ground_z_grid, [fy, fx], order=1, mode="nearest").astype(np.float64)
    return float(vals[0]) if is_scalar else vals


def _trace_canopy_rays_paired(
    paired: PairedRGBThermalScene,
    cam_center: np.ndarray,
    dirs_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace rays front-to-back through exact shared 3D canopy voxels for BOTH thermal & RGB."""

    sc = paired.base_scene
    nz, ny, nx = sc.voxel_occ.shape
    z_slices = np.linspace(sc.canopy_z_top, sc.canopy_z_bot, nz, dtype=np.float64)
    dz = np.where(np.abs(dirs_world[..., 2]) > 1e-6, dirs_world[..., 2], 1e-6)
    inv_span = 1.0 / sc.world_span_m

    hit = np.zeros(dirs_world.shape[:-1], dtype=bool)
    hit_temp = np.zeros(dirs_world.shape[:-1], dtype=np.float32)
    hit_rgb = np.zeros(dirs_world.shape[:-1] + (3,), dtype=np.float32)

    for zi in range(nz):
        t_z = (z_slices[zi] - cam_center[2]) / dz
        wx = cam_center[0] + dirs_world[..., 0] * t_z
        wy = cam_center[1] + dirs_world[..., 1] * t_z
        ix = np.clip(np.round((wx * inv_span + 0.5) * (nx - 1)).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.round((wy * inv_span + 0.5) * (ny - 1)).astype(np.int32), 0, ny - 1)
        in_bounds = (t_z > 0.0) & (np.abs(wx) <= 0.5 * sc.world_span_m) & (np.abs(wy) <= 0.5 * sc.world_span_m)
        occ_slice = in_bounds & sc.voxel_occ[zi, iy, ix]
        newly_hit = (~hit) & occ_slice
        if np.any(newly_hit):
            iy_h = iy[newly_hit]
            ix_h = ix[newly_hit]
            hit_temp[newly_hit] = sc.voxel_temp[zi, iy_h, ix_h]
            hit_rgb[newly_hit] = paired.voxel_rgb[zi, iy_h, ix_h]
            hit |= newly_hit
    return hit, hit_temp, hit_rgb


def _paint_paired_targets(
    paired: PairedRGBThermalScene,
    wx_g: np.ndarray,
    wy_g: np.ndarray,
    cam_center: np.ndarray,
    dirs_world: np.ndarray,
    view_time_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Render physically distinct ground+target thermal AND RGB images with shared 3D geometry."""

    sc = paired.base_scene
    g_res = sc.ground_temp.shape[0]
    inv_span = 1.0 / sc.world_span_m
    fx = np.clip((wx_g * inv_span + 0.5) * (g_res - 1), 0.0, g_res - 1.001)
    fy = np.clip((wy_g * inv_span + 0.5) * (g_res - 1), 0.0, g_res - 1.001)

    th_g = ndimage.map_coordinates(sc.ground_temp, [fy, fx], order=1, mode="nearest").astype(np.float32)
    shad_g = ndimage.map_coordinates(paired.ground_shadow_factor, [fy, fx], order=1, mode="nearest").astype(np.float32)
    rgb_g = np.stack(
        [
            ndimage.map_coordinates(paired.ground_rgb_albedo[:, :, c], [fy, fx], order=1, mode="nearest").astype(np.float32)
            for c in range(3)
        ],
        axis=-1,
    )
    rgb_g = np.clip(rgb_g * shad_g[:, :, None], 0.03, 0.95).astype(np.float32)

    bg_th_ref = th_g.copy()
    bg_rgb_ref = rgb_g.copy()

    dz = np.where(np.abs(dirs_world[..., 2]) > 1e-6, dirs_world[..., 2], 1e-6)
    sun_az = math.radians(paired.sun_azimuth_deg)
    sun_el = math.radians(max(15.0, paired.sun_elevation_deg))
    shad_dx = -0.35 * (1.0 / max(math.tan(sun_el), 0.25)) * math.cos(sun_az)
    shad_dy = -0.35 * (1.0 / max(math.tan(sun_el), 0.25)) * math.sin(sun_az)

    person_masks: dict[int, np.ndarray] = {}

    for tgt in paired.targets_ext:
        tx = tgt.wx + tgt.vx_mps * float(view_time_s)
        ty = tgt.wy + tgt.vy_mps * float(view_time_s)
        tz_ground = float(_sample_ground_z(paired, tx, ty))
        z_body = tz_ground - 0.5 * tgt.height_m
        t_b = (z_body - cam_center[2]) / dz
        bx = cam_center[0] + dirs_world[..., 0] * t_b
        by = cam_center[1] + dirs_world[..., 1] * t_b

        # Rotate into target's local frame (u = lateral across shoulders, v = longitudinal head->feet)
        ca, sa = math.cos(tgt.rot_z_rad), math.sin(tgt.rot_z_rad)
        dx = bx - tx
        dy = by - ty
        lu = ca * dx + sa * dy
        lv = -sa * dx + ca * dy

        if tgt.is_person:
            # Soft cast drop-shadow on forest floor adjacent to person
            dsx = (wx_g - (tx + shad_dx * tgt.height_m)) / (0.48 if tgt.pose == "lying" else 0.42)
            dsy = (wy_g - (ty + shad_dy * tgt.height_m)) / (0.95 if tgt.pose == "lying" else 0.42)
            drop_sh = (dsx ** 2 + dsy ** 2) <= 1.0
            if np.any(drop_sh):
                rgb_g[drop_sh] *= 0.68

            # Realistic articulated silhouette per pose
            if tgt.pose == "lying":
                torso = ((lu / 0.27) ** 2 + ((lv + 0.10) / 0.44) ** 2) <= 1.0
                head = ((lu / 0.14) ** 2 + ((lv + 0.70) / 0.17) ** 2) <= 1.0
                arm_l = (((lu + 0.35) / 0.10) ** 2 + ((lv + 0.04) / 0.38) ** 2) <= 1.0
                arm_r = (((lu - 0.35) / 0.10) ** 2 + ((lv + 0.04) / 0.38) ** 2) <= 1.0
                leg_l = (((lu + 0.13) / 0.11) ** 2 + ((lv - 0.62) / 0.44) ** 2) <= 1.0
                leg_r = (((lu - 0.13) / 0.11) ** 2 + ((lv - 0.62) / 0.44) ** 2) <= 1.0
                body_mask = torso | head | arm_l | arm_r | leg_l | leg_r
                dist2 = (lu / 0.42) ** 2 + (lv / 0.96) ** 2
                jacket_m = torso | arm_l | arm_r
                pants_m = leg_l | leg_r
            elif tgt.pose == "sitting":
                torso = ((lu / 0.28) ** 2 + ((lv + 0.10) / 0.30) ** 2) <= 1.0
                head = ((lu / 0.14) ** 2 + ((lv + 0.46) / 0.16) ** 2) <= 1.0
                arm_l = (((lu + 0.32) / 0.10) ** 2 + ((lv + 0.04) / 0.24) ** 2) <= 1.0
                arm_r = (((lu - 0.32) / 0.10) ** 2 + ((lv + 0.04) / 0.24) ** 2) <= 1.0
                leg_l = (((lu + 0.13) / 0.12) ** 2 + ((lv - 0.34) / 0.26) ** 2) <= 1.0
                leg_r = (((lu - 0.13) / 0.12) ** 2 + ((lv - 0.34) / 0.26) ** 2) <= 1.0
                body_mask = torso | head | arm_l | arm_r | leg_l | leg_r
                dist2 = (lu / 0.38) ** 2 + (lv / 0.62) ** 2
                jacket_m = torso | arm_l | arm_r
                pants_m = leg_l | leg_r
            else:  # standing top-down
                shoulders = ((lu / 0.34) ** 2 + (lv / 0.22) ** 2) <= 1.0
                head = ((lu / 0.15) ** 2 + (lv / 0.15) ** 2) <= 1.0
                arm_l = (((lu + 0.34) / 0.10) ** 2 + (lv / 0.15) ** 2) <= 1.0
                arm_r = (((lu - 0.34) / 0.10) ** 2 + (lv / 0.15) ** 2) <= 1.0
                body_mask = shoulders | head | arm_l | arm_r
                dist2 = (lu / 0.38) ** 2 + (lv / 0.26) ** 2
                jacket_m = shoulders | arm_l | arm_r
                pants_m = np.zeros_like(body_mask)

            person_masks[tgt.target_id] = body_mask
            if np.any(body_mask):
                # Thermal signature (preserves MR-22's verified core gradient; shrinks when ambient_temp_k rises!)
                peak_th = 0.90 if tgt.contrast == "warm" else max(0.56, float(np.median(bg_th_ref)) + 0.12)
                prof_th = peak_th - 0.14 * np.clip(dist2[body_mask], 0.0, 1.0)
                th_g[body_mask] = np.maximum(th_g[body_mask], prof_th.astype(np.float32))

                # RGB signature: physically shaded by local canopy shadow + subtle 3D limb curvature
                shade_3d = np.clip(1.06 - 0.26 * np.clip(dist2, 0.0, 1.0), 0.72, 1.08) * shad_g
                if np.any(pants_m):
                    rgb_g[pants_m] = np.clip(
                        np.asarray(tgt.pants_rgb, dtype=np.float32)[None, :] * shade_3d[pants_m, None], 0.04, 0.96
                    )
                if np.any(jacket_m):
                    rgb_g[jacket_m] = np.clip(
                        np.asarray(tgt.clothing_rgb, dtype=np.float32)[None, :] * shade_3d[jacket_m, None], 0.04, 0.96
                    )
                if np.any(head):
                    # Hair crown + small face/skin highlight on anterior edge
                    hair_col = np.asarray(tgt.hair_rgb, dtype=np.float32)
                    skin_col = np.asarray(tgt.skin_rgb, dtype=np.float32)
                    face_m = head & (lv < (float(np.mean(lv[head])) if np.any(head) else 0.0))
                    rgb_g[head] = np.clip(hair_col[None, :] * shade_3d[head, None], 0.04, 0.95)
                    if np.any(face_m):
                        rgb_g[face_m] = np.clip(skin_col[None, :] * shade_3d[face_m, None], 0.06, 0.96)
        elif tgt.anomaly_kind == "warm_rock":
            # Sunlit boulder: warm in thermal (MR-22 distractor), textured granite-grey stone in RGB!
            rock_m = ((lu / 0.65) ** 2 + (lv / 0.48) ** 2) <= 1.0
            if np.any(rock_m):
                th_g[rock_m] = np.maximum(th_g[rock_m], np.float32(0.84))
                rock_shade = (0.85 + 0.15 * np.cos(lu[rock_m] * 3.0)) * shad_g[rock_m]
                rgb_g[rock_m] = np.clip(
                    np.asarray(tgt.clothing_rgb, dtype=np.float32)[None, :] * rock_shade[:, None], 0.08, 0.85
                )
        elif tgt.anomaly_kind == "rgb_clutter_log":
            log_m = (np.abs(lu) <= 0.22) & (np.abs(lv) <= 1.15)
            if np.any(log_m):
                rgb_g[log_m] = np.clip(
                    np.asarray(tgt.clothing_rgb, dtype=np.float32)[None, :] * (0.90 * shad_g[log_m, None]), 0.05, 0.70
                )
        else:  # rgb_clutter_pack (non-person static object)
            pk_m = ((lu / 0.30) ** 2 + (lv / 0.24) ** 2) <= 1.0
            if np.any(pk_m):
                rgb_g[pk_m] = np.clip(
                    np.asarray(tgt.clothing_rgb, dtype=np.float32)[None, :] * (0.95 * shad_g[pk_m, None]), 0.06, 0.80
                )

    return th_g, rgb_g, person_masks, bg_th_ref, bg_rgb_ref


def project_paired_person_boxes(
    paired: PairedRGBThermalScene,
    *,
    view_idx: int | None = None,
    view_time_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Project exact 3D ground-truth person bounding boxes into view `view_idx` (with pose, yaw, relief, motion)."""

    sc = paired.base_scene
    vidx = sc.ref_idx if view_idx is None else int(view_idx)
    M = sc.Ms_true[vidx]
    R, t = M[:, :3], M[:, 3]
    K = sc.K
    boxes: list[dict[str, Any]] = []
    for tgt in paired.targets_ext:
        if not tgt.is_person:
            continue
        tx = tgt.wx + tgt.vx_mps * float(view_time_s)
        ty = tgt.wy + tgt.vy_mps * float(view_time_s)
        tz_bot = float(_sample_ground_z(paired, tx, ty))
        tz_top = tz_bot - tgt.height_m

        if tgt.pose == "lying":
            rx, ry = 0.48, 1.06
        elif tgt.pose == "sitting":
            rx, ry = 0.44, 0.66
        else:
            rx, ry = 0.46, 0.38

        ca, sa = math.cos(tgt.rot_z_rad), math.sin(tgt.rot_z_rad)
        corners = []
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                du = sx * rx
                dv = sy * ry
                wx = tx + ca * du - sa * dv
                wy = ty + sa * du + ca * dv
                for zz in (tz_bot, tz_top):
                    corners.append([wx, wy, zz])
        corners_arr = np.array(corners, dtype=np.float64)
        p_cam = (R @ corners_arr.T).T + t[None, :]
        uv = (K @ p_cam.T).T
        u = uv[:, 0] / np.maximum(uv[:, 2], 1e-6)
        v = uv[:, 1] / np.maximum(uv[:, 2], 1e-6)
        x1 = float(np.clip(np.min(u), 0.0, sc.img_w - 1.0))
        y1 = float(np.clip(np.min(v), 0.0, sc.img_h - 1.0))
        x2 = float(np.clip(np.max(u), 0.0, sc.img_w))
        y2 = float(np.clip(np.max(v), 0.0, sc.img_h))
        if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
            boxes.append(
                {
                    "target_id": tgt.target_id,
                    "wx": tx,
                    "wy": ty,
                    "height_m": tgt.height_m,
                    "pose": tgt.pose,
                    "contrast": tgt.contrast,
                    "clothing_mode": tgt.clothing_mode,
                    "box_xyxy": [x1, y1, x2, y2],
                }
            )
    return boxes


def render_paired_rgb_thermal_views(
    paired: PairedRGBThermalScene,
    *,
    view_indices: Sequence[int] | None = None,
    dt_per_view_s: float = 0.15,
) -> dict[str, Any]:
    """Render synchronized paired RGB (`uint8 HxWx3`) and Thermal (`float32 [0,1] HxW`) views.

    Also computes per-target, per-modality ground-truth pixel visibility fractions:
    - ``target_geo_vis``: unoccluded geometric fraction of person pixels
    - ``target_th_vis``: unoccluded AND thermal contrast >= 0.08
    - ``target_rgb_vis``: unoccluded AND RGB color/luma contrast >= 0.06
    """

    sc = paired.base_scene
    v_list = list(range(sc.num_views)) if view_indices is None else [int(i) for i in view_indices]
    H, W = sc.img_h, sc.img_w
    K = sc.K
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    d_cam = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones((H, W), dtype=np.float64)], axis=-1)

    th_views: dict[int, np.ndarray] = {}
    rgb_views: dict[int, np.ndarray] = {}
    vis_per_target: dict[int, dict[str, list[float]]] = {
        t.target_id: {"geo": [], "thermal": [], "rgb": []} for t in paired.targets_ext if t.is_person
    }

    sx_px, sy_px = paired.rgb_shift_px

    for step_k, vi in enumerate(v_list):
        M = sc.Ms_true[vi]
        R = M[:, :3]
        cam_c = av.camera_center_from_m3x4(M)
        dirs_w = np.einsum("ij,hwj->hwi", R.T, d_cam)
        dz = np.where(np.abs(dirs_w[..., 2]) > 1e-6, dirs_w[..., 2], 1e-6)

        # Two-step intersection with terrain relief (exact in 1 step if flat)
        t_g = (sc.altitude_m - cam_c[2]) / dz
        wx_g = cam_c[0] + dirs_w[..., 0] * t_g
        wy_g = cam_c[1] + dirs_w[..., 1] * t_g
        if abs(paired.terrain_relief_m) > 1e-4:
            z_g = _sample_ground_z(paired, wx_g, wy_g)
            t_g = (z_g - cam_c[2]) / dz
            wx_g = cam_c[0] + dirs_w[..., 0] * t_g
            wy_g = cam_c[1] + dirs_w[..., 1] * t_g

        th_g, rgb_g, p_masks, bg_th_ref, bg_rgb_ref = _paint_paired_targets(
            paired, wx_g, wy_g, cam_c, dirs_w, view_time_s=step_k * dt_per_view_s
        )
        hit_c, temp_c, rgb_c = _trace_canopy_rays_paired(paired, cam_c, dirs_w)

        # Modality-specific pixel visibility before sensor noise
        for tid, pm in p_masks.items():
            n_tot = int(np.sum(pm))
            if n_tot == 0:
                vis_per_target[tid]["geo"].append(0.0)
                vis_per_target[tid]["thermal"].append(0.0)
                vis_per_target[tid]["rgb"].append(0.0)
            else:
                unocc = pm & (~hit_c)
                th_diff = np.abs(th_g - bg_th_ref) >= 0.08
                rgb_diff = np.linalg.norm(rgb_g - bg_rgb_ref, axis=-1) >= 0.06
                vis_per_target[tid]["geo"].append(float(np.sum(unocc) / n_tot))
                vis_per_target[tid]["thermal"].append(float(np.sum(unocc & th_diff) / n_tot))
                vis_per_target[tid]["rgb"].append(float(np.sum(unocc & rgb_diff) / n_tot))

        th_im = np.where(hit_c, temp_c, th_g)
        rgb_im = np.where(hit_c[:, :, None], rgb_c, rgb_g)

        # Sensor PSF + realistic camera noise (independent per modality!)
        th_im = ndimage.gaussian_filter(th_im, sigma=0.65)
        for c in range(3):
            rgb_im[:, :, c] = ndimage.gaussian_filter(rgb_im[:, :, c], sigma=0.45)

        rng_v = np.random.default_rng(sc.seed * 1009 + vi * 37 + 13)
        th_im = np.clip(th_im + rng_v.normal(0.0, 0.014, size=th_im.shape), 0.0, 1.0).astype(np.float32)
        rgb_im = np.clip(rgb_im + rng_v.normal(0.0, 0.012, size=rgb_im.shape), 0.0, 1.0).astype(np.float32)

        # Optional residual RGB-thermal rig misalignment (applied ONLY to RGB observation)
        if abs(sx_px) > 1e-4 or abs(sy_px) > 1e-4:
            for c in range(3):
                rgb_im[:, :, c] = ndimage.shift(rgb_im[:, :, c], shift=(sy_px, sx_px), order=1, mode="nearest")

        th_views[vi] = th_im
        rgb_views[vi] = np.clip(np.round(rgb_im * 255.0), 0, 255).astype(np.uint8)

    modality_visibility: dict[int, dict[str, float]] = {}
    for tid, d in vis_per_target.items():
        modality_visibility[tid] = {
            "mean_geo_vis": round(float(np.mean(d["geo"])) if d["geo"] else 0.0, 4),
            "max_geo_vis": round(float(np.max(d["geo"])) if d["geo"] else 0.0, 4),
            "mean_thermal_vis": round(float(np.mean(d["thermal"])) if d["thermal"] else 0.0, 4),
            "max_thermal_vis": round(float(np.max(d["thermal"])) if d["thermal"] else 0.0, 4),
            "mean_rgb_vis": round(float(np.mean(d["rgb"])) if d["rgb"] else 0.0, 4),
            "max_rgb_vis": round(float(np.max(d["rgb"])) if d["rgb"] else 0.0, 4),
        }

    return {
        "thermal_views": th_views,
        "rgb_views": rgb_views,
        "modality_visibility": modality_visibility,
    }


# ---------------------------------------------------------------------------
# 3. Reusable MR-28 Pipeline Helpers for Simulated Scenes (Unmodified Canonical Core)
# ---------------------------------------------------------------------------


def run_mr28_pipeline1a_on_scene(
    per_view_th_preds: dict[int, list[EvaluationPrediction]],
    per_view_rgb_preds: dict[int, list[EvaluationPrediction]],
    *,
    view_indices: Sequence[int],
    extrinsics_m3x4: np.ndarray,
    ref_index: int,
    K: np.ndarray,
    distance_d: float,
    image_id: str,
    th_conf_floor: float = 0.50,
    th_rescue_conf: float = 0.995,
    loc_w_th: float = 0.55,
    iou_match: float = 0.15,
    center_tol_px: float = 18.0,
) -> list[EvaluationPrediction]:
    """MR-28 Pipeline 1a (Maximum-Localization): per-view thermal-preserving RGB loc-refine -> MR-25 box consensus."""

    per_view_refined: dict[int, list[EvaluationPrediction]] = {}
    for vi in view_indices:
        th_d = [{"box": list(p.box), "confidence": float(p.confidence)} for p in per_view_th_preds.get(int(vi), [])]
        rgb_d = [{"box": list(p.box), "confidence": float(p.confidence)} for p in per_view_rgb_preds.get(int(vi), [])]
        ref_d = fuse_mv_thermal_with_rgb_branch(
            th_d,
            rgb_d,
            "th_conf_unchanged_rgb_loc_refine",
            loc_w_th=loc_w_th,
            iou_match=iou_match,
            center_tol_px=center_tol_px,
        )
        per_view_refined[int(vi)] = [
            EvaluationPrediction(image_id, list(d["box"]), float(d["confidence"])) for d in ref_d
        ]

    fused, _, _ = run_canonical_mr25_exact(
        per_view_refined,
        view_indices=view_indices,
        extrinsics_m3x4=extrinsics_m3x4,
        ref_index=ref_index,
        K=K,
        distance_d=distance_d,
        tilt_x_deg=0.0,
        tilt_y_deg=0.0,
        image_id=image_id,
        source_conf_floor=th_conf_floor,
        single_view_rescue_conf=th_rescue_conf,
    )
    return fused


def paired_scene_delta_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261213,
) -> dict[str, float]:
    """Paired bootstrap mean difference (A - B) and 95% CI across matched simulated scenes."""

    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if len(a) == 0 or len(a) != len(b):
        return {"mean_diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    diff = a - b
    mean_d = float(np.mean(diff))
    if len(diff) < 2:
        return {"mean_diff": round(mean_d, 4), "ci_lo": round(mean_d, 4), "ci_hi": round(mean_d, 4)}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(diff), size=(int(n_boot), len(diff)))
    boots = np.mean(diff[idx], axis=1)
    return {
        "mean_diff": round(mean_d, 4),
        "ci_lo": round(float(np.quantile(boots, 0.025)), 4),
        "ci_hi": round(float(np.quantile(boots, 0.975)), 4),
    }


__all__ = [
    "ExtendedTargetSpec",
    "PairedRGBThermalScene",
    "assert_mr29_split_allowed",
    "compute_oracle_and_simple_coverage",
    "estimate_deployable_coverage_and_uncertainty",
    "evaluate_deployable_vs_oracle_blindspots",
    "generate_paired_rgb_thermal_scene",
    "official_multimodal_simulation_audit",
    "paired_scene_delta_ci",
    "project_paired_person_boxes",
    "render_paired_rgb_thermal_views",
    "run_mr28_pipeline1a_on_scene",
]
