"""MR-27A: Comprehensive Official AOS Dataset Audit and MR-07 / MR-28 Preparation.

Provides:
1. Primary-source-verified structured audit tables covering all 13 official AOS Data
   resources listed in ``JKU-ICG/AOS/AOS Data/README.md`` (plus linked Zenodo/Figshare/
   Google Drive records and publications).
2. Explicit dataset-to-research capability mapping (RGB detection, thermal detection,
   multi-view RGB, multi-view thermal, RGB-thermal fusion, multi-view + multi-modal
   fusion, geometric localization, depth/visibility, moving-person detection, and
   search-coverage uncertainty).
3. Cross-modal rigid-rig camera geometry verification (``K_rect @ R_rel @ K_rect^{-1}``)
   for ``RAW_lowresRGB`` (Zenodo 4024677) and edge-FFT spatial registration audit for
   ``Zenodo 6382373`` RGB vs. Thermal integral pairs, with hard split-isolation guards
   blocking all protected TEST partitions (``F0-F7, F9, F11``, ``test1376``, ``test900``).
4. Candidate experimental pipeline definitions for mandatory downstream tracks ``MR-07``
   (RGB-Thermal Fusion) and ``MR-28`` (Simultaneous Multi-View + Multi-Modal Fusion,
   Pipelines A-F).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from . import aos_visibility as av


PROTECTED_TEST_TOKENS: tuple[str, ...] = (
    "test1376",
    "test900",
    "aos_test",
    "forestbelongings_test",
    "wisard_test",
    "airesq_test",
)


def assert_mr27a_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard split-isolation guard blocking any protected TEST partition or AOS TEST scene."""

    low = str(split_name).strip().lower()
    if low == "test" or any(tok in low for tok in PROTECTED_TEST_TOKENS):
        raise ValueError(f"Protected TEST split '{split_name}' is strictly blocked in MR-27A.")
    if scene is not None:
        av.assert_non_test_scene(split_name.upper() if low in ("train", "valid", "test") else "TRAIN", scene)


# ---------------------------------------------------------------------------
# 1. Exact Cross-Modal Rigid-Rig Geometry Utilities (RAW_lowresRGB / Zenodo 4024677)
# ---------------------------------------------------------------------------


def aos_rectified_pinhole_intrinsics(width: int = 512, height: int = 512, f_factor: float = 0.95) -> np.ndarray:
    """Exact virtual pinhole intrinsics produced by ``_rectification/src/undistort.cpp``.

    Both ``RGB_rect`` (Sony A6000) and ``thermal_rect_meanAdj`` (FLIR) are rectified to
    512x512 using ``fx = width / f_factor``, ``fy = height / f_factor``, ``cx = width / 2``,
    ``cy = height / 2`` (default ``f_factor = 0.95`` -> ``50.815 deg`` FoV).
    """

    return np.array(
        [
            [float(width) / float(f_factor), 0.0, 0.5 * float(width)],
            [0.0, float(height) / float(f_factor), 0.5 * float(height)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def compute_cross_modal_rig_homography(
    m_rgb: np.ndarray,
    m_thermal: np.ndarray,
    K: np.ndarray,
    *,
    distance_d: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Compute homography ``H_{thermal -> rgb}`` for warping RGB pixels onto thermal coordinates.

    Returns ``(H_th_to_rgb, baseline_m, rel_rot_deg)``. When camera centers coincide
    (``baseline_m ~ 0`` as verified in ``RAW_lowresRGB`` COLMAP poses), the transformation
    reduces to an exact depth-independent rotational homography ``K @ R_rgb @ R_th^T @ K^{-1}``.
    """

    mr = np.asarray(m_rgb, dtype=np.float64)
    mt = np.asarray(m_thermal, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    K_inv = np.linalg.inv(K)

    cr = av.camera_center_from_m3x4(mr)
    ct = av.camera_center_from_m3x4(mt)
    baseline_m = float(np.linalg.norm(cr - ct))

    Rr, tr = mr[:, :3], mr[:, 3]
    Rt, tt = mt[:, :3], mt[:, 3]
    R_th_to_rgb = Rr @ Rt.T
    tr_val = float(np.clip((np.trace(R_th_to_rgb) - 1.0) * 0.5, -1.0, 1.0))
    rel_rot_deg = float(math.degrees(math.acos(tr_val)))

    if distance_d is not None and distance_d > 1e-4 and baseline_m > 1e-6:
        t_rel = tr - R_th_to_rgb @ tt
        n_th = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        H_cam = R_th_to_rgb + np.outer(t_rel, n_th) / float(distance_d)
    else:
        H_cam = R_th_to_rgb
    return K @ H_cam @ K_inv, baseline_m, rel_rot_deg


def warp_rgb_to_thermal_frame(
    rgb_img: np.ndarray,
    m_rgb: np.ndarray,
    m_thermal: np.ndarray,
    K: np.ndarray,
    *,
    distance_d: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Warp an ``(H, W, 3)`` rectified RGB frame into the aligned thermal camera pixel frame."""

    arr = np.asarray(rgb_img, dtype=np.float32)
    H, W = arr.shape[:2]
    H_th_to_rgb, baseline_m, rot_deg = compute_cross_modal_rig_homography(m_rgb, m_thermal, K, distance_d=distance_d)

    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    denom = H_th_to_rgb[2, 0] * xx + H_th_to_rgb[2, 1] * yy + H_th_to_rgb[2, 2]
    safe = np.where(np.abs(denom) > 1e-8, denom, 1e-8)
    u_src = (H_th_to_rgb[0, 0] * xx + H_th_to_rgb[0, 1] * yy + H_th_to_rgb[0, 2]) / safe
    v_src = (H_th_to_rgb[1, 0] * xx + H_th_to_rgb[1, 1] * yy + H_th_to_rgb[1, 2]) / safe
    valid = (denom > 1e-8) & (u_src >= 0.0) & (u_src <= W - 1.0) & (v_src >= 0.0) & (v_src <= H - 1.0)
    coords = np.stack([v_src, u_src], axis=0)

    if arr.ndim == 2:
        warped = ndimage.map_coordinates(arr, coords, order=1, mode="constant", cval=0.0).astype(np.float32)
        warped = np.where(valid, warped, 0.0).astype(np.float32)
    else:
        chans = [
            np.where(
                valid,
                ndimage.map_coordinates(arr[:, :, c], coords, order=1, mode="constant", cval=0.0).astype(np.float32),
                0.0,
            )
            for c in range(arr.shape[2])
        ]
        warped = np.stack(chans, axis=2)
    return warped, valid, baseline_m, rot_deg


def measure_edge_phase_shift_px(img_a: np.ndarray, img_b: np.ndarray) -> tuple[float, float, float]:
    """Measure cross-modal translation shift ``(dx, dy, norm_px)`` via Sobel-edge FFT phase correlation."""

    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(img_b, dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(axis=2)
    if b.ndim == 3:
        b = b.mean(axis=2)
    if a.max() > 1.5:
        a = a / 255.0
    if b.max() > 1.5:
        b = b / 255.0

    ea = np.hypot(ndimage.sobel(a, axis=0), ndimage.sobel(a, axis=1))
    eb = np.hypot(ndimage.sobel(b, axis=0), ndimage.sobel(b, axis=1))
    ea = ea - float(np.mean(ea))
    eb = eb - float(np.mean(eb))
    f1 = np.fft.fft2(ea)
    f2 = np.fft.fft2(eb)
    cross = f1 * np.conj(f2)
    cc = np.fft.ifft2(cross / (np.abs(cross) + 1e-8)).real
    H, W = cc.shape
    py, px = np.unravel_index(int(np.argmax(cc)), cc.shape)
    dy = float(py - H) if py > H // 2 else float(py)
    dx = float(px - W) if px > W // 2 else float(px)
    return dx, dy, float(math.hypot(dx, dy))


# ---------------------------------------------------------------------------
# 2. Primary-Source-Verified Official AOS Dataset Audit Tables (All 13 Entries)
# ---------------------------------------------------------------------------


def build_official_aos_dataset_audit_rows() -> list[dict[str, Any]]:
    """Comprehensive audit of all 13 official AOS datasets from JKU-ICG/AOS/AOS Data/README.md."""

    return [
        {
            "dataset_num": 1,
            "dataset_id": "aos_sim_33k",
            "official_name": "AOS Simulation — 33,000 Simulated Scenes (Image Restoration)",
            "source_url": "https://drive.google.com/drive/folders/1UC6sGGWkRpJjqyYOnqByaa_mxeucFmqJ",
            "publication": "Bostelmann-Arp et al. (2023) Gazebo AOS Sim / JKU-ICG AOS Simulation",
            "access_status": "public_gdrive_not_downloaded",
            "size_gb": "multi_gb_unverified_gdrive",
            "local_status": "not_downloaded_cluster_config_ready",
            "modalities": "Simulated RGB + Thermal + Depth (Gazebo)",
            "raw_vs_integral": "Simulated raw & integral pairs (100 & 200 trees/ha)",
            "camera_calib_poses": "Simulated exact Gazebo camera poses/intrinsics",
            "person_annotations": "Randomized simulated person poses & positions (unverified exact schema locally)",
            "rgb_thermal_paired": "yes_simulated",
            "multiview_calibrated": "yes_simulated",
            "supports_rgb_det": "sim_only",
            "supports_thermal_det": "sim_only",
            "supports_mv_rgb": "sim_only",
            "supports_mv_thermal": "sim_only",
            "supports_mr07_rgbt_fusion": "sim_only_not_real",
            "supports_mr28_mv_mm_fusion": "sim_only_not_real",
            "supports_geom_loc": "sim_only",
            "supports_depth_vis": "yes_sim_depth",
            "supports_moving_person": "no",
            "supports_search_cov": "yes_sim",
            "key_notes": "Useful for future sim-to-real fine-tuning only; not real UAV validation; not downloaded locally.",
        },
        {
            "dataset_num": 2,
            "dataset_id": "aos_reciprocal_visibility",
            "official_name": "Reciprocal Visibility for Guided Occlusion Removal",
            "source_url": "https://arxiv.org/abs/2402.06991 (AOS Data README mistakenly links Zenodo 10210035)",
            "publication": "Nathan, Strand, Shutin & Bimber (2024), IEEE GRSL, DOI 10.1109/LGRS.2024.3364956",
            "access_status": "broken_duplicate_link_no_separate_zenodo",
            "size_gb": "0.008 (duplicate link -> Zenodo 10210035 Image Fusion)",
            "local_status": "verified_link_error_no_dataset",
            "modalities": "Simulated point-cloud / visibility guidance in paper (no separate dataset archive found)",
            "raw_vs_integral": "N/A (duplicate Zenodo link points to Image Fusion Data.zip)",
            "camera_calib_poses": "Unavailable (no separate release)",
            "person_annotations": "None",
            "rgb_thermal_paired": "no",
            "multiview_calibrated": "no",
            "supports_rgb_det": "no",
            "supports_thermal_det": "no",
            "supports_mv_rgb": "no",
            "supports_mv_thermal": "no",
            "supports_mr07_rgbt_fusion": "no",
            "supports_mr28_mv_mm_fusion": "no",
            "supports_geom_loc": "no",
            "supports_depth_vis": "concept_only",
            "supports_moving_person": "no",
            "supports_search_cov": "concept_only",
            "key_notes": "Primary-source catch: JKU-ICG/AOS/AOS Data/README.md links Reciprocal Visibility to Zenodo 10210035 (Image Fusion). arXiv:2402.06991 has no GitHub/Zenodo link.",
        },
        {
            "dataset_num": 3,
            "dataset_id": "aos_image_fusion_10210035",
            "official_name": "Image Fusion (Single & Integral Multispectral Aerial Images)",
            "source_url": "https://zenodo.org/records/10210035 (Code: https://zenodo.org/records/10450971)",
            "publication": "Youssef & Bimber (2024), Remote Sensing 16(4):673, DOI 10.3390/rs16040673",
            "access_status": "public_zenodo_cc_by_4.0_local",
            "size_gb": "0.027 (Data 7.87 MB + Code 18.84 MB)",
            "local_status": "already_local_and_audited_mr17",
            "modalities": "6 tiny demo cases (RGB/thermal/wildfire/nesting single + integral demo PNGs)",
            "raw_vs_integral": "Pre-aligned single + integral demo pairs only (no multi-view stacks)",
            "camera_calib_poses": "None",
            "person_annotations": "None (demo qualitative examples only)",
            "rgb_thermal_paired": "demo_only_unannotated",
            "multiview_calibrated": "no",
            "supports_rgb_det": "no_gt",
            "supports_thermal_det": "no_gt",
            "supports_mv_rgb": "no",
            "supports_mv_thermal": "no",
            "supports_mr07_rgbt_fusion": "method_code_only_no_gt",
            "supports_mr28_mv_mm_fusion": "no",
            "supports_geom_loc": "no",
            "supports_depth_vis": "no",
            "supports_moving_person": "no",
            "supports_search_cov": "no",
            "key_notes": "Provides VGG19+Tikhonov fusion code (reproduced in MR-08/MR-17); Data.zip contains only 6 tiny unannotated demo scenes.",
        },
        {
            "dataset_num": 4,
            "dataset_id": "aos_stereo_depth_8423145",
            "official_name": "Stereoscopic Depth Estimation Through Foliage",
            "source_url": "https://zenodo.org/records/8423145",
            "publication": "Kerschner, Nathan, Mantiuk & Bimber (2023/2024)",
            "access_status": "public_zenodo_cc_by_4.0",
            "size_gb": "2.373 (data.zip 2372.63 MB + README.md)",
            "local_status": "metadata_and_readme_audited_not_downloaded",
            "modalities": "Stereoscopic AOS videos + 7 COLMAP sparse .ply point clouds (scenes 1-4) + psychophysics user study",
            "raw_vs_integral": "Disparity-scaled stereoscopic integral videos & user-study client (not single-frame detection benchmark)",
            "camera_calib_poses": "COLMAP .ply reconstructions only (scenes 1-4); no labeled multi-view RGB+T pose benchmark",
            "person_annotations": "Human depth-discrimination user-study ratings (AOS_Stereo_userstudy.xlsx), NOT person detection boxes",
            "rgb_thermal_paired": "no",
            "multiview_calibrated": "partial_colmap_ply_only",
            "supports_rgb_det": "no",
            "supports_thermal_det": "no",
            "supports_mv_rgb": "no",
            "supports_mv_thermal": "no",
            "supports_mr07_rgbt_fusion": "no",
            "supports_mr28_mv_mm_fusion": "no",
            "supports_geom_loc": "no",
            "supports_depth_vis": "human_stereo_study_comp_stereo_failed",
            "supports_moving_person": "no",
            "supports_search_cov": "no",
            "key_notes": "README explicitly confirms computational stereoscopic matching FAILED through foliage while human stereo perception succeeded; not suitable for MR-07/MR-28.",
        },
        {
            "dataset_num": 5,
            "dataset_id": "aos_saai_7867080",
            "official_name": "Synthetic Aperture Anomaly Imaging (SAAI)",
            "source_url": "https://zenodo.org/records/7867080",
            "publication": "Nathan & Bimber (2023), Remote Sensing 15(18):4369, DOI 10.3390/rs15184369",
            "access_status": "public_zenodo_cc_by_local",
            "size_gb": "0.123 (Data.zip 123.32 MB)",
            "local_status": "already_local_and_audited_mr21",
            "modalities": "Simulated RGB ONLY (6 scenarios: cloudy/sunny x 300/400/500 trees/ha; 0 real, 0 thermal)",
            "raw_vs_integral": "10 pre-warped single RGB + integral + binary RX + SAAI PNGs per scene",
            "camera_calib_poses": "None",
            "person_annotations": "None (0 masks, 0 boxes)",
            "rgb_thermal_paired": "no",
            "multiview_calibrated": "no",
            "supports_rgb_det": "unannotated_sim_only",
            "supports_thermal_det": "no",
            "supports_mv_rgb": "uncalibrated_sim_only",
            "supports_mv_thermal": "no",
            "supports_mr07_rgbt_fusion": "no",
            "supports_mr28_mv_mm_fusion": "no",
            "supports_geom_loc": "no",
            "supports_depth_vis": "no",
            "supports_moving_person": "no",
            "supports_search_cov": "no",
            "key_notes": "Fully audited in MR-21; simulated RGB only with zero thermal, zero poses, zero GT.",
        },
        {
            "dataset_num": 6,
            "dataset_id": "aos_swarms_7472380",
            "official_name": "AOS with Drone Swarms (Simulated Occlusion Removal & Tracking)",
            "source_url": "https://zenodo.org/records/7472380",
            "publication": "Nathan, Kurmi & Bimber (2023), Synthetic Aperture Sensing for Occlusion Removal with Drone Swarms",
            "access_status": "public_zenodo_cc_by_4.0",
            "size_gb": "11.660 (data.zip 11659.53 MB + README.md)",
            "local_status": "metadata_and_readme_audited_not_downloaded",
            "modalities": "Simulated RGB + Thermal single_images & integrals across 8 swarm/array scenarios (3/5/10 drones, linear/circular motion)",
            "raw_vs_integral": "Both simulated single_images & RGB/Thermal integral images + metric_area.json & Info.txt",
            "camera_calib_poses": "Simulated waypoint metadata (Info.txt / metric_area.json); unverified exact camera matrices",
            "person_annotations": "Unverified (simulated tracking debug outputs; no confirmed standard COCO/YOLO person box GT)",
            "rgb_thermal_paired": "yes_simulated_11.7gb",
            "multiview_calibrated": "simulated_swarm_only",
            "supports_rgb_det": "sim_only",
            "supports_thermal_det": "sim_only",
            "supports_mv_rgb": "sim_only",
            "supports_mv_thermal": "sim_only",
            "supports_mr07_rgbt_fusion": "sim_only_too_large_11.7gb",
            "supports_mr28_mv_mm_fusion": "sim_only_too_large_11.7gb",
            "supports_geom_loc": "sim_only",
            "supports_depth_vis": "no",
            "supports_moving_person": "yes_sim",
            "supports_search_cov": "yes_sim_swarm",
            "key_notes": "11.66 GB simulated swarm data; exceeds local storage and is synthetic-only, whereas real calibrated RGB+Thermal multi-view data is ALREADY local in Zenodo 4024677.",
        },
        {
            "dataset_num": 7,
            "dataset_id": "aos_iaos_6966437",
            "official_name": "Inverse Airborne Optical Sectioning (IAOS)",
            "source_url": "https://zenodo.org/records/6966437",
            "publication": "Nathan, Kurmi & Bimber (2022), Drones 6(9):231, DOI 10.3390/drones6090231",
            "access_status": "public_zenodo_cc_by_4.0_local",
            "size_gb": "0.079 (IAOS.zip 79.20 MB)",
            "local_status": "already_local_and_audited_mr20a",
            "modalities": "Real grayscale thermal ONLY (6 sequences, 166 R==G==B PNG frames; 0 RGB)",
            "raw_vs_integral": "Stationary-camera temporal frames + published IAOS/Radon outputs",
            "camera_calib_poses": "None (stationary camera)",
            "person_annotations": "None (0 verified bounding boxes)",
            "rgb_thermal_paired": "no",
            "multiview_calibrated": "no",
            "supports_rgb_det": "no",
            "supports_thermal_det": "unannotated_roi_diag_only",
            "supports_mv_rgb": "no",
            "supports_mv_thermal": "no",
            "supports_mr07_rgbt_fusion": "no",
            "supports_mr28_mv_mm_fusion": "no",
            "supports_geom_loc": "no",
            "supports_depth_vis": "no",
            "supports_moving_person": "yes_unannotated_real",
            "supports_search_cov": "no",
            "key_notes": "Fully audited in MR-20A; thermal-only stationary camera with zero box GT.",
        },
        {
            "dataset_num": 8,
            "dataset_id": "aos_camera_arrays_5680949",
            "official_name": "AOS Camera Arrays (Through-Foliage Tracking)",
            "source_url": "https://zenodo.org/records/5680949",
            "publication": "Nathan, Kurmi, Schedl & Bimber (2022), J. Remote Sensing, DOI 10.34133/2022/9812765",
            "access_status": "public_zenodo_cc_by_3.0_at_local",
            "size_gb": "0.361 (data.zip 360.64 MB)",
            "local_status": "already_local_and_audited_mr20b",
            "modalities": "Real RGB ONLY (20 synchronized 10-camera RGB sets = 220 PNGs; 0 thermal)",
            "raw_vs_integral": "10 synchronized camera views + 1 integral RGB per set",
            "camera_calib_poses": "None (0 calibration/pose/timestamp files)",
            "person_annotations": "None (0 GT boxes/identities)",
            "rgb_thermal_paired": "no",
            "multiview_calibrated": "no_uncalibrated_10cam",
            "supports_rgb_det": "unannotated_spatial_diag",
            "supports_thermal_det": "no",
            "supports_mv_rgb": "uncalibrated_unannotated",
            "supports_mv_thermal": "no",
            "supports_mr07_rgbt_fusion": "no",
            "supports_mr28_mv_mm_fusion": "no",
            "supports_geom_loc": "no",
            "supports_depth_vis": "no",
            "supports_moving_person": "no_static_sets_only",
            "supports_search_cov": "no",
            "key_notes": "Fully audited in MR-20B; RGB-only independent snapshots with zero videos, poses, thermal, or GT.",
        },
        {
            "dataset_num": 9,
            "dataset_id": "aos_combined_classification_5013640",
            "official_name": "Combined Person Classification with AOS",
            "source_url": "https://zenodo.org/records/5013640",
            "publication": "Kurmi, Schedl & Bimber (2022), Scientific Reports 12:3804, DOI 10.1038/s41598-022-07733-z",
            "access_status": "public_zenodo_cc_by_3.0_at",
            "size_gb": "0.951 (CombineClass_Paper_Data.zip 951.01 MB)",
            "local_status": "metadata_audited_not_downloaded_overlaps_4024677_6382373",
            "modalities": "Real RGB + Thermal integral classification data derived from the 18 SARAOS flights (Zenodo 4024677/6382373)",
            "raw_vs_integral": "Precomputed combined/integral images & classification paper outputs (no new raw COLMAP flights)",
            "camera_calib_poses": "Derived from Zenodo 4024677 flights (not separate new calibrated flights)",
            "person_annotations": "Derived from SARAOS flights (overlap with protected TEST flights F0-F7/F9/F11 requires split isolation)",
            "rgb_thermal_paired": "yes_derived_from_saraos_integral",
            "multiview_calibrated": "no_integral_level_only",
            "supports_rgb_det": "overlaps_6382373",
            "supports_thermal_det": "overlaps_6382373",
            "supports_mv_rgb": "no",
            "supports_mv_thermal": "no",
            "supports_mr07_rgbt_fusion": "secondary_redundant_with_6382373",
            "supports_mr28_mv_mm_fusion": "no",
            "supports_geom_loc": "no",
            "supports_depth_vis": "no",
            "supports_moving_person": "no",
            "supports_search_cov": "no",
            "key_notes": "Uses the same 18 SARAOS flights already local in Zenodo 4024677 + 6382373; downloading 951 MB is unnecessary for MR-07/MR-28.",
        },
        {
            "dataset_num": 10,
            "dataset_id": "aos_autonomous_sar_4349220",
            "official_name": "Autonomous Person Classification (Autonomous Drones for SAR in Forests)",
            "source_url": "https://zenodo.org/records/4349220",
            "publication": "Kurmi, Schedl & Bimber (2021), Autonomous Drones for SAR in Forests (Science Robotics / arXiv)",
            "access_status": "public_zenodo_cc_by_4.0",
            "size_gb": "7.934 (5 zips: Initial 2.71 GB, Predefined 4.91 GB, Adaptive 289 MB, Camera_Calib 19.8 MB)",
            "local_status": "metadata_and_readme_audited_not_downloaded",
            "modalities": "Real thermal 1D synthetic-aperture autonomous drone field flights (17 field experiments, 42 hidden persons; RGB secondary/not primary detection stream)",
            "raw_vs_integral": "Real 1D-aperture thermal captures, onboard integral detections, adaptive flight logs & camera calibration",
            "camera_calib_poses": "Yes (__Camera_Calibration.zip 19.84 MB + flight logs; 1D sparse sampling)",
            "person_annotations": "Field experiment detection logs (38/42 persons); unverified frame-level YOLO/COCO boxes",
            "rgb_thermal_paired": "no_primary_thermal_1d",
            "multiview_calibrated": "yes_1d_thermal_adaptive",
            "supports_rgb_det": "no",
            "supports_thermal_det": "yes_1d_field",
            "supports_mv_rgb": "no",
            "supports_mv_thermal": "yes_1d_aperture",
            "supports_mr07_rgbt_fusion": "no",
            "supports_mr28_mv_mm_fusion": "no",
            "supports_geom_loc": "partial_1d_gps",
            "supports_depth_vis": "no",
            "supports_moving_person": "no",
            "supports_search_cov": "yes_adaptive_search_reference",
            "key_notes": "7.93 GB thermal 1D autonomous field dataset; valuable reference for MR-27B UAV integration (3_Adaptive_Search.zip 289 MB & __Camera_Calibration.zip 19.8 MB), not RGB-thermal paired.",
        },
        {
            "dataset_num": 11,
            "dataset_id": "aos_person_classification_4024677",
            "official_name": "Person Classification with AOS (SARAOS RAW_lowresRGB + YOLO)",
            "source_url": "https://zenodo.org/records/4024677 (concept DOI 3894773)",
            "publication": "Schedl, Kurmi & Bimber (2020), Nature Machine Intelligence 2:783-790, DOI 10.1038/s42256-020-00261-3",
            "access_status": "public_zenodo_cc_by_4.0_local",
            "size_gb": "12.472 local (RAW_lowresRGB 4.52 GB + YOLO.zip 7.96 GB; RAW_highresRGB 47.66 GB not downloaded)",
            "local_status": "ALREADY_LOCAL_VERIFIED_PRIMARY_FOR_MR07_AND_MR28",
            "modalities": "Real calibrated 512x512 RGB (Sony A6000 RGB_rect) + 512x512 Thermal (FLIR thermal_rect_meanAdj) + COLMAP sparse 3D points3D.txt + KML GPS tracks",
            "raw_vs_integral": "BOTH raw calibrated multi-view frames (3,089 non-TEST RGB-T pairs across O1-O6/F8/F10) AND YOLO.zip single/integral subsets",
            "camera_calib_poses": "YES VERIFIED: FLIR & Sony A6000 OpenCV pinhole YAML + shared-COLMAP RGB_poses.json & thermal_poses.json (0.0000m center offset, constant 0.890 deg rigid rotation!)",
            "person_annotations": "YES VERIFIED: 40 non-TEST reference viewpoints with 192 confirmed person boxes in YOLO.zip (TEST F0-F7/F9/F11 strictly locked!)",
            "rgb_thermal_paired": "YES_VERIFIED_EXACT_RIGID_RIG_3089_PAIRS",
            "multiview_calibrated": "YES_VERIFIED_BOTH_RGB_AND_THERMAL",
            "supports_rgb_det": "yes_verified",
            "supports_thermal_det": "yes_verified",
            "supports_mv_rgb": "yes_verified",
            "supports_mv_thermal": "yes_verified",
            "supports_mr07_rgbt_fusion": "YES_PRIMARY_SINGLE_VIEW_AND_PAIR",
            "supports_mr28_mv_mm_fusion": "YES_PRIMARY_ONLY_REAL_CALIBRATED_DATASET",
            "supports_geom_loc": "yes_planar_sfp_plus_sparse_colmap",
            "supports_depth_vis": "partial_sparse_colmap_points3d",
            "supports_moving_person": "no_static_targets",
            "supports_search_cov": "partial_colmap_cameras_plus_sparse_3d",
            "key_notes": "PRIMARY ENGINE FOR BOTH MR-07 AND MR-28! Already on disk with 0 extra downloads: 3,089 non-TEST calibrated RGB+Thermal pairs, exact rigid-rig H_{th->rgb} (0.890 deg), shared COLMAP world poses, and 40 verified annotated viewpoints (192 GTs).",
        },
        {
            "dataset_num": 12,
            "dataset_id": "aos_rgb_thermal_integral_6382373",
            "official_name": "Supporting RGB and Thermal Integral Image Dataset",
            "source_url": "https://zenodo.org/records/6382373",
            "publication": "Schedl, Kurmi & Bimber (2022), Supporting RGB & Thermal Integral Dataset (links to 4024677)",
            "access_status": "public_zenodo_cc_by_4.0_local",
            "size_gb": "5.035 (Integral Images.zip 5034.55 MB)",
            "local_status": "ALREADY_LOCAL_VERIFIED_PRIMARY_INTEGRAL_FOR_MR07",
            "modalities": "Real paired 512x512 RGB Integral (SARAOS/AOS) + 512x512 Thermal Integral (SARAOS_thermal/AOS)",
            "raw_vs_integral": "Precomputed augmented integral images (fpH, rx, ry, rot, conAHE encoded in filenames)",
            "camera_calib_poses": "Derived from Zenodo 4024677 COLMAP poses (exact pose linkage via flight/site)",
            "person_annotations": "YES VERIFIED: 4,266 / 4,266 (100%) byte-identical YOLO .txt person labels across TRAIN (3,726) + VALID (540) (TEST locked!)",
            "rgb_thermal_paired": "YES_VERIFIED_4266_INTEGRAL_PAIRS_3.58PX_SHIFT",
            "multiview_calibrated": "no_pre_integrated_only",
            "supports_rgb_det": "yes_verified_integral",
            "supports_thermal_det": "yes_verified_integral",
            "supports_mv_rgb": "no_already_integrated",
            "supports_mv_thermal": "no_already_integrated",
            "supports_mr07_rgbt_fusion": "YES_PRIMARY_INTEGRAL_PAIR_BENCHMARK",
            "supports_mr28_mv_mm_fusion": "no_use_4024677_for_raw_mv",
            "supports_geom_loc": "no",
            "supports_depth_vis": "no",
            "supports_moving_person": "no",
            "supports_search_cov": "no",
            "key_notes": "PRIMARY INTEGRAL-LEVEL RGB-THERMAL BENCHMARK FOR MR-07! Already local: 4,266 TRAIN+VALID exact filename & label matched RGB+Thermal integral pairs (432-pair balanced Slice A optical factorial + O6 VALID) with 3.58 px median edge shift.",
        },
        {
            "dataset_num": 13,
            "dataset_id": "aos_nesting_figshare_11836296",
            "official_name": "Nesting Observation with AOS (Inventory Only)",
            "source_url": "https://figshare.com/articles/Data_Airborne_Optical_Sectioning_for_Nesting_Observation/11836296",
            "publication": "Bimber et al. (2020), Airborne Optical Sectioning for Nesting Observation",
            "access_status": "public_figshare_not_downloaded",
            "size_gb": "2.056 (Data.zip 1.85 GB + focalstacks.zip 209 MB)",
            "local_status": "inventory_only_excluded_from_sar",
            "modalities": "Wildlife bird-nest RGB/thermal focal stacks (non-human target domain)",
            "raw_vs_integral": "Focal stacks + field data",
            "camera_calib_poses": "Not audited (out of SAR person-detection scope)",
            "person_annotations": "None (bird nests, not humans)",
            "rgb_thermal_paired": "out_of_scope",
            "multiview_calibrated": "out_of_scope",
            "supports_rgb_det": "no",
            "supports_thermal_det": "no",
            "supports_mv_rgb": "no",
            "supports_mv_thermal": "no",
            "supports_mr07_rgbt_fusion": "no",
            "supports_mr28_mv_mm_fusion": "no",
            "supports_geom_loc": "no",
            "supports_depth_vis": "no",
            "supports_moving_person": "no",
            "supports_search_cov": "no",
            "key_notes": "Inventory only per MR-27A scope; wildlife nesting domain with no SAR person labels.",
        },
    ]


def build_geometry_depth_visibility_audit_rows() -> list[dict[str, Any]]:
    """Evaluate which MR-22 / historical metadata blockers are resolved vs still open."""

    return [
        {
            "limitation_id": "G01",
            "limitation": "Cross-modal RGB-to-Thermal camera calibration & shared world poses",
            "previous_status": "Assumed unavailable or unregistered (WiSARD W0 had 0.000 med IoU & ~0.45f sync jitter)",
            "mr27a_verified_status": "RESOLVED_ON_AOS_4024677",
            "evidence": "RAW_lowresRGB O1-O6/F8/F10 (3,089 pairs) share exact COLMAP world frame (0.0000m center offset, constant 0.890 deg rotation) + undistort.cpp identical 512x512 K_rect (fx=fy=538.95) -> depth-independent exact homography H_{th->rgb}",
            "impact_on_mr07_mr28": "Directly enables zero-parallax pixel/box alignment between RGB_rect and thermal_rect_meanAdj for MR-07 & MR-28",
        },
        {
            "limitation_id": "G02",
            "limitation": "Sparse 3D scene point clouds & ground-vs-canopy height separation",
            "previous_status": "Assumed no 3D scene geometry locally outside blocked F0 DEM",
            "mr27a_verified_status": "PARTIALLY_RESOLVED_SPARSE_COLMAP",
            "evidence": "All 8 non-TEST flights in RAW_lowresRGB contain full COLMAP points3D.txt (11.7-50.4 MB per flight) + images.txt + cameras.txt + KML GPS flight logs",
            "impact_on_mr07_mr28": "Can estimate coarse scene elevation / canopy-vs-ground Z bounds without F0 TEST; still NOT a dense LiDAR DEM",
        },
        {
            "limitation_id": "G03",
            "limitation": "Missing dense DEM & terrain geometry across 17 flights",
            "previous_status": "Blocked (only JKU-ICG F0 demo had DEM, which is protected TEST/F0)",
            "mr27a_verified_status": "STILL_OPEN_NO_DENSE_DEM",
            "evidence": "None of the 13 official AOS datasets release dense non-TEST terrain DEMs; Stereo Depth (8423145) only has 4 user-study COLMAP .ply scenes where computational stereo failed",
            "impact_on_mr07_mr28": "Keep planar Synthetic Focal Plane (SFP) projection in MR-28 (explicitly distinguished from 3D terrain projection)",
        },
        {
            "limitation_id": "G04",
            "limitation": "Missing raw-view annotations across all 3,089 frames & 3D person coordinates",
            "previous_status": "Only 40 reference viewpoints (192 GT boxes) annotated in YOLO.zip; 0 3D person coords",
            "mr27a_verified_status": "STILL_OPEN_USE_40_REF_VIEWPOINTS",
            "evidence": "Zenodo 4024677 YOLO.zip labels only reference viewpoints (40 non-TEST vps / 192 boxes); Zenodo 6382373 mirrors those exact labels onto 4,266 augmented RGB+Thermal integral pairs",
            "impact_on_mr07_mr28": "MR-28 evaluates on the exact 40 verified reference viewpoints (192 GTs) with multi-view RGB + Thermal projected into ref frame (0 fabricated labels)",
        },
        {
            "limitation_id": "G05",
            "limitation": "Missing virtual-camera metadata for precomputed Zenodo 6382373 integrals",
            "previous_status": "Filename encodes fpH/rx/ry/rot/conAHE, not full virtual extrinsics",
            "mr27a_verified_status": "STILL_OPEN_FOR_6382373_RESOLVED_FOR_RAW_RECON",
            "evidence": "Zenodo 6382373 filenames lack exact virtual M3x4, but RGB & Thermal integrals share identical virtual camera & 4,266/4,266 byte-identical labels (3.58 px shift); RAW_lowresRGB has exact M3x4 for custom rendering",
            "impact_on_mr07_mr28": "MR-07 can evaluate directly on paired 6382373 integrals AND on exact calibrated 40-vp RAW_lowresRGB single views",
        },
        {
            "limitation_id": "G06",
            "limitation": "Reciprocal visibility, stereoscopic depth & void-point estimation",
            "previous_status": "arXiv:2611.04548 had no public code/weights; MR-22 passive U_dep failed at >=75% closed canopy",
            "mr27a_verified_status": "STILL_OPEN_NO_PUBLIC_CODE_OR_WORKING_COMP_STEREO",
            "evidence": "Reciprocal Visibility (arXiv:2402.06991) has broken duplicate link in AOS Data README & no public code; Stereo Depth (8423145) confirmed computational stereo matching failed; Void Points (2611.04548) has no code/weights",
            "impact_on_mr07_mr28": "Keep search-coverage / closed-canopy blind-spot mitigation grounded in MR-22 D_geom_coverage & sparse COLMAP points3D",
        },
        {
            "limitation_id": "G07",
            "limitation": "Moving-person calibrated RGB-thermal correspondence",
            "previous_status": "IAOS (6966437) thermal-only & unannotated; Camera Arrays (5680949) RGB-only & static sets",
            "mr27a_verified_status": "STILL_OPEN_NO_REAL_MOVING_RGBT_BENCHMARK",
            "evidence": "Only Zenodo 7472380 (11.66 GB simulated swarms) includes moving targets across RGB+Thermal; no real annotated moving RGB-Thermal UAV dataset exists in the 13 official releases",
            "impact_on_mr07_mr28": "Scope MR-07 & MR-28 honestly to static/slow-target real AOS scenes (O1-O6 + F8/F10); keep moving targets in MR-20A/B track",
        },
    ]


def build_existing_dataset_overlap_rows() -> list[dict[str, Any]]:
    """Map exact overlap and genuinely new value across all 13 official AOS resources vs repo history."""

    return [
        {"dataset_id": "aos_person_classification_4024677", "already_used_in_repo": "Yes (thermal ONLY in MR-08/17/18B/18C/25/26/26B/21)", "genuinely_new_in_mr27a": "YES: Verified 3,089 calibrated RGB_rect frames + RGB_poses.json + Sony A6000 calib + exact 0.890 deg rigid rig + COLMAP points3D.txt ALREADY ON DISK!", "protected_test_overlap": "F0-F7, F9, F11 (STRICTLY LOCKED)"},
        {"dataset_id": "aos_rgb_thermal_integral_6382373", "already_used_in_repo": "Yes (SARAOS_thermal ONLY in MR-18A & MR-24)", "genuinely_new_in_mr27a": "YES: Verified 4,266 paired 512x512 RGB integral images (SARAOS/AOS) with 100% byte-identical GT labels & 3.58 px alignment ALREADY ON DISK!", "protected_test_overlap": "TEST split (F0-F7, F9, F11 STRICTLY LOCKED)"},
        {"dataset_id": "aos_image_fusion_10210035", "already_used_in_repo": "Yes (MR-08/MR-17 full reproduction)", "genuinely_new_in_mr27a": "No new data (confirmed Reciprocal Visibility link erroneously points here)", "protected_test_overlap": "None"},
        {"dataset_id": "aos_saai_7867080", "already_used_in_repo": "Yes (MR-21 complete audit & reproduction)", "genuinely_new_in_mr27a": "No new data (6 simulated RGB scenes only)", "protected_test_overlap": "None"},
        {"dataset_id": "aos_iaos_6966437", "already_used_in_repo": "Yes (MR-20A complete audit & reproduction)", "genuinely_new_in_mr27a": "No new data (thermal-only stationary sequences, 0 box GT)", "protected_test_overlap": "None"},
        {"dataset_id": "aos_camera_arrays_5680949", "already_used_in_repo": "Yes (MR-20B complete audit & reproduction)", "genuinely_new_in_mr27a": "No new data (20 RGB-only uncalibrated static sets, 0 GT)", "protected_test_overlap": "None"},
        {"dataset_id": "aos_combined_classification_5013640", "already_used_in_repo": "No (direct archive not downloaded)", "genuinely_new_in_mr27a": "Redundant: derived from the exact same 18 SARAOS flights already local in 4024677 & 6382373", "protected_test_overlap": "High (same 18 SARAOS flights)"},
        {"dataset_id": "aos_autonomous_sar_4349220", "already_used_in_repo": "No", "genuinely_new_in_mr27a": "New 1D autonomous thermal field flights & __Camera_Calibration.zip (useful reference for MR-27B UAV integration, not RGB-T)", "protected_test_overlap": "Independent field flights"},
        {"dataset_id": "aos_stereo_depth_8423145", "already_used_in_repo": "No", "genuinely_new_in_mr27a": "New human stereo depth study + 4 COLMAP .ply scenes (computational stereo failed; no detection GT)", "protected_test_overlap": "None"},
        {"dataset_id": "aos_swarms_7472380", "already_used_in_repo": "No", "genuinely_new_in_mr27a": "New 11.66 GB simulated RGB+T drone-swarm sequences (synthetic-only; not needed given real 4024677)", "protected_test_overlap": "None"},
        {"dataset_id": "aos_sim_33k", "already_used_in_repo": "Audited in MR-22 (not downloaded)", "genuinely_new_in_mr27a": "No new download (simulated Gazebo training set; training outside active scope)", "protected_test_overlap": "None"},
        {"dataset_id": "aos_reciprocal_visibility", "already_used_in_repo": "Audited in Bimber review", "genuinely_new_in_mr27a": "Verified duplicate broken Zenodo link in official AOS Data README (no separate archive)", "protected_test_overlap": "None"},
        {"dataset_id": "aos_nesting_figshare_11836296", "already_used_in_repo": "No", "genuinely_new_in_mr27a": "Inventory only (wildlife bird-nest domain; irrelevant to SAR person detection)", "protected_test_overlap": "None"},
    ]


def build_candidate_experiment_plan_rows() -> list[dict[str, Any]]:
    """Actionable, zero-retraining experimental plans for mandatory MR-07 and MR-28."""

    return [
        {
            "target_phase": "MR-07",
            "track_name": "MR-07A: Paired Single-View RGB-Thermal Fusion (Exact Rigid Rig)",
            "dataset_and_split": "Zenodo 4024677 RAW_lowresRGB + YOLO.zip TRAIN+VALID ONLY (40 ref viewpoints across O1-O6 + F8/F10, 192 GTs; 6-fold scene-disjoint LOSO; TEST locked)",
            "spatial_alignment": "Exact depth-independent rigid-rig homography H_{th->rgb} (0.0000m offset, 0.890 deg rot) warping RGB_rect -> thermal_rect frame",
            "pipelines_compared": "Single RGB, Single Thermal, Late WBF, Confidence-Weighted Fusion, Visibility/Thermal-Contrast-Aware Modality Selection, Early/Youssef-Bimber Pixel Fusion (diagnostic)",
            "models_and_symmetry": "Symmetric: YOLO11s (RGB+T), Frozen Full-MVR FCOS (RGB+T), LoRA Full-MVR FCOS (RGB+T); Heterogeneous Best-Pair: DinoUNet Pseudo 16C.7 (T) + RGB YOLO11s / RGB Frozen-LoRA MVR (no RGB DinoUNet ckpt exists)",
            "evaluation_protocol": "SAR suite (IoU25/50/75, FROC25/50 @ 0.30 & 0.425 FP/img, AP25/50/COCO AP, empty F8/F10 FP, feasibility-aware exact atomic LOSO calibration)",
            "retraining_required": "No (zero retraining; reuses verified local checkpoints)",
        },
        {
            "target_phase": "MR-07",
            "track_name": "MR-07B: Paired Integral-Image RGB-Thermal Fusion (Optical Sensitivity)",
            "dataset_and_split": "Zenodo 6382373 Integral Images TRAIN+VALID ONLY (Slice A 432 balanced optical-factorial pairs across O1-O6 + F8/F10, 2,268 GTs; 100% identical GT boxes; TEST locked)",
            "spatial_alignment": "Co-registered 512x512 RGB & Thermal integrals (verified 3.58 px median edge shift; optional sub-pixel FFT shift ablation)",
            "pipelines_compared": "RGB Integral, Thermal Integral, Late WBF, Confidence-Weighted Fusion, conAHE/defocus-conditioned Modality Selection",
            "models_and_symmetry": "Symmetric: YOLO11s (RGB+T), Frozen Full-MVR (RGB+T), LoRA Full-MVR (RGB+T); Best-Pair: DinoUNet Pseudo 16C.7 (T) + RGB YOLO11s / MVR",
            "evaluation_protocol": "Same SAR suite + scene-disjoint 6-fold LOSO + optical defocus/conAHE breakdown (reusing MR-18A Slice A thermal baselines)",
            "retraining_required": "No (zero retraining)",
        },
        {
            "target_phase": "MR-28",
            "track_name": "MR-28: Simultaneous Calibrated Multi-View + Multi-Modal Fusion (Pipelines A-F)",
            "dataset_and_split": "Zenodo 4024677 RAW_lowresRGB + YOLO.zip TRAIN+VALID ONLY (40 ref viewpoints, 192 GTs, N=16 R=5.5 calibrated RGB & Thermal source views per vp = 564 RGB + 564 Thermal frames; TEST locked)",
            "spatial_alignment": "Shared COLMAP world extrinsics (RGB_poses.json + thermal_poses.json) + exact K_rect projecting BOTH RGB and Thermal detections onto the thermal reference focal plane (d_opt, tx_opt, ty_opt)",
            "pipelines_compared": "A: Single-View RGB | B: Single-View Thermal | C: Multi-View RGB (Canonical MR-25) | D: Multi-View Thermal (Exact Canonical MR-25) | E: Single-View RGB-Thermal Fusion | F: Simultaneous Multi-View + Multi-Modal Fusion (joint cross-modal view consensus + modality-aware rescue)",
            "models_and_symmetry": "Symmetric FCOS/YOLO: YOLO11s (RGB+T), Frozen Full-MVR (RGB+T), LoRA Full-MVR (RGB+T); Best-of-Breed: DinoUNet Pseudo 16C.7 (MV Thermal) + RGB YOLO11s / Frozen MVR (MV RGB) on identical 40 vps, 192 GTs, N=16 views, atomic LOSO",
            "evaluation_protocol": "Exact MR-25 canonical settings preserved (FP32, center_scale, F_mv_consensus, scale=0.65, feasibility-aware atomic LOSO at <=0.425 & <=0.30 FP/img); strict paired scene deltas vs Exact MR-25 Thermal (0.9750 LOSO R25 / 0.9948 FROC25)",
            "retraining_required": "No (zero retraining; zero extra downloads)",
        },
    ]
