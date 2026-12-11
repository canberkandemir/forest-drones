#!/usr/bin/env python3
"""MR-18C: Camera Pose Error Reduction for Thermal Airborne Optical Sectioning.

Implements and evaluates Kurmi, Schedl & Bimber (IEEE GRSL 2021, DOI: 10.1109/LGRS.2021.3051718,
arXiv:2012.08606) with the updated Search-and-Rescue (SAR) evaluation protocol:

1. Controlled synthetic occluded light-field benchmark (D in {0.00, 0.40, 0.65, 0.80};
   zero-error control + translation-only, rotation-only, and combined 6-DoF perturbations at
   low & high magnitudes across 2 deterministic seeds) comparing:
   - A_accurate_poses
   - B_perturbed_uncorrected
   - C_translation_only (Nelder-Mead)
   - D_rotation_only (Nelder-Mead)
   - E_kurmi_3dof_exact (Kurmi et al. 2021 sequential GLV-ordered Nelder-Mead, passes=1)
   - F_full_6dof_regularized (bounded/regularized 6-DoF Nelder-Mead, passes=1)
   - Plus passes=1 vs. passes=2 leave-one-out comparison on combined_6dof_high.
2. Real TRAIN + VALID (O1–O5, O6, F8, F10; 40 calibrated viewpoints, 192 GT people;
   protected TEST F0–F7, F9, F11 strictly blocked) matched reconstruction suite reusing exact
   MR-18B GLV focal planes (d*, tx*, ty*) across 22 controlled arms isolating:
   - Single-view (R0) and fixed-pose COLMAP integral (A_fixed)
   - Fixed radius R=3.5 across N in {16, 32, 64, 96} before (U) and after (P) pose correction
   - Fixed count N=32 across aperture radius R in {2.0, 3.5, 5.5} before (U) and after (P)
   - Wide aperture (R=5.5, N=96) before (U) and after (P)
   - Kurmi 3-DoF vs. regularized 6-DoF at canonical (R=3.5, N=64)
   - Matched minmax vs. p1_p99 normalization on (R=3.5, N=64) and (R=5.5, N=96)
   - Cross-viewpoint pose-correction reuse (vp0 -> vp1..4) auditing gauge transfer.
3. Downstream evaluation across all 4 fixed thermal checkpoints (zero retraining) reporting
   standard COCO AP/AP50/AP75/AR@100 AND SAR metrics (separate AP25, independent one-to-one
   Recall/Precision/F1/FP@IoU25/50/75, FROC@IoU25 & FROC@IoU50 at 0.15/0.25/0.30/0.35/0.425
   FP/image, center localization error, pred/GT area ratio, small-person recall, empty-scene
   FP/img, recovered/lost TPs, per-scene breakdown, latency, and peak memory), keeping global
   descriptive, TRAIN->VALID/O6, and 6-fold fold-averaged LOSO strictly separated.
4. Mandatory online W&B aggregate-only tracking (abort on failure; zero raw media/weights),
   8 local visualizations, 49-sheet cumulative workbook update, and sanitized repo exports.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from PIL import Image

from forestpersons import aos_pose_correction as apc
from forestpersons import aos_visibility as av
from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    SAR_FP_BUDGETS,
    evaluate_pycocotools,
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from scripts.run_mr18b_aos_visibility_optimization import (
    EXPECTED_YOLO_ZIP_MD5,
    MODEL_SPECS,
    NON_TEST_SCENES,
    parse_yolo_txt_to_gts,
    run_dino_unet_on_images,
    run_dinov3_mvr_on_images,
    run_yolo_on_images,
    verify_digest,
)

# 22 pre-declared controlled real-data reconstruction arms
REAL_ARMS: tuple[dict[str, Any], ...] = (
    {"id": "R0_single_view", "kind": "single", "focal": "none", "R": 0.0, "N": 1, "pose": "none", "norm": "minmax", "pair_uncorr": None},
    {"id": "A_fixed_N64_R35_mm", "kind": "integral", "focal": "fixed_colmap", "R": 3.5, "N": 64, "pose": "none", "norm": "minmax", "pair_uncorr": None},
    # Fixed R=3.5 across N in {16, 32, 64, 96} (isolates view count N)
    {"id": "U_glv_N16_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 16, "pose": "none", "norm": "minmax", "pair_uncorr": None},
    {"id": "P_glv_N16_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 16, "pose": "kurmi_3dof", "norm": "minmax", "pair_uncorr": "U_glv_N16_R35_mm"},
    # Fixed N=32 across R in {2.0, 3.5, 5.5} (isolates aperture radius R)
    {"id": "U_glv_N32_R20_mm", "kind": "integral", "focal": "glv_opt", "R": 2.0, "N": 32, "pose": "none", "norm": "minmax", "pair_uncorr": None},
    {"id": "P_glv_N32_R20_mm", "kind": "integral", "focal": "glv_opt", "R": 2.0, "N": 32, "pose": "kurmi_3dof", "norm": "minmax", "pair_uncorr": "U_glv_N32_R20_mm"},
    {"id": "U_glv_N32_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 32, "pose": "none", "norm": "minmax", "pair_uncorr": None},
    {"id": "P_glv_N32_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 32, "pose": "kurmi_3dof", "norm": "minmax", "pair_uncorr": "U_glv_N32_R35_mm"},
    {"id": "U_glv_N32_R55_mm", "kind": "integral", "focal": "glv_opt", "R": 5.5, "N": 32, "pose": "none", "norm": "minmax", "pair_uncorr": None},
    {"id": "P_glv_N32_R55_mm", "kind": "integral", "focal": "glv_opt", "R": 5.5, "N": 32, "pose": "kurmi_3dof", "norm": "minmax", "pair_uncorr": "U_glv_N32_R55_mm"},
    # Canonical N=64, R=3.5 (uncorrected vs Kurmi 3-DoF vs regularized 6-DoF vs reuse)
    {"id": "U_glv_N64_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 64, "pose": "none", "norm": "minmax", "pair_uncorr": None},
    {"id": "P_glv_N64_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 64, "pose": "kurmi_3dof", "norm": "minmax", "pair_uncorr": "U_glv_N64_R35_mm"},
    {"id": "P6_glv_N64_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 64, "pose": "full_6dof", "norm": "minmax", "pair_uncorr": "U_glv_N64_R35_mm"},
    {"id": "P_reuse_N64_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 64, "pose": "reuse_vp0", "norm": "minmax", "pair_uncorr": "U_glv_N64_R35_mm"},
    # Large N=96 at R=3.5 (fixed-R) and R=5.5 (wide-aperture)
    {"id": "U_glv_N96_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 96, "pose": "none", "norm": "minmax", "pair_uncorr": None},
    {"id": "P_glv_N96_R35_mm", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 96, "pose": "kurmi_3dof", "norm": "minmax", "pair_uncorr": "U_glv_N96_R35_mm"},
    {"id": "U_glv_N96_R55_mm", "kind": "integral", "focal": "glv_opt", "R": 5.5, "N": 96, "pose": "none", "norm": "minmax", "pair_uncorr": None},
    {"id": "P_glv_N96_R55_mm", "kind": "integral", "focal": "glv_opt", "R": 5.5, "N": 96, "pose": "kurmi_3dof", "norm": "minmax", "pair_uncorr": "U_glv_N96_R55_mm"},
    # Matched p1_p99 normalization arms (reusing exact float integrals from N64_R35 and N96_R55)
    {"id": "U_glv_N64_R35_p99", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 64, "pose": "reuse_float:U_glv_N64_R35_mm", "norm": "p1_p99", "pair_uncorr": None},
    {"id": "P_glv_N64_R35_p99", "kind": "integral", "focal": "glv_opt", "R": 3.5, "N": 64, "pose": "reuse_float:P_glv_N64_R35_mm", "norm": "p1_p99", "pair_uncorr": "U_glv_N64_R35_p99"},
    {"id": "U_glv_N96_R55_p99", "kind": "integral", "focal": "glv_opt", "R": 5.5, "N": 96, "pose": "reuse_float:U_glv_N96_R55_mm", "norm": "p1_p99", "pair_uncorr": None},
    {"id": "P_glv_N96_R55_p99", "kind": "integral", "focal": "glv_opt", "R": 5.5, "N": 96, "pose": "reuse_float:P_glv_N96_R55_mm", "norm": "p1_p99", "pair_uncorr": "U_glv_N96_R55_p99"},
)

ARM_BY_ID: dict[str, dict[str, Any]] = {a["id"]: a for a in REAL_ARMS}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Part 1: Controlled Synthetic Pose Error Reduction Benchmark (Section 4)
# ---------------------------------------------------------------------------
def run_synthetic_pose_benchmark() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run controlled synthetic pose recovery benchmark across occlusion, error regimes, and seeds."""

    print("[1/5] Running controlled synthetic pose error reduction benchmark...", flush=True)
    densities = (0.00, 0.40, 0.65, 0.80)
    seeds = (20261211, 20261212)
    regimes: tuple[dict[str, Any], ...] = (
        {"id": "zero_error", "txy": 0.0, "tz": 0.0, "rxy": 0.0, "rz": 0.0},
        {"id": "trans_low", "txy": 0.14, "tz": 0.0, "rxy": 0.0, "rz": 0.0},
        {"id": "trans_high", "txy": 0.28, "tz": 0.0, "rxy": 0.0, "rz": 0.0},
        {"id": "rot_low", "txy": 0.0, "tz": 0.0, "rxy": 0.8, "rz": 1.0},
        {"id": "rot_high", "txy": 0.0, "tz": 0.0, "rxy": 1.6, "rz": 2.0},
        {"id": "combined_low", "txy": 0.14, "tz": 0.08, "rxy": 0.8, "rz": 1.0},
        {"id": "combined_high", "txy": 0.24, "tz": 0.15, "rxy": 1.4, "rz": 1.8},
    )
    methods: tuple[tuple[str, str | None, int], ...] = (
        ("A_accurate_poses", None, 0),
        ("B_perturbed_uncorrected", None, 0),
        ("C_translation_only", "translation_only", 1),
        ("D_rotation_only", "rotation_only", 1),
        ("E_kurmi_3dof_exact", "kurmi_3dof", 1),
        ("F_full_6dof_regularized", "full_6dof", 1),
    )

    rows: list[dict[str, Any]] = []
    visual_sample: dict[str, Any] = {}

    for occ_d in densities:
        for seed in seeds:
            syn = av.generate_synthetic_occluded_thermal_lightfield(
                grid_n=5,
                aperture_span=4.0,
                img_size=96,
                d_true=8.0,
                tx_true_deg=4.0,
                ty_true_deg=-3.0,
                occlusion_density=occ_d,
                seed=seed,
            )
            anchor = syn["center_idx"]
            views = list(range(len(syn["extrinsics"])))
            r_true = av.PlanarAOSRenderer(syn["images"], syn["extrinsics"], syn["intrinsics"], device="cpu")
            im_true, _, mask_true = r_true.render(
                syn["virtual_m3x4"],
                distance_d=syn["d_true"],
                tilt_x_deg=syn["tx_true_deg"],
                tilt_y_deg=syn["ty_true_deg"],
                view_indices=views,
            )
            fm_true = av.compute_focus_metrics(im_true, mask_true, n_views=len(views))

            for reg in regimes:
                pert_Ms, _ = apc.perturb_extrinsics(
                    syn["extrinsics"],
                    anchor_index=anchor,
                    trans_sigma_xy=reg["txy"],
                    trans_sigma_z=reg["tz"],
                    rot_sigma_xy_deg=reg["rxy"],
                    rot_sigma_z_deg=reg["rz"],
                    seed=seed + 100,
                )
                r_pert = av.PlanarAOSRenderer(syn["images"], pert_Ms, syn["intrinsics"], device="cpu")
                im_pert, _, _ = r_pert.render(
                    syn["virtual_m3x4"],
                    distance_d=syn["d_true"],
                    tilt_x_deg=syn["tx_true_deg"],
                    tilt_y_deg=syn["ty_true_deg"],
                    view_indices=views,
                )
                err_pert = apc.compute_batch_pose_errors(pert_Ms, syn["extrinsics"], exclude_indices=[anchor])
                fid_pert = apc.compute_reconstruction_fidelity(im_pert, im_true, mask_true)
                fm_pert = av.compute_focus_metrics(im_pert, mask_true, n_views=len(views))

                # Evaluate A..F (+ adapted passes=2 on combined_high)
                run_methods = list(methods)
                if reg["id"] == "combined_high":
                    run_methods.append(("E2_kurmi_3dof_adapted_2pass", "kurmi_3dof", 2))

                for m_label, mode_name, n_passes in run_methods:
                    if m_label == "A_accurate_poses":
                        rows.append({
                            "occlusion_density": occ_d, "seed": seed, "regime": reg["id"], "method": m_label,
                            "reproduction_type": "reference", "passes": 0,
                            "trans_err_3d": 0.0, "trans_err_xy": 0.0, "trans_err_z": 0.0, "rot_err_deg": 0.0,
                            "psnr_db": 99.0, "ssim_global": 1.0, "pearson_r": 1.0,
                            "glv": fm_true["glv"], "n_var": fm_true["n_var"], "tenengrad": fm_true["tenengrad"],
                            "views_updated": 0, "evals": 0, "opt_ms": 0.0, "glv_gain_pct": 0.0,
                            "psnr_gain_db": 0.0, "trans_err_reduction_pct": 0.0, "rot_err_reduction_pct": 0.0,
                        })
                        continue
                    if m_label == "B_perturbed_uncorrected":
                        rows.append({
                            "occlusion_density": occ_d, "seed": seed, "regime": reg["id"], "method": m_label,
                            "reproduction_type": "uncorrected", "passes": 0,
                            "trans_err_3d": err_pert["mean_trans_err_3d"],
                            "trans_err_xy": err_pert["mean_trans_err_xy"],
                            "trans_err_z": err_pert["mean_trans_err_z"],
                            "rot_err_deg": err_pert["mean_rot_err_deg"],
                            "psnr_db": fid_pert["psnr_db"], "ssim_global": fid_pert["ssim_global"],
                            "pearson_r": fid_pert["pearson_r"],
                            "glv": fm_pert["glv"], "n_var": fm_pert["n_var"], "tenengrad": fm_pert["tenengrad"],
                            "views_updated": 0, "evals": 0, "opt_ms": 0.0, "glv_gain_pct": 0.0,
                            "psnr_gain_db": 0.0, "trans_err_reduction_pct": 0.0, "rot_err_reduction_pct": 0.0,
                        })
                        continue

                    cfg = apc.PoseCorrectionConfig(
                        mode=str(mode_name),
                        solver="nelder_mead",
                        passes=n_passes,
                        opt_stride=1,
                        max_trans_xy=0.55,
                        max_trans_z=0.35,
                        max_rot_xy_deg=3.0,
                        max_rot_z_deg=3.5,
                        reg_trans=5e-4,
                        reg_rot_deg=1e-5,
                        nelder_mead_maxfev=50 if mode_name != "full_6dof" else 75,
                    )
                    res = apc.optimize_camera_poses_aos(
                        r_pert,
                        syn["virtual_m3x4"],
                        distance_d=syn["d_true"],
                        tilt_x_deg=syn["tx_true_deg"],
                        tilt_y_deg=syn["ty_true_deg"],
                        view_indices=views,
                        anchor_index=anchor,
                        config=cfg,
                    )
                    r_corr = av.PlanarAOSRenderer(syn["images"], res.corrected_extrinsics, syn["intrinsics"], device="cpu")
                    im_corr, _, _ = r_corr.render(
                        syn["virtual_m3x4"],
                        distance_d=syn["d_true"],
                        tilt_x_deg=syn["tx_true_deg"],
                        tilt_y_deg=syn["ty_true_deg"],
                        view_indices=views,
                    )
                    err_after = apc.compute_batch_pose_errors(res.corrected_extrinsics, syn["extrinsics"], exclude_indices=[anchor])
                    fid_after = apc.compute_reconstruction_fidelity(im_corr, im_true, mask_true)
                    fm_after = av.compute_focus_metrics(im_corr, mask_true, n_views=len(views))

                    t_red = (
                        100.0 * (err_pert["mean_trans_err_3d"] - err_after["mean_trans_err_3d"]) / err_pert["mean_trans_err_3d"]
                        if err_pert["mean_trans_err_3d"] > 1e-9 else 0.0
                    )
                    r_red = (
                        100.0 * (err_pert["mean_rot_err_deg"] - err_after["mean_rot_err_deg"]) / err_pert["mean_rot_err_deg"]
                        if err_pert["mean_rot_err_deg"] > 1e-9 else 0.0
                    )
                    repro_tag = "exact_kurmi_2021" if m_label == "E_kurmi_3dof_exact" else "adapted"
                    rows.append({
                        "occlusion_density": occ_d, "seed": seed, "regime": reg["id"], "method": m_label,
                        "reproduction_type": repro_tag, "passes": n_passes,
                        "trans_err_3d": round(err_after["mean_trans_err_3d"], 5),
                        "trans_err_xy": round(err_after["mean_trans_err_xy"], 5),
                        "trans_err_z": round(err_after["mean_trans_err_z"], 5),
                        "rot_err_deg": round(err_after["mean_rot_err_deg"], 4),
                        "psnr_db": round(fid_after["psnr_db"], 3),
                        "ssim_global": round(fid_after["ssim_global"], 4),
                        "pearson_r": round(fid_after["pearson_r"], 4),
                        "glv": fm_after["glv"], "n_var": fm_after["n_var"], "tenengrad": fm_after["tenengrad"],
                        "views_updated": res.n_views_updated, "evals": res.total_evaluations,
                        "opt_ms": round(res.opt_ms, 1),
                        "glv_gain_pct": round(100.0 * (fm_after["glv"] - fm_pert["glv"]) / max(fm_pert["glv"], 1e-12), 2),
                        "psnr_gain_db": round(fid_after["psnr_db"] - fid_pert["psnr_db"], 3),
                        "trans_err_reduction_pct": round(t_red, 2),
                        "rot_err_reduction_pct": round(r_red, 2),
                    })

                    if occ_d == 0.65 and seed == 20261211 and reg["id"] == "combined_high":
                        if "true" not in visual_sample:
                            visual_sample["true"] = im_true
                            visual_sample["pert"] = im_pert
                        visual_sample[m_label] = im_corr

    # Aggregate synthetic summary grouped by (occlusion_density, regime, method)
    grouped: dict[tuple[float, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["occlusion_density"], r["regime"], r["method"])].append(r)

    summary_rows: list[dict[str, Any]] = []
    for (occ_d, reg_id, m_label), grp in sorted(grouped.items()):
        summary_rows.append({
            "occlusion_density": occ_d,
            "regime": reg_id,
            "method": m_label,
            "reproduction_type": grp[0]["reproduction_type"],
            "n_seeds": len(grp),
            "mean_trans_err_3d": round(float(np.mean([g["trans_err_3d"] for g in grp])), 5),
            "mean_trans_err_xy": round(float(np.mean([g["trans_err_xy"] for g in grp])), 5),
            "mean_rot_err_deg": round(float(np.mean([g["rot_err_deg"] for g in grp])), 4),
            "mean_psnr_db": round(float(np.mean([g["psnr_db"] for g in grp])), 3),
            "mean_psnr_gain_db": round(float(np.mean([g["psnr_gain_db"] for g in grp])), 3),
            "mean_ssim": round(float(np.mean([g["ssim_global"] for g in grp])), 4),
            "mean_glv": round(float(np.mean([g["glv"] for g in grp])), 6),
            "mean_glv_gain_pct": round(float(np.mean([g["glv_gain_pct"] for g in grp])), 2),
            "mean_tenengrad": round(float(np.mean([g["tenengrad"] for g in grp])), 6),
            "mean_trans_red_pct": round(float(np.mean([g["trans_err_reduction_pct"] for g in grp])), 2),
            "mean_rot_red_pct": round(float(np.mean([g["rot_err_reduction_pct"] for g in grp])), 2),
            "mean_opt_ms": round(float(np.mean([g["opt_ms"] for g in grp])), 1),
        })
    print(f"  Synthetic benchmark complete: {len(rows)} runs -> {len(summary_rows)} aggregated conditions.", flush=True)
    return summary_rows, {"raw_runs": rows, "visual_sample": visual_sample}


# ---------------------------------------------------------------------------
# Part 2: Real TRAIN + VALID 40-Viewpoint Matched Pose-Correction Suite
# ---------------------------------------------------------------------------
def load_mr18b_focal_plane_params(mr18b_csv: Path) -> dict[str, dict[str, Any]]:
    """Load exact MR-18B GLV focal-plane parameters (d_colmap, d_opt, tx_opt, ty_opt) for all 40 viewpoints."""

    out: dict[str, dict[str, Any]] = {}
    with mr18b_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["candidate_id"] == "B_glv_opt_integral":
                av.assert_non_test_scene(r["split"], r["scene"])
                out[r["viewpoint_id"]] = {
                    "split": r["split"],
                    "scene": r["scene"],
                    "is_empty": r["is_empty"].lower() == "true",
                    "d_colmap": float(r["d_colmap"]),
                    "d_opt": float(r["d_used"]),
                    "tx_opt": float(r["tx_deg"]),
                    "ty_opt": float(r["ty_deg"]),
                }
    if len(out) != 40:
        raise RuntimeError(f"Expected 40 MR-18B viewpoints in {mr18b_csv}, got {len(out)}")
    return out


def build_real_pose_corrected_reconstructions(
    raw_root: Path,
    yolo_zip: Path,
    mr18b_csv: Path,
    output_dir: Path,
    render_device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Reconstruct all 22 controlled real-data arms across all 40 verified TRAIN+VALID viewpoints."""

    print("[2/5] Running real TRAIN+VALID 40-viewpoint pose-correction & matched reconstructions...", flush=True)
    vp_focal = load_mr18b_focal_plane_params(mr18b_csv)
    K = av.flir_rectified_intrinsics()
    img_out_root = output_dir / "reconstructed_images"
    for arm in REAL_ARMS:
        (img_out_root / arm["id"]).mkdir(parents=True, exist_ok=True)

    viewpoints: list[dict[str, Any]] = []
    recon_rows: list[dict[str, Any]] = []
    arm_pose_stats: dict[str, list[dict[str, float]]] = defaultdict(list)

    with zipfile.ZipFile(yolo_zip) as zf:
        znames = set(zf.namelist())
        for split, scene, is_empty in NON_TEST_SCENES:
            av.assert_non_test_scene(split, scene)
            sc_raw = raw_root / scene
            poses_data = json.loads((sc_raw / "poses/thermal_poses.json").read_text(encoding="utf-8"))["images"]
            imgs_list: list[np.ndarray] = []
            Ms_list: list[np.ndarray] = []
            stems: list[str] = []
            for it in poses_data:
                fn = it["imagefile"]
                p_img = sc_raw / "thermal_rect_meanAdj" / fn
                if not p_img.is_file():
                    continue
                imgs_list.append(np.asarray(Image.open(p_img), dtype=np.float32))
                Ms_list.append(np.asarray(it["M3x4"], dtype=np.float64))
                stems.append(Path(fn).stem)

            raw_stack = np.stack(imgs_list, axis=0)
            # Exact MR-18B scene-level radiometric normalization preserving cross-frame relative brightness
            lo, hi = float(np.percentile(raw_stack, 0.5)), float(np.percentile(raw_stack, 99.5))
            imgs_norm = np.clip((raw_stack - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            Ms_arr = np.stack(Ms_list, axis=0)
            stem_to_idx = {s: i for i, s in enumerate(stems)}

            # CPU renderer for fast low-dispatch sequential Nelder-Mead; render_device for 512x512 final rendering
            rend_cpu = av.PlanarAOSRenderer(imgs_norm, Ms_arr, K, device="cpu")
            rend_fast = av.PlanarAOSRenderer(imgs_norm, Ms_arr, K, device=render_device)

            sc_vp_ids = sorted(k for k, v in vp_focal.items() if v["scene"] == scene)
            vp0_corrected_N64: np.ndarray | None = None

            for vp_order, vp_id in enumerate(sc_vp_ids):
                finfo = vp_focal[vp_id]
                stem = "_".join(vp_id.split("_")[3:])
                ref_idx = stem_to_idx[stem]
                M_virt = Ms_arr[ref_idx]

                # Load exact YOLO.zip ground-truth annotations matching this reference camera
                lbl_entry = f"YOLO/data/SARAOS/img/{split}/{scene}/orig_{stem}_rot000.txt"
                if lbl_entry not in znames:
                    raise FileNotFoundError(f"Missing YOLO.zip label entry: {lbl_entry}")
                gts = parse_yolo_txt_to_gts(zf.read(lbl_entry).decode("utf-8", errors="replace"), vp_id, 512, 512)
                if not is_empty and not gts:
                    raise RuntimeError(f"Expected non-empty GT annotations for positive viewpoint {vp_id}")

                float_cache: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
                cand_metrics: dict[str, dict[str, Any]] = {}

                for arm in REAL_ARMS:
                    aid = arm["id"]
                    pose_spec = arm["pose"]

                    if pose_spec.startswith("reuse_float:"):
                        src_aid = pose_spec.split(":", 1)[1]
                        im_f, mask_f, base_meta = float_cache[src_aid]
                        render_ms = base_meta["render_ms"]
                        pose_opt_ms = base_meta["pose_opt_ms"]
                        meta_extra = dict(base_meta)
                        n_used = base_meta["realized_n"]
                    elif arm["kind"] == "single":
                        t0 = time.perf_counter()
                        im_f = imgs_norm[ref_idx]
                        mask_f = np.ones((512, 512), dtype=bool)
                        render_ms = (time.perf_counter() - t0) * 1000.0
                        pose_opt_ms = 0.0
                        n_used = 1
                        meta_extra = {
                            "realized_n": 1, "realized_max_radius": 0.0, "realized_mean_radius": 0.0,
                            "fallback_expanded": False, "d_used": 0.0, "tx_deg": 0.0, "ty_deg": 0.0,
                            "mean_delta_trans_3d": 0.0, "max_delta_trans_3d": 0.0,
                            "mean_delta_rot_deg": 0.0, "max_delta_rot_deg": 0.0,
                            "views_updated": 0, "mean_view_roi_overlap": 1.0,
                        }
                    else:
                        d_use = finfo["d_colmap"] if arm["focal"] == "fixed_colmap" else finfo["d_opt"]
                        tx_use = 0.0 if arm["focal"] == "fixed_colmap" else finfo["tx_opt"]
                        ty_use = 0.0 if arm["focal"] == "fixed_colmap" else finfo["ty_opt"]

                        idx_sel, ap_stats = apc.select_aperture_views_controlled(
                            rend_cpu.centers,
                            rend_cpu.centers[ref_idx],
                            aperture_radius=float(arm["R"]),
                            max_views=int(arm["N"]),
                            ref_index=ref_idx,
                            strict_radius=True,
                        )
                        n_used = int(ap_stats["realized_n"])

                        if pose_spec == "none":
                            t0 = time.perf_counter()
                            im_f, _, mask_f = rend_fast.render(
                                M_virt, distance_d=d_use, tilt_x_deg=tx_use, tilt_y_deg=ty_use, view_indices=idx_sel
                            )
                            render_ms = (time.perf_counter() - t0) * 1000.0
                            pose_opt_ms = 0.0
                            p_meta = {
                                "mean_delta_trans_3d": 0.0, "max_delta_trans_3d": 0.0,
                                "mean_delta_rot_deg": 0.0, "max_delta_rot_deg": 0.0,
                                "views_updated": 0, "mean_view_roi_overlap": 1.0,
                            }
                        elif pose_spec == "reuse_vp0":
                            assert vp0_corrected_N64 is not None
                            Ms_reuse = vp0_corrected_N64.copy()
                            Ms_reuse[ref_idx] = Ms_arr[ref_idx]  # Strictly freeze current viewpoint anchor!
                            rend_r = av.PlanarAOSRenderer(imgs_norm, Ms_reuse, K, device=render_device)
                            t0 = time.perf_counter()
                            im_f, _, mask_f = rend_r.render(
                                M_virt, distance_d=d_use, tilt_x_deg=tx_use, tilt_y_deg=ty_use, view_indices=idx_sel
                            )
                            render_ms = (time.perf_counter() - t0) * 1000.0
                            pose_opt_ms = 0.0
                            p_meta = {
                                "mean_delta_trans_3d": 0.0, "max_delta_trans_3d": 0.0,
                                "mean_delta_rot_deg": 0.0, "max_delta_rot_deg": 0.0,
                                "views_updated": int(sum(not np.allclose(Ms_reuse[i], Ms_arr[i]) for i in idx_sel)),
                                "mean_view_roi_overlap": 1.0,
                            }
                        else:
                            cfg = apc.PoseCorrectionConfig(
                                mode=pose_spec,
                                solver="nelder_mead",
                                passes=1,
                                opt_stride=4,
                                max_trans_xy=0.35,
                                max_trans_z=0.25,
                                max_rot_xy_deg=1.5,
                                max_rot_z_deg=2.0,
                                reg_trans=1e-4,
                                reg_rot_deg=1e-5,
                                nelder_mead_maxfev=45 if pose_spec != "full_6dof" else 70,
                            )
                            pres = apc.optimize_camera_poses_aos(
                                rend_cpu,
                                M_virt,
                                distance_d=d_use,
                                tilt_x_deg=tx_use,
                                tilt_y_deg=ty_use,
                                view_indices=idx_sel,
                                anchor_index=ref_idx,
                                config=cfg,
                                split=split,
                                scene=scene,
                            )
                            pose_opt_ms = pres.opt_ms
                            if aid == "P_glv_N64_R35_mm" and vp_order == 0:
                                vp0_corrected_N64 = pres.corrected_extrinsics.copy()
                            rend_c = av.PlanarAOSRenderer(imgs_norm, pres.corrected_extrinsics, K, device=render_device)
                            t0 = time.perf_counter()
                            im_f, _, mask_f = rend_c.render(
                                M_virt, distance_d=d_use, tilt_x_deg=tx_use, tilt_y_deg=ty_use, view_indices=idx_sel
                            )
                            render_ms = (time.perf_counter() - t0) * 1000.0
                            p_meta = {
                                "mean_delta_trans_3d": pres.mean_delta_trans_3d,
                                "max_delta_trans_3d": pres.max_delta_trans_3d,
                                "mean_delta_rot_deg": pres.mean_delta_rot_deg,
                                "max_delta_rot_deg": pres.max_delta_rot_deg,
                                "views_updated": pres.n_views_updated,
                                "mean_view_roi_overlap": pres.mean_view_roi_overlap,
                            }

                        meta_extra = {
                            "realized_n": n_used,
                            "realized_max_radius": ap_stats["realized_max_radius"],
                            "realized_mean_radius": ap_stats["realized_mean_radius"],
                            "fallback_expanded": ap_stats["fallback_expanded"],
                            "d_used": d_use, "tx_deg": tx_use, "ty_deg": ty_use,
                            **p_meta,
                        }

                    fm = av.compute_focus_metrics(im_f, mask_f, n_views=n_used, min_valid_frac=0.20)
                    u8 = av.normalize_integral_to_uint8(im_f, mask_f, mode=arm["norm"])
                    out_p = img_out_root / aid / f"{vp_id}.png"
                    Image.fromarray(u8, mode="L").save(out_p)

                    rec_meta = {
                        "path": str(out_p),
                        "render_ms": round(render_ms, 2),
                        "pose_opt_ms": round(pose_opt_ms, 2),
                        "glv": fm["glv"],
                        "n_var": fm["n_var"],
                        "tenengrad": fm["tenengrad"],
                        "laplacian_var": fm["laplacian_var"],
                        **meta_extra,
                    }
                    if not pose_spec.startswith("reuse_float:"):
                        float_cache[aid] = (im_f, mask_f, rec_meta)
                    cand_metrics[aid] = rec_meta
                    arm_pose_stats[aid].append({
                        "glv": fm["glv"], "n_var": fm["n_var"], "tenengrad": fm["tenengrad"],
                        "render_ms": render_ms, "pose_opt_ms": pose_opt_ms,
                        "mean_delta_trans_3d": float(meta_extra["mean_delta_trans_3d"]),
                        "mean_delta_rot_deg": float(meta_extra["mean_delta_rot_deg"]),
                        "realized_n": float(meta_extra["realized_n"]),
                        "realized_max_radius": float(meta_extra["realized_max_radius"]),
                    })
                    recon_rows.append({
                        "split": split, "scene": scene, "is_empty": is_empty,
                        "viewpoint_id": vp_id, "arm_id": aid,
                        "requested_R": arm["R"], "requested_N": arm["N"],
                        "pose_mode": arm["pose"], "norm": arm["norm"],
                        **{k: v for k, v in rec_meta.items() if k != "path"},
                    })

                viewpoints.append({
                    "viewpoint_id": vp_id, "split": split, "scene": scene, "is_empty": is_empty,
                    "ref_stem": stem, "gt_boxes": gts, "candidates": cand_metrics,
                })
            print(f"  Reconstructed {split}/{scene}: {len(sc_vp_ids)} viewpoints x {len(REAL_ARMS)} arms", flush=True)

    # Summarize reconstruction stats per arm
    arm_summary: dict[str, dict[str, float]] = {}
    for arm in REAL_ARMS:
        aid = arm["id"]
        vals = arm_pose_stats[aid]
        arm_summary[aid] = {
            "mean_glv": float(np.mean([v["glv"] for v in vals])),
            "mean_n_var": float(np.mean([v["n_var"] for v in vals])),
            "mean_tenengrad": float(np.mean([v["tenengrad"] for v in vals])),
            "mean_render_ms": round(float(np.mean([v["render_ms"] for v in vals])), 2),
            "mean_pose_opt_ms": round(float(np.mean([v["pose_opt_ms"] for v in vals])), 2),
            "mean_delta_trans_3d": round(float(np.mean([v["mean_delta_trans_3d"] for v in vals])), 5),
            "mean_delta_rot_deg": round(float(np.mean([v["mean_delta_rot_deg"] for v in vals])), 4),
            "mean_realized_n": round(float(np.mean([v["realized_n"] for v in vals])), 2),
            "mean_realized_max_radius": round(float(np.mean([v["realized_max_radius"] for v in vals])), 3),
        }
    return viewpoints, recon_rows, arm_summary


# ---------------------------------------------------------------------------
# Part 3: Full SAR + COCO Evaluation, TP Recovery/Loss, & Scene-Disjoint Calibration
# ---------------------------------------------------------------------------
def _small_person_recall(
    gts: list[EvaluationGroundTruth],
    preds_by_img: dict[str, list[EvaluationPrediction]],
    thr: float,
    iou_thr: float,
) -> float:
    small_gt = [g for g in gts if (g.box[2] - g.box[0]) * (g.box[3] - g.box[1]) < 32.0 * 32.0]
    if not small_gt:
        return float("nan")
    by_img: dict[str, list[EvaluationGroundTruth]] = defaultdict(list)
    for g in small_gt:
        by_img[str(g.image_id)].append(g)
    tp = 0
    for vid, sgts in by_img.items():
        ps = sorted([p for p in preds_by_img.get(vid, []) if p.confidence >= thr], key=lambda x: x.confidence, reverse=True)
        used: set[int] = set()
        for p in ps:
            bi, bj = 0.0, -1
            for j, g in enumerate(sgts):
                if j in used:
                    continue
                v = box_iou(g.box, p.box)
                if v > bi:
                    bi, bj = v, j
            if bj >= 0 and bi >= iou_thr:
                used.add(bj)
                tp += 1
    return float(tp) / float(len(small_gt))


def _matched_gt_ids(
    vps: list[dict[str, Any]],
    preds_by_img: dict[str, list[EvaluationPrediction]],
    thr: float,
    iou_thr: float,
) -> set[tuple[str, int]]:
    matched: set[tuple[str, int]] = set()
    for vp in vps:
        vid = vp["viewpoint_id"]
        gts = vp["gt_boxes"]
        ps = sorted([p for p in preds_by_img.get(vid, []) if p.confidence >= thr], key=lambda x: x.confidence, reverse=True)
        used: set[int] = set()
        for p in ps:
            bi, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j in used:
                    continue
                v = box_iou(g.box, p.box)
                if v > bi:
                    bi, bj = v, j
            if bj >= 0 and bi >= iou_thr:
                used.add(bj)
                matched.add((vid, j))
    return matched


def evaluate_model_arm(
    vps: list[dict[str, Any]],
    preds_by_key: dict[str, list[EvaluationPrediction]],
    arm_id: str,
    conf_thr: float,
    *,
    baseline_arm_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate one (model, arm) on a given viewpoint list using full COCO + SAR suite."""

    img_ids = [vp["viewpoint_id"] for vp in vps]
    gts: list[EvaluationGroundTruth] = []
    preds_all: list[EvaluationPrediction] = []
    preds_by_img: dict[str, list[EvaluationPrediction]] = {}
    empty_ids = {vp["viewpoint_id"] for vp in vps if vp["is_empty"]}

    for vp in vps:
        vid = vp["viewpoint_id"]
        gts.extend(vp["gt_boxes"])
        ps = preds_by_key.get(f"{arm_id}::{vid}", [])
        preds_by_img[vid] = ps
        preds_all.extend(ps)

    suite = evaluate_sar_detection_suite(gts, preds_all, img_ids, confidence_threshold=conf_thr, fp_budgets=SAR_FP_BUDGETS)
    coco_py = evaluate_pycocotools(gts, preds_all, img_ids)
    ap_val = float(coco_py["AP"]) if coco_py.get("available") else suite["coco_standard"]["AP"]
    ap50_val = float(coco_py["AP50"]) if coco_py.get("available") else suite["coco_standard"]["AP50"]
    ap75_val = float(coco_py["AP75"]) if coco_py.get("available") else suite["coco_standard"]["AP75"]
    ar100_val = float(coco_py["AR@100"]) if coco_py.get("available") else suite["coco_standard"]["AR@100"]

    op25 = suite["operating_by_iou"]["iou25"]
    op50 = suite["operating_by_iou"]["iou50"]
    op75 = suite["operating_by_iou"]["iou75"]
    fr25 = suite["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    fr50 = suite["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]

    empty_fps = sum(
        sum(1 for p in preds_by_img.get(vid, []) if p.confidence >= conf_thr)
        for vid in empty_ids
    )
    empty_fp_per_img = float(empty_fps) / max(len(empty_ids), 1) if empty_ids else float("nan")

    tp_rec25, tp_lost25, tp_rec50, tp_lost50 = 0, 0, 0, 0
    if baseline_arm_id is not None:
        base_by_img = {vp["viewpoint_id"]: preds_by_key.get(f"{baseline_arm_id}::{vp['viewpoint_id']}", []) for vp in vps}
        m25_cur = _matched_gt_ids(vps, preds_by_img, conf_thr, 0.25)
        m25_base = _matched_gt_ids(vps, base_by_img, conf_thr, 0.25)
        tp_rec25 = len(m25_cur - m25_base)
        tp_lost25 = len(m25_base - m25_cur)
        m50_cur = _matched_gt_ids(vps, preds_by_img, conf_thr, 0.50)
        m50_base = _matched_gt_ids(vps, base_by_img, conf_thr, 0.50)
        tp_rec50 = len(m50_cur - m50_base)
        tp_lost50 = len(m50_base - m50_cur)

    return {
        "AP": round(ap_val, 5),
        "AP25": round(float(suite["ap_by_iou"]["AP25"]), 5),
        "AP50": round(ap50_val, 5),
        "AP75": round(ap75_val, 5),
        "AR@100": round(ar100_val, 5),
        "R25": round(op25["recall"], 5),
        "P25": round(op25["precision"], 5),
        "F1_25": round(op25["f1"], 5),
        "FP25_img": round(op25["fp_per_image"], 4),
        "R50": round(op50["recall"], 5),
        "P50": round(op50["precision"], 5),
        "F1_50": round(op50["f1"], 5),
        "FP50_img": round(op50["fp_per_image"], 4),
        "R75": round(op75["recall"], 5),
        "FP75_img": round(op75["fp_per_image"], 4),
        "FROC25_015": round(fr25["0.15"], 5),
        "FROC25_025": round(fr25["0.25"], 5),
        "FROC25_030": round(fr25["0.3"], 5),
        "FROC25_035": round(fr25["0.35"], 5),
        "FROC25_0425": round(fr25["0.425"], 5),
        "FROC50_015": round(fr50["0.15"], 5),
        "FROC50_025": round(fr50["0.25"], 5),
        "FROC50_030": round(fr50["0.3"], 5),
        "FROC50_035": round(fr50["0.35"], 5),
        "FROC50_0425": round(fr50["0.425"], 5),
        "center_err25_px_med": round(op25["center_error_px_median"], 3) if not math.isnan(op25["center_error_px_median"]) else None,
        "center_err50_px_med": round(op50["center_error_px_median"], 3) if not math.isnan(op50["center_error_px_median"]) else None,
        "area_ratio25_med": round(op25["pred_to_gt_area_ratio_median"], 3) if not math.isnan(op25["pred_to_gt_area_ratio_median"]) else None,
        "area_ratio50_med": round(op50["pred_to_gt_area_ratio_median"], 3) if not math.isnan(op50["pred_to_gt_area_ratio_median"]) else None,
        "small_R25": (lambda v: None if math.isnan(v) else round(v, 5))(_small_person_recall(gts, preds_by_img, conf_thr, 0.25)),
        "small_R50": (lambda v: None if math.isnan(v) else round(v, 5))(_small_person_recall(gts, preds_by_img, conf_thr, 0.50)),
        "empty_FP_img": round(empty_fp_per_img, 4) if not math.isnan(empty_fp_per_img) else None,
        "tp_rec25": tp_rec25, "tp_lost25": tp_lost25,
        "tp_rec50": tp_rec50, "tp_lost50": tp_lost50,
    }


def load_cached_real_reconstructions(
    yolo_zip: Path,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Load previously generated 40-viewpoint x 22-arm reconstructions and verified YOLO.zip GTs."""

    recon_csv = out_dir / "real_pose_correction_per_viewpoint.csv"
    img_root = out_dir / "reconstructed_images"
    if not recon_csv.is_file():
        raise FileNotFoundError(f"Missing cached reconstruction CSV: {recon_csv}")

    recon_rows: list[dict[str, Any]] = []
    by_vp: dict[str, dict[str, Any]] = {}
    arm_pose_stats: dict[str, list[dict[str, float]]] = defaultdict(list)

    with recon_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            av.assert_non_test_scene(r["split"], r["scene"])
            vp_id = r["viewpoint_id"]
            aid = r["arm_id"]
            img_p = img_root / aid / f"{vp_id}.png"
            if not img_p.is_file():
                raise FileNotFoundError(f"Missing cached reconstructed PNG: {img_p}")
            row_parsed = {
                **r,
                "is_empty": r["is_empty"].lower() == "true",
                "requested_R": float(r["requested_R"]),
                "requested_N": int(r["requested_N"]),
                "render_ms": float(r["render_ms"]),
                "pose_opt_ms": float(r["pose_opt_ms"]),
                "glv": float(r["glv"]),
                "n_var": float(r["n_var"]),
                "tenengrad": float(r["tenengrad"]),
                "laplacian_var": float(r["laplacian_var"]),
                "realized_n": int(float(r["realized_n"])),
                "realized_max_radius": float(r["realized_max_radius"]),
                "realized_mean_radius": float(r["realized_mean_radius"]),
                "mean_delta_trans_3d": float(r["mean_delta_trans_3d"]),
                "max_delta_trans_3d": float(r["max_delta_trans_3d"]),
                "mean_delta_rot_deg": float(r["mean_delta_rot_deg"]),
                "max_delta_rot_deg": float(r["max_delta_rot_deg"]),
                "views_updated": int(float(r["views_updated"])),
                "mean_view_roi_overlap": float(r["mean_view_roi_overlap"]),
            }
            recon_rows.append(row_parsed)
            if vp_id not in by_vp:
                by_vp[vp_id] = {
                    "viewpoint_id": vp_id,
                    "split": r["split"],
                    "scene": r["scene"],
                    "is_empty": row_parsed["is_empty"],
                    "ref_stem": "_".join(vp_id.split("_")[3:]),
                    "gt_boxes": [],
                    "candidates": {},
                }
            by_vp[vp_id]["candidates"][aid] = {**row_parsed, "path": str(img_p)}
            arm_pose_stats[aid].append(row_parsed)

    with zipfile.ZipFile(yolo_zip) as zf:
        znames = set(zf.namelist())
        total_gt = 0
        for vp in by_vp.values():
            lbl_entry = f"YOLO/data/SARAOS/img/{vp['split']}/{vp['scene']}/orig_{vp['ref_stem']}_rot000.txt"
            if lbl_entry not in znames:
                raise FileNotFoundError(f"Missing YOLO.zip label entry: {lbl_entry}")
            gts = parse_yolo_txt_to_gts(zf.read(lbl_entry).decode("utf-8", errors="replace"), vp["viewpoint_id"], 512, 512)
            if not vp["is_empty"] and not gts:
                raise RuntimeError(f"Expected non-empty GT annotations for {vp['viewpoint_id']}")
            vp["gt_boxes"] = gts
            total_gt += len(gts)

    if len(by_vp) != 40 or total_gt != 192:
        raise RuntimeError(f"Expected 40 viewpoints and 192 GT people, got {len(by_vp)} viewpoints and {total_gt} GTs")

    arm_summary: dict[str, dict[str, float]] = {}
    for arm in REAL_ARMS:
        aid = arm["id"]
        vals = arm_pose_stats[aid]
        arm_summary[aid] = {
            "mean_glv": float(np.mean([v["glv"] for v in vals])),
            "mean_n_var": float(np.mean([v["n_var"] for v in vals])),
            "mean_tenengrad": float(np.mean([v["tenengrad"] for v in vals])),
            "mean_render_ms": round(float(np.mean([v["render_ms"] for v in vals])), 2),
            "mean_pose_opt_ms": round(float(np.mean([v["pose_opt_ms"] for v in vals])), 2),
            "mean_delta_trans_3d": round(float(np.mean([v["mean_delta_trans_3d"] for v in vals])), 5),
            "mean_delta_rot_deg": round(float(np.mean([v["mean_delta_rot_deg"] for v in vals])), 4),
            "mean_realized_n": round(float(np.mean([v["realized_n"] for v in vals])), 2),
            "mean_realized_max_radius": round(float(np.mean([v["realized_max_radius"] for v in vals])), 3),
        }
    return list(by_vp.values()), recon_rows, arm_summary


def calibrate_sar_arm_and_threshold(
    cal_vps: list[dict[str, Any]],
    preds_by_key: dict[str, list[EvaluationPrediction]],
    candidate_arm_ids: list[str],
    *,
    fp_budget: float = 0.425,
    target_iou: float = 0.50,
) -> tuple[str, float]:
    """Fast scene-disjoint calibration selecting (arm_id, confidence_threshold) maximizing SAR Recall <= fp_budget."""

    thr_grid = [round(float(x), 3) for x in np.linspace(0.02, 0.99, 50)]
    n_imgs = max(len(cal_vps), 1)
    total_gt = sum(len(vp["gt_boxes"]) for vp in cal_vps)
    best_key = (-1.0, -1.0)
    best_pair = (candidate_arm_ids[0], 0.50)
    feasible_found = False

    for aid in candidate_arm_ids:
        # Pre-sort predictions once per image for this arm
        sorted_by_vp = [
            (vp["gt_boxes"], sorted(preds_by_key.get(f"{aid}::{vp['viewpoint_id']}", []), key=lambda p: p.confidence, reverse=True))
            for vp in cal_vps
        ]
        for thr in thr_grid:
            tp, fp = 0, 0
            for gts, ps in sorted_by_vp:
                used: set[int] = set()
                for p in ps:
                    if p.confidence < thr:
                        break
                    bi, bj = 0.0, -1
                    for j, g in enumerate(gts):
                        if j in used:
                            continue
                        v = box_iou(g.box, p.box)
                        if v > bi:
                            bi, bj = v, j
                    if bj >= 0 and bi >= target_iou:
                        used.add(bj)
                        tp += 1
                    else:
                        fp += 1
            fp_img = fp / float(n_imgs)
            rec = tp / float(max(total_gt, 1))
            if fp_img <= fp_budget + 1e-9:
                key = (rec, -fp_img)
                if not feasible_found or key > best_key:
                    feasible_found = True
                    best_key = key
                    best_pair = (aid, thr)
            elif not feasible_found:
                key = (-fp_img, rec)
                if key > best_key:
                    best_key = key
                    best_pair = (aid, thr)
    return best_pair


# ---------------------------------------------------------------------------
# Part 4: Visualizations (8 Local Figures) & 49-Sheet Workbook Update
# ---------------------------------------------------------------------------
def generate_visualizations(
    vis_dir: Path,
    syn_summary: list[dict[str, Any]],
    syn_visual: dict[str, Any],
    arm_summary: dict[str, dict[str, float]],
    overall_rows: list[dict[str, Any]],
    per_scene_rows: list[dict[str, Any]],
    viewpoints: list[dict[str, Any]],
    all_preds: dict[str, dict[str, list[EvaluationPrediction]]],
    runtime_by_model: dict[str, dict[str, Any]],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Synthetic pose recovery across occlusion densities (combined_high)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    dens = [0.0, 0.40, 0.65, 0.80]
    plot_methods = [
        ("B_perturbed_uncorrected", "Uncorrected", "gray", "--"),
        ("C_translation_only", "Trans-only", "#1f77b4", "-"),
        ("D_rotation_only", "Rot-only", "#ff7f0e", "-"),
        ("E_kurmi_3dof_exact", "Kurmi 3-DoF (Exact)", "#2ca02c", "-"),
        ("F_full_6dof_regularized", "Reg. 6-DoF", "#d62728", "-"),
        ("E2_kurmi_3dof_adapted_2pass", "Kurmi 3-DoF (2-pass)", "#9467bd", "-."),
    ]
    for m_id, label, col, ls in plot_methods:
        sub = {r["occlusion_density"]: r for r in syn_summary if r["regime"] == "combined_high" and r["method"] == m_id}
        if not sub:
            continue
        axes[0].plot(dens, [sub[d]["mean_psnr_db"] for d in dens], marker="o", label=label, color=col, linestyle=ls)
        axes[1].plot(dens, [sub[d]["mean_trans_err_3d"] for d in dens], marker="o", label=label, color=col, linestyle=ls)
        axes[2].plot(dens, [sub[d]["mean_rot_err_deg"] for d in dens], marker="o", label=label, color=col, linestyle=ls)
    axes[0].set_title("Synthetic Combined-High: PSNR (dB)"); axes[0].set_xlabel("Occlusion Density D"); axes[0].set_ylabel("PSNR (dB)")
    axes[1].set_title("3D Translation Error (world units)"); axes[1].set_xlabel("Occlusion Density D"); axes[1].set_ylabel("Mean ||ΔC||")
    axes[2].set_title("SO(3) Rotation Error (deg)"); axes[2].set_xlabel("Occlusion Density D"); axes[2].set_ylabel("Mean Geodesic Error (deg)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    p1 = vis_dir / "01_synthetic_pose_recovery.png"
    plt.savefig(p1, dpi=150); plt.close(fig); saved.append(str(p1))

    # 2. Real pose correction magnitudes & GLV/Tenengrad gain by arm
    p_arms = ["P_glv_N16_R35_mm", "P_glv_N32_R20_mm", "P_glv_N32_R35_mm", "P_glv_N32_R55_mm", "P_glv_N64_R35_mm", "P6_glv_N64_R35_mm", "P_glv_N96_R35_mm", "P_glv_N96_R55_mm"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    x = np.arange(len(p_arms))
    short_lbl = [a.replace("_glv_", "\n").replace("_mm", "") for a in p_arms]
    glv_pcts = [
        100.0 * (arm_summary[a]["mean_glv"] - arm_summary[ARM_BY_ID[a]["pair_uncorr"]]["mean_glv"]) / max(arm_summary[ARM_BY_ID[a]["pair_uncorr"]]["mean_glv"], 1e-12)
        for a in p_arms
    ]
    ten_pcts = [
        100.0 * (arm_summary[a]["mean_tenengrad"] - arm_summary[ARM_BY_ID[a]["pair_uncorr"]]["mean_tenengrad"]) / max(arm_summary[ARM_BY_ID[a]["pair_uncorr"]]["mean_tenengrad"], 1e-12)
        for a in p_arms
    ]
    axes[0].bar(x - 0.18, glv_pcts, width=0.35, label="GLV Δ%", color="#2ca02c")
    axes[0].bar(x + 0.18, ten_pcts, width=0.35, label="Tenengrad Δ%", color="#1f77b4")
    axes[0].set_title("Optical Focus Gain vs. Uncorrected"); axes[0].set_xticks(x); axes[0].set_xticklabels(short_lbl, fontsize=7); axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(x, [arm_summary[a]["mean_delta_trans_3d"] for a in p_arms], color="#ff7f0e")
    axes[1].set_title("Mean Translation Correction (COLMAP units)"); axes[1].set_xticks(x); axes[1].set_xticklabels(short_lbl, fontsize=7); axes[1].grid(axis="y", alpha=0.3)
    axes[2].bar(x, [arm_summary[a]["mean_delta_rot_deg"] for a in p_arms], color="#9467bd")
    axes[2].set_title("Mean Rotation Correction (deg)"); axes[2].set_xticks(x); axes[2].set_xticklabels(short_lbl, fontsize=7); axes[2].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p2 = vis_dir / "02_real_pose_correction_magnitudes.png"
    plt.savefig(p2, dpi=150); plt.close(fig); saved.append(str(p2))

    # 3. Visual before/after reconstructions + LoRA & DinoUNet detections (O1 vp0 & O6 vp0)
    sample_vps = [vp for vp in viewpoints if vp["scene"] in {"O1", "O6"}][::5][:2]
    if sample_vps:
        fig, axes = plt.subplots(len(sample_vps), 3, figsize=(13, 4.4 * len(sample_vps)))
        if len(sample_vps) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_i, vp in enumerate(sample_vps):
            vid = vp["viewpoint_id"]
            for c_i, (aid, title) in enumerate([
                ("R0_single_view", "Single View (R0)"),
                ("U_glv_N64_R35_mm", "GLV Uncorrected (N=64, R=3.5)"),
                ("P_glv_N64_R35_mm", "Pose-Corrected (N=64, R=3.5)"),
            ]):
                ax = axes[r_i, c_i]
                im = np.asarray(Image.open(vp["candidates"][aid]["path"]))
                ax.imshow(im, cmap="inferno")
                for g in vp["gt_boxes"]:
                    x1, y1, x2, y2 = g.box
                    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, edgecolor="lime", facecolor="none"))
                for p in all_preds["thermal_lora_full_mvr"].get(f"{aid}::{vid}", []):
                    if p.confidence >= 0.58:
                        x1, y1, x2, y2 = p.box
                        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.4, edgecolor="cyan", linestyle="--", facecolor="none"))
                ax.set_title(f"{vp['scene']} — {title}", fontsize=9)
                ax.axis("off")
        plt.suptitle("Green = GT, Cyan Dashed = Thermal LoRA Full-MVR (thr=0.58)", fontsize=10)
        plt.tight_layout()
        p3 = vis_dir / "03_before_after_reconstructions_and_detections.png"
        plt.savefig(p3, dpi=150); plt.close(fig); saved.append(str(p3))

    # 4. Controlled View Count N (R=3.5) and Aperture Radius R (N=32) vs Recall@IoU50 & FROC50@0.425
    by_ma = {(r["model"], r["arm_id"]): r for r in overall_rows}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ns = [16, 32, 64, 96]
    rs = [2.0, 3.5, 5.5]
    for m_name, col in [("thermal_frozen_full_mvr", "#1f77b4"), ("thermal_lora_full_mvr", "#2ca02c"), ("dino_unet_pseudo_mask_p16c7", "#d62728")]:
        short_m = m_name.replace("thermal_", "").replace("_pseudo_mask_p16c7", "")
        axes[0, 0].plot(ns, [by_ma[(m_name, f"U_glv_N{n}_R35_mm")]["FROC50_0425"] for n in ns], "--o", color=col, alpha=0.55, label=f"{short_m} Uncorr")
        axes[0, 0].plot(ns, [by_ma[(m_name, f"P_glv_N{n}_R35_mm")]["FROC50_0425"] for n in ns], "-s", color=col, label=f"{short_m} PoseCorr")
        axes[0, 1].plot(ns, [by_ma[(m_name, f"U_glv_N{n}_R35_mm")]["R50"] for n in ns], "--o", color=col, alpha=0.55)
        axes[0, 1].plot(ns, [by_ma[(m_name, f"P_glv_N{n}_R35_mm")]["R50"] for n in ns], "-s", color=col)
        axes[1, 0].plot(rs, [by_ma[(m_name, f"U_glv_N32_R{int(r*10)}_mm")]["FROC50_0425"] for r in rs], "--o", color=col, alpha=0.55)
        axes[1, 0].plot(rs, [by_ma[(m_name, f"P_glv_N32_R{int(r*10)}_mm")]["FROC50_0425"] for r in rs], "-s", color=col)
        axes[1, 1].plot(rs, [by_ma[(m_name, f"U_glv_N32_R{int(r*10)}_mm")]["FP50_img"] for r in rs], "--o", color=col, alpha=0.55)
        axes[1, 1].plot(rs, [by_ma[(m_name, f"P_glv_N32_R{int(r*10)}_mm")]["FP50_img"] for r in rs], "-s", color=col)
    axes[0, 0].set_title("Fixed R=3.5: FROC@IoU50 (0.425 FP/img) vs N"); axes[0, 0].set_xlabel("View Count N"); axes[0, 0].legend(fontsize=7)
    axes[0, 1].set_title("Fixed R=3.5: Source-Locked Recall@IoU50 vs N"); axes[0, 1].set_xlabel("View Count N")
    axes[1, 0].set_title("Fixed N=32: FROC@IoU50 (0.425 FP/img) vs Radius R"); axes[1, 0].set_xlabel("Aperture Radius R")
    axes[1, 1].set_title("Fixed N=32: Source-Locked FP/img@IoU50 vs Radius R"); axes[1, 1].set_xlabel("Aperture Radius R")
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    plt.tight_layout()
    p4 = vis_dir / "04_aperture_and_viewcount_vs_recall_fp.png"
    plt.savefig(p4, dpi=150); plt.close(fig); saved.append(str(p4))

    # 5. AP25 vs AP50 vs AP75 comparison on key arms
    key_arms = ["R0_single_view", "A_fixed_N64_R35_mm", "U_glv_N64_R35_mm", "P_glv_N64_R35_mm", "U_glv_N96_R55_mm", "P_glv_N96_R55_mm", "P_glv_N64_R35_p99"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, m_name in zip(axes.ravel(), MODEL_SPECS.keys()):
        xk = np.arange(len(key_arms))
        ax.bar(xk - 0.25, [by_ma[(m_name, a)]["AP25"] for a in key_arms], width=0.25, label="AP25 (SAR)", color="#2ca02c")
        ax.bar(xk, [by_ma[(m_name, a)]["AP50"] for a in key_arms], width=0.25, label="AP50", color="#1f77b4")
        ax.bar(xk + 0.25, [by_ma[(m_name, a)]["AP75"] for a in key_arms], width=0.25, label="AP75", color="#d62728")
        ax.set_title(m_name); ax.set_xticks(xk); ax.set_xticklabels([a.replace("_glv_", "\n") for a in key_arms], fontsize=7)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p5 = vis_dir / "05_ap25_vs_ap50_vs_ap75.png"
    plt.savefig(p5, dpi=150); plt.close(fig); saved.append(str(p5))

    # 6. FROC@IoU25 and FROC@IoU50 across FP budgets (0.15..0.425) for LoRA & DinoUNet
    budgets_x = [0.15, 0.25, 0.30, 0.35, 0.425]
    b_keys_25 = ["FROC25_015", "FROC25_025", "FROC25_030", "FROC25_035", "FROC25_0425"]
    b_keys_50 = ["FROC50_015", "FROC50_025", "FROC50_030", "FROC50_035", "FROC50_0425"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    compare_arms = [
        ("R0_single_view", "R0 Single", "black", ":"),
        ("U_glv_N64_R35_mm", "Uncorr N64 R3.5", "#1f77b4", "--"),
        ("P_glv_N64_R35_mm", "PoseCorr N64 R3.5", "#1f77b4", "-"),
        ("U_glv_N96_R55_mm", "Uncorr N96 R5.5", "#d62728", "--"),
        ("P_glv_N96_R55_mm", "PoseCorr N96 R5.5", "#d62728", "-"),
        ("P_glv_N64_R35_p99", "PoseCorr N64 p99", "#2ca02c", "-"),
    ]
    for row_i, m_name in enumerate(["thermal_lora_full_mvr", "dino_unet_pseudo_mask_p16c7"]):
        for aid, lbl, col, ls in compare_arms:
            r = by_ma[(m_name, aid)]
            axes[row_i, 0].plot(budgets_x, [r[k] for k in b_keys_25], marker="o", color=col, linestyle=ls, label=lbl)
            axes[row_i, 1].plot(budgets_x, [r[k] for k in b_keys_50], marker="o", color=col, linestyle=ls, label=lbl)
        axes[row_i, 0].set_title(f"{m_name}: FROC @ IoU25"); axes[row_i, 0].set_xlabel("FP / image"); axes[row_i, 0].set_ylabel("Recall@IoU25")
        axes[row_i, 1].set_title(f"{m_name}: FROC @ IoU50"); axes[row_i, 1].set_xlabel("FP / image"); axes[row_i, 1].set_ylabel("Recall@IoU50")
    axes[0, 0].legend(fontsize=7)
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    plt.tight_layout()
    p6 = vis_dir / "06_froc_iou25_and_iou50.png"
    plt.savefig(p6, dpi=150); plt.close(fig); saved.append(str(p6))

    # 7. Performance vs computational cost (total wall latency ms/viewpoint)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for m_name, marker in [("thermal_frozen_full_mvr", "o"), ("thermal_lora_full_mvr", "s"), ("dino_unet_pseudo_mask_p16c7", "^")]:
        det_ms = runtime_by_model[m_name]["ms_per_image"]
        xs, ys, lbls = [], [], []
        for aid in ["R0_single_view", "U_glv_N32_R35_mm", "P_glv_N32_R35_mm", "U_glv_N64_R35_mm", "P_glv_N64_R35_mm", "P_reuse_N64_R35_mm", "P_glv_N96_R55_mm", "P_glv_N64_R35_p99"]:
            tot_ms = arm_summary[aid]["mean_render_ms"] + arm_summary[aid]["mean_pose_opt_ms"] + det_ms
            xs.append(tot_ms)
            ys.append(by_ma[(m_name, aid)]["FROC25_0425"])
            lbls.append(aid.replace("_glv_", "_").replace("_mm", ""))
        ax.scatter(xs, ys, marker=marker, s=65, label=m_name)
        for xi, yi, li in zip(xs, ys, lbls):
            if m_name == "thermal_lora_full_mvr":
                ax.annotate(li, (xi, yi), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Total Latency per Viewpoint (ms, log scale: render + pose_opt + detector)")
    ax.set_ylabel("FROC Recall @ IoU25 (0.425 FP/img)")
    ax.set_title("SAR Detection Performance vs. Total Computational Cost")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout()
    p7 = vis_dir / "07_performance_vs_compute_cost.png"
    plt.savefig(p7, dpi=150); plt.close(fig); saved.append(str(p7))

    # 8. Normalization interaction: minmax vs p1_p99 before & after pose correction
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    models_list = list(MODEL_SPECS.keys())
    xm = np.arange(len(models_list))
    short_models = [m.replace("thermal_", "").replace("_pseudo_mask_p16c7", "") for m in models_list]
    for ax, prefix, title in [
        (axes[0], "N64_R35", "Canonical (N=64, R=3.5): FROC@IoU25 (0.425 FP)"),
        (axes[1], "N96_R55", "Wide Aperture (N=96, R=5.5): FROC@IoU25 (0.425 FP)"),
    ]:
        ax.bar(xm - 0.30, [by_ma[(m, f"U_glv_{prefix}_mm")]["FROC25_0425"] for m in models_list], width=0.20, label="Uncorr minmax", color="#9ecae1")
        ax.bar(xm - 0.10, [by_ma[(m, f"P_glv_{prefix}_mm")]["FROC25_0425"] for m in models_list], width=0.20, label="PoseCorr minmax", color="#3182bd")
        ax.bar(xm + 0.10, [by_ma[(m, f"U_glv_{prefix}_p99")]["FROC25_0425"] for m in models_list], width=0.20, label="Uncorr p1_p99", color="#a1d99b")
        ax.bar(xm + 0.30, [by_ma[(m, f"P_glv_{prefix}_p99")]["FROC25_0425"] for m in models_list], width=0.20, label="PoseCorr p1_p99", color="#31a354")
        ax.set_title(title); ax.set_xticks(xm); ax.set_xticklabels(short_models, fontsize=8); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p8 = vis_dir / "08_normalization_interaction_minmax_vs_p99.png"
    plt.savefig(p8, dpi=150); plt.close(fig); saved.append(str(p8))

    return saved


def update_cumulative_workbook(
    source_wb: Path,
    dest_wb: Path,
    syn_summary: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
    loso_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    wb = load_workbook(source_wb)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")

    def _write_sheet(name: str, rows: list[dict[str, Any]]) -> None:
        if name in wb.sheetnames:
            del wb[name]
        ws = wb.create_sheet(title=name)
        if not rows:
            return
        cols = list(rows[0].keys())
        ws.append(cols)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
        for r in rows:
            ws.append([r.get(c) for c in cols])

    _write_sheet("MR18C PoseCorr_SynReal", syn_summary)
    _write_sheet("MR18C SAR_Det_LOSO", loso_rows + overall_rows)
    dest_wb.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dest_wb)
    return {"workbook_path": str(dest_wb), "sheet_count": len(wb.sheetnames), "added_sheets": ["MR18C PoseCorr_SynReal", "MR18C SAR_Det_LOSO"]}


# ---------------------------------------------------------------------------
# Main CLI & Online W&B Tracking
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MR-18C: Camera Pose Error Reduction for Thermal AOS")
    paths = ProjectPaths.from_environment()
    p.add_argument("--raw-root", type=Path, default=paths.data / "aos/raw_lowres/RAW_lowresRGB")
    p.add_argument("--yolo-zip", type=Path, default=paths.data / "aos/downloads/YOLO.zip")
    p.add_argument("--mr18b-csv", type=Path, default=paths.outputs / "mr18b_aos_visibility_optimization/real_optimization_per_viewpoint.csv")
    p.add_argument("--outputs-root", type=Path, default=paths.outputs)
    p.add_argument("--output-dir", type=Path, default=paths.outputs / "mr18c_aos_pose_correction")
    p.add_argument("--yolo-python", type=Path, default=Path(sys.executable))
    p.add_argument("--source-workbook", type=Path, default=paths.outputs / "mr18b_aos_visibility_optimization/LogXY_Benchmark_20261211_mr18b.xlsx")
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--export-repo-dir", type=Path, default=Path("docs/benchmarks"))
    p.add_argument("--reuse-cached-reconstructions", action="store_true", help="Reuse verified cached synthetic CSV and 880 reconstructed PNGs in --output-dir")
    add_wandb_arguments(p)
    return p


def main() -> int:
    args = build_parser().parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    print(f"MR-18C starting on device={device} | output_dir={out_dir}", flush=True)

    # 0. Verify archive MD5 and all 4 detector checkpoint SHA-256 hashes
    zip_md5 = verify_digest(args.yolo_zip, EXPECTED_YOLO_ZIP_MD5, "md5", "YOLO.zip")
    ckpt_info: dict[str, dict[str, Any]] = {}
    for m_name, spec in MODEL_SPECS.items():
        p_ck = args.outputs_root / spec["relative_output_path"]
        sha = verify_digest(p_ck, spec["expected_sha256"], "sha256", m_name)
        ckpt_info[m_name] = {**spec, "resolved_path": str(p_ck), "sha256": sha}
    print(f"  Verified YOLO.zip MD5 & {len(ckpt_info)} thermal checkpoints.", flush=True)

    # Mandatory online W&B initialization BEFORE actual research execution (abort on failure)
    tracking = wandb_config_from_args(args)
    if tracking.mode != "online":
        raise RuntimeError(f"MR-18C requires mandatory online W&B tracking; got mode={tracking.mode!r}")

    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "mr18c_aos_pose_correction",
            group=tracking.group or "mr18c_aos_pose_correction",
            tags=(*tracking.tags, "mr-18c", "aos", "pose-error-reduction", "kurmi-2021", "sar-metrics", "thermal"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="mr18c_aos_pose_correction",
        ),
        config={
            "phase": "MR-18 Stage 18C",
            "date": "2026-12-11",
            "device": str(device),
            "n_real_arms": len(REAL_ARMS),
            "test_split_locked": True,
            "f0_excluded_as_protected_test": True,
            "yolo_zip_md5": zip_md5,
            "checkpoints": {k: v["sha256"] for k, v in ckpt_info.items()},
            "sar_fp_budgets": list(SAR_FP_BUDGETS),
            "zero_retraining": True,
        },
        job_type="eval",
    )

    try:
        # 1. Controlled synthetic pose error reduction benchmark
        syn_csv = out_dir / "synthetic_pose_recovery_summary.csv"
        if args.reuse_cached_reconstructions and syn_csv.is_file():
            print("[1/5] Reusing verified cached synthetic benchmark CSV...", flush=True)
            with syn_csv.open(encoding="utf-8") as f:
                syn_summary = []
                for r in csv.DictReader(f):
                    syn_summary.append({
                        k: (float(v) if k not in {"regime", "method", "reproduction_type", "n_seeds"} else (int(v) if k == "n_seeds" else v))
                        for k, v in r.items()
                    })
            syn_extra: dict[str, Any] = {"visual_sample": {}}
        else:
            syn_summary, syn_extra = run_synthetic_pose_benchmark()
            write_csv(syn_csv, syn_summary)
            write_csv(out_dir / "synthetic_pose_recovery_raw.csv", syn_extra["raw_runs"])

        # 2. Real TRAIN+VALID 40-viewpoint matched pose-correction & reconstructions
        if args.reuse_cached_reconstructions and (out_dir / "real_pose_correction_per_viewpoint.csv").is_file():
            print("[2/5] Reusing verified cached 40-viewpoint x 22-arm reconstructions + verified YOLO.zip GTs...", flush=True)
            viewpoints, recon_rows, arm_summary = load_cached_real_reconstructions(args.yolo_zip, out_dir)
        else:
            viewpoints, recon_rows, arm_summary = build_real_pose_corrected_reconstructions(
                args.raw_root, args.yolo_zip, args.mr18b_csv, out_dir, device
            )
            write_csv(out_dir / "real_pose_correction_per_viewpoint.csv", recon_rows)
        total_gt_check = sum(len(vp["gt_boxes"]) for vp in viewpoints)
        print(f"  Verified {len(viewpoints)} non-TEST viewpoints and {total_gt_check} GT person annotations.", flush=True)
        if total_gt_check != 192:
            raise RuntimeError(f"Expected 192 GT annotations across 40 viewpoints, got {total_gt_check}")

        # 3. Run all 4 fixed thermal detectors across all 22 arms x 40 viewpoints = 880 images
        print("[3/5] Running 4 fixed thermal detectors across 880 reconstructed images (zero retraining)...", flush=True)
        image_items: list[dict[str, Any]] = []
        for arm in REAL_ARMS:
            aid = arm["id"]
            for vp in viewpoints:
                image_items.append({
                    "key": f"{aid}::{vp['viewpoint_id']}",
                    "arm_id": aid,
                    "vp_id": vp["viewpoint_id"],
                    "path": vp["candidates"][aid]["path"],
                })

        all_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {}
        runtime_by_model: dict[str, dict[str, Any]] = {}

        for m_name in ("thermal_frozen_full_mvr", "thermal_lora_full_mvr"):
            p_map, rt = run_dinov3_mvr_on_images(m_name, Path(ckpt_info[m_name]["resolved_path"]), image_items, device)
            all_preds[m_name] = p_map
            runtime_by_model[m_name] = rt
            print(f"  {m_name}: {rt['ms_per_image']:.1f} ms/img ({rt['peak_device_memory_mib']:.0f} MiB)", flush=True)

        p_yolo, rt_yolo = run_yolo_on_images(
            args.yolo_python, Path(ckpt_info["thermal_yolo11s"]["resolved_path"]), image_items, str(device), out_dir
        )
        all_preds["thermal_yolo11s"] = p_yolo
        runtime_by_model["thermal_yolo11s"] = rt_yolo
        print(f"  thermal_yolo11s: {rt_yolo['ms_per_image']:.1f} ms/img ({rt_yolo['peak_device_memory_mib']:.0f} MiB)", flush=True)

        p_dino, rt_dino = run_dino_unet_on_images(
            Path(ckpt_info["dino_unet_pseudo_mask_p16c7"]["resolved_path"]), image_items, device
        )
        all_preds["dino_unet_pseudo_mask_p16c7"] = p_dino
        runtime_by_model["dino_unet_pseudo_mask_p16c7"] = rt_dino
        print(f"  dino_unet_pseudo_mask_p16c7: {rt_dino['ms_per_image']:.1f} ms/img ({rt_dino['peak_device_memory_mib']:.0f} MiB)", flush=True)

        # 4. Evaluate global descriptive, per-scene, TRAIN->VALID/O6, and 6-fold fold-averaged LOSO
        print("[4/5] Computing full SAR + COCO metrics, TRAIN->VALID/O6, and 6-fold LOSO...", flush=True)
        overall_rows: list[dict[str, Any]] = []
        per_scene_rows: list[dict[str, Any]] = []
        pos_scenes = ["O1", "O2", "O3", "O4", "O5", "O6"]

        for m_name, m_spec in MODEL_SPECS.items():
            thr_src = float(m_spec["source_threshold"])
            det_ms = float(runtime_by_model[m_name]["ms_per_image"])
            for arm in REAL_ARMS:
                aid = arm["id"]
                met = evaluate_model_arm(
                    viewpoints, all_preds[m_name], aid, thr_src, baseline_arm_id=arm["pair_uncorr"]
                )
                asum = arm_summary[aid]
                overall_rows.append({
                    "model": m_name, "source_thr": thr_src, "arm_id": aid,
                    "R": arm["R"], "N": arm["N"], "pose": arm["pose"], "norm": arm["norm"],
                    "mean_glv": round(asum["mean_glv"], 6),
                    "mean_n_var": round(asum["mean_n_var"], 5),
                    "mean_tenengrad": round(asum["mean_tenengrad"], 6),
                    "render_ms": asum["mean_render_ms"],
                    "pose_opt_ms": asum["mean_pose_opt_ms"],
                    "det_ms": round(det_ms, 2),
                    **met,
                })
                if aid in {"R0_single_view", "A_fixed_N64_R35_mm", "U_glv_N64_R35_mm", "P_glv_N64_R35_mm", "U_glv_N96_R55_mm", "P_glv_N96_R55_mm", "P_glv_N64_R35_p99"}:
                    for sc in pos_scenes:
                        sc_vps = [vp for vp in viewpoints if vp["scene"] == sc]
                        sm = evaluate_model_arm(sc_vps, all_preds[m_name], aid, thr_src, baseline_arm_id=arm["pair_uncorr"])
                        per_scene_rows.append({"model": m_name, "arm_id": aid, "scene": sc, **sm})

        loso_rows: list[dict[str, Any]] = []
        train7_vps = [vp for vp in viewpoints if vp["split"] == "TRAIN"]
        valid_o6_vps = [vp for vp in viewpoints if vp["scene"] == "O6"]
        cal_pool = [
            "R0_single_view", "U_glv_N32_R20_mm", "P_glv_N32_R20_mm",
            "U_glv_N32_R35_mm", "P_glv_N32_R35_mm", "U_glv_N64_R35_mm", "P_glv_N64_R35_mm",
            "U_glv_N96_R55_mm", "P_glv_N96_R55_mm", "U_glv_N64_R35_p99", "P_glv_N64_R35_p99",
        ]
        fixed_eval_arms = [
            "R0_single_view", "A_fixed_N64_R35_mm",
            "U_glv_N32_R20_mm", "P_glv_N32_R20_mm",
            "U_glv_N64_R35_mm", "P_glv_N64_R35_mm", "P6_glv_N64_R35_mm", "P_reuse_N64_R35_mm",
            "U_glv_N96_R55_mm", "P_glv_N96_R55_mm",
            "U_glv_N64_R35_p99", "P_glv_N64_R35_p99",
        ]
        agg_metric_keys = (
            "AP", "AP25", "AP50", "AP75", "AR@100",
            "R25", "P25", "F1_25", "FP25_img", "R50", "P50", "F1_50", "FP50_img", "R75", "FP75_img",
            "FROC25_015", "FROC25_025", "FROC25_030", "FROC25_035", "FROC25_0425",
            "FROC50_015", "FROC50_025", "FROC50_030", "FROC50_035", "FROC50_0425",
            "small_R25", "small_R50",
        )

        for m_name, m_spec in MODEL_SPECS.items():
            thr_src = float(m_spec["source_threshold"])
            for aid in fixed_eval_arms:
                mo6 = evaluate_model_arm(valid_o6_vps, all_preds[m_name], aid, thr_src, baseline_arm_id=ARM_BY_ID[aid]["pair_uncorr"])
                loso_rows.append({"protocol": "TRAIN7_to_VALID_O6", "aggregation": "single_val_scene", "model": m_name, "arm_id": aid, "selected_spec": f"{aid}@{thr_src:.2f}", **{k: mo6[k] for k in agg_metric_keys}})
            for tag_cal, iou_cal in [("C_cal_iou50_fp0425", 0.50), ("C_cal_iou25_fp0425", 0.25)]:
                sel_arm, sel_thr = calibrate_sar_arm_and_threshold(train7_vps, all_preds[m_name], cal_pool, fp_budget=0.425, target_iou=iou_cal)
                mo6 = evaluate_model_arm(valid_o6_vps, all_preds[m_name], sel_arm, sel_thr)
                loso_rows.append({"protocol": "TRAIN7_to_VALID_O6", "aggregation": "single_val_scene", "model": m_name, "arm_id": tag_cal, "selected_spec": f"{sel_arm}@{sel_thr:.3f}", **{k: mo6[k] for k in agg_metric_keys}})

            for aid in fixed_eval_arms:
                fold_ms = [evaluate_model_arm([vp for vp in viewpoints if vp["scene"] == held], all_preds[m_name], aid, thr_src) for held in pos_scenes]
                agg_row: dict[str, Any] = {
                    "protocol": "LOSO_6fold_O1_O6", "aggregation": "fold_mean_6_unseen_scenes",
                    "model": m_name, "arm_id": aid, "selected_spec": f"{aid}@{thr_src:.2f}",
                }
                for k in agg_metric_keys:
                    vals = [fm[k] for fm in fold_ms if fm[k] is not None and not math.isnan(fm[k])]
                    agg_row[k] = round(float(np.mean(vals)), 5) if vals else None
                loso_rows.append(agg_row)

            for tag_cal, iou_cal in [("C_cal_iou50_fp0425", 0.50), ("C_cal_iou25_fp0425", 0.25)]:
                fold_ms = []
                sel_specs = []
                for held in pos_scenes:
                    cal_vps = [vp for vp in viewpoints if vp["scene"] != held]
                    val_vps = [vp for vp in viewpoints if vp["scene"] == held]
                    s_arm, s_thr = calibrate_sar_arm_and_threshold(cal_vps, all_preds[m_name], cal_pool, fp_budget=0.425, target_iou=iou_cal)
                    sel_specs.append(f"{held}:{s_arm}@{s_thr:.2f}")
                    fold_ms.append(evaluate_model_arm(val_vps, all_preds[m_name], s_arm, s_thr))
                agg_row = {
                    "protocol": "LOSO_6fold_O1_O6", "aggregation": "fold_mean_6_unseen_scenes",
                    "model": m_name, "arm_id": tag_cal, "selected_spec": "; ".join(sel_specs),
                }
                for k in agg_metric_keys:
                    vals = [fm[k] for fm in fold_ms if fm[k] is not None and not math.isnan(fm[k])]
                    agg_row[k] = round(float(np.mean(vals)), 5) if vals else None
                loso_rows.append(agg_row)

        write_csv(out_dir / "overall_sar_detection_vs_pose_correction.csv", overall_rows)
        write_csv(out_dir / "per_scene_sar_detection.csv", per_scene_rows)
        write_csv(out_dir / "scene_disjoint_train_valid_and_loso.csv", loso_rows)

        # 5. Visualizations, 49-sheet cumulative workbook, W&B aggregate logging, and sanitized repo exports
        print("[5/5] Generating visualizations, updating 49-sheet workbook, and logging online W&B...", flush=True)
        vis_paths = generate_visualizations(
            out_dir / "visualizations", syn_summary, syn_extra["visual_sample"],
            arm_summary, overall_rows, per_scene_rows, viewpoints, all_preds, runtime_by_model,
        )
        wb_info = update_cumulative_workbook(
            args.source_workbook,
            out_dir / "LogXY_Benchmark_20261211_mr18c.xlsx",
            syn_summary, overall_rows, loso_rows,
        )

        # Online W&B aggregate-only logging (exact ExperimentTracker API; zero raw media/datasets/weights)
        for r in overall_rows:
            pref = f"{r['model']}/{r['arm_id']}"
            tracker.log({
                f"{pref}/AP": r["AP"],
                f"{pref}/AP25": r["AP25"],
                f"{pref}/AP50": r["AP50"],
                f"{pref}/AP75": r["AP75"],
                f"{pref}/R25": r["R25"],
                f"{pref}/R50": r["R50"],
                f"{pref}/FP50_img": r["FP50_img"],
                f"{pref}/FROC25_0425": r["FROC25_0425"],
                f"{pref}/FROC50_0425": r["FROC50_0425"],
            })

        def _wb_cell(val: Any) -> Any:
            if isinstance(val, (float, np.floating)) and (math.isnan(float(val)) or math.isinf(float(val))):
                return None
            return val

        syn_cols = list(syn_summary[0].keys())
        tracker.log_table("mr18c_synthetic_pose_recovery", columns=syn_cols, rows=[[_wb_cell(r[c]) for c in syn_cols] for r in syn_summary])
        ov_cols = list(overall_rows[0].keys())
        tracker.log_table("mr18c_overall_sar_detection", columns=ov_cols, rows=[[_wb_cell(r[c]) for c in ov_cols] for r in overall_rows])
        loso_cols = list(loso_rows[0].keys())
        tracker.log_table("mr18c_scene_disjoint_loso", columns=loso_cols, rows=[[_wb_cell(r[c]) for c in loso_cols] for r in loso_rows])

        bar_rows = [
            [
                f"{r['model'].replace('thermal_', '').replace('_pseudo_mask_p16c7', '')}|{r['arm_id'].replace('_glv_', '_')}",
                float(r["FROC25_0425"]),
                float(r["FROC50_0425"]),
                float(r["AP25"]),
                float(r["AP50"]),
                float(r["AP75"]),
            ]
            for r in overall_rows
            if r["arm_id"] in {"R0_single_view", "U_glv_N64_R35_mm", "P_glv_N64_R35_mm", "U_glv_N96_R55_mm", "P_glv_N96_R55_mm", "P_glv_N64_R35_p99"}
        ]
        tbl_bar = tracker.log_table("mr18c_bar_summary", columns=["model_arm", "FROC25_0425", "FROC50_0425", "AP25", "AP50", "AP75"], rows=bar_rows)
        tracker.log_native_bar("mr18c_froc25", tbl_bar, label="model_arm", value="FROC25_0425", title="MR-18C: FROC@IoU25 (0.425 FP/img)")
        tracker.log_native_bar("mr18c_froc50", tbl_bar, label="model_arm", value="FROC50_0425", title="MR-18C: FROC@IoU50 (0.425 FP/img)")
        tracker.log_native_bar("mr18c_ap25", tbl_bar, label="model_arm", value="AP25", title="MR-18C: Ranked AP25 (SAR)")
        tracker.log_native_bar("mr18c_ap50", tbl_bar, label="model_arm", value="AP50", title="MR-18C: Ranked AP50")

        by_ma = {(r["model"], r["arm_id"]): r for r in overall_rows}
        tracker.update_summary({
            "test_split_locked": True,
            "f0_excluded": True,
            "n_real_arms": len(REAL_ARMS),
            "lora_U_N64_FROC25_0425": by_ma[("thermal_lora_full_mvr", "U_glv_N64_R35_mm")]["FROC25_0425"],
            "lora_P_N64_FROC25_0425": by_ma[("thermal_lora_full_mvr", "P_glv_N64_R35_mm")]["FROC25_0425"],
            "lora_U_N64_FROC50_0425": by_ma[("thermal_lora_full_mvr", "U_glv_N64_R35_mm")]["FROC50_0425"],
            "lora_P_N64_FROC50_0425": by_ma[("thermal_lora_full_mvr", "P_glv_N64_R35_mm")]["FROC50_0425"],
            "dino_U_N64_p99_FROC25_0425": by_ma[("dino_unet_pseudo_mask_p16c7", "U_glv_N64_R35_p99")]["FROC25_0425"],
            "dino_P_N64_p99_FROC25_0425": by_ma[("dino_unet_pseudo_mask_p16c7", "P_glv_N64_R35_p99")]["FROC25_0425"],
            "real_N64_glv_gain_pct": round(100.0 * (arm_summary["P_glv_N64_R35_mm"]["mean_glv"] - arm_summary["U_glv_N64_R35_mm"]["mean_glv"]) / max(arm_summary["U_glv_N64_R35_mm"]["mean_glv"], 1e-12), 2),
        })
        wb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
        tracker.finish()

        # Sanitized aggregate JSON (zero personal paths)
        sanitized_ckpts = {k: {"sha256": v["sha256"], "source_threshold": MODEL_SPECS[k]["source_threshold"]} for k, v in ckpt_info.items()}
        agg_payload = {
            "phase": "MR-18 Stage 18C",
            "date": "2026-12-11",
            "test_split_locked": True,
            "f0_excluded_as_protected_test": True,
            "yolo_zip_md5": zip_md5,
            "checkpoints": sanitized_ckpts,
            "arm_reconstruction_summary": arm_summary,
            "detector_runtime": runtime_by_model,
            "synthetic_summary_count": len(syn_summary),
            "overall_sar_rows": overall_rows,
            "scene_disjoint_loso_rows": loso_rows,
            "visualizations_count": len(vis_paths),
            "workbook_sheets": wb_info["sheet_count"],
            "wandb": wb_meta,
        }
        (out_dir / "aggregate.json").write_text(json.dumps(agg_payload, indent=2) + "\n", encoding="utf-8")

        export_dir: Path = args.export_repo_dir
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "mr18c_aos_pose_correction_2026-12-11.json").write_text(json.dumps(agg_payload, indent=2) + "\n", encoding="utf-8")
        write_csv(export_dir / "mr18c_synthetic_pose_recovery_2026-12-11.csv", syn_summary)
        write_csv(export_dir / "mr18c_overall_sar_detection_2026-12-11.csv", overall_rows)
        write_csv(export_dir / "mr18c_scene_disjoint_loso_2026-12-11.csv", loso_rows)

        print(f"MR-18C COMPLETED cleanly! W&B run: {wb_meta.get('run_id')} | Workbook: {wb_info['sheet_count']} sheets", flush=True)
        return 0
    except Exception:
        tracker.finish()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
