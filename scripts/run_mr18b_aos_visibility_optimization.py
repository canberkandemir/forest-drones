#!/usr/bin/env python3
"""MR-18 Stage 18B: AOS Automatic Visibility Optimization & Downstream Detection Evaluation.

Executes a bounded, strictly non-TEST (TRAIN + VALID only; protected TEST F0-F7, F9, F11
strictly excluded) study of Kurmi, Schedl & Bimber (2020, 10.1109/LGRS.2020.2987471) and
Kurmi, Schedl & Bimber (2021, 10.1109/LGRS.2021.3051718):

1. Controlled synthetic 3D occluded thermal light-field benchmark comparing GLV (Var[X])
   against Tenengrad and Laplacian variance across occlusion densities D in {0.0, 0.40,
   0.65, 0.80} and deterministic Grid vs. Grid+SLSQP optimization.
2. Real TRAIN + VALID (O1-O5, O6, F8, F10; 8 scenes x 5 calibrated real-camera virtual
   viewpoints = 40 viewpoints, verified 0.00 px coordinate identity with YOLO.zip single
   thermal annotations) planar AOS reconstruction from RAW_lowresRGB 16-bit rectified
   thermal frames and exact FLIR intrinsics (fFactor=0.95).
3. Automatic per-viewpoint GLV focal-plane optimization (d, tilt_x, tilt_y) + aperture
   radius / view-count (R_ap, N) sweep measured by GLV and N*Var[X].
4. Downstream 4-detector evaluation (Frozen Full-MVR, LoRA Full-MVR, YOLO11s,
   DinoUNetInspired 16C.7; zero retraining; locked source thresholds) comparing:
   - R0_single_view (N=1 unintegrated reference)
   - A_fixed_ref_integral (fixed COLMAP z_p3d, zero tilt, R_ap=3.5, N=64)
   - B_glv_opt_integral (automatic GLV-optimized d*, tx*, ty* at matched R_ap=3.5, N=64)
   - B2..B5 aperture/view-count/normalization variants
   - C_det_opt_integral (strictly scene-disjoint calibration-only selection: TRAIN->VALID/O6
     and 6-fold LOSO over O1-O6)
   - A0_official_released_integral (contextual 8-scene official fpH0.00_rx0.0_ry0.0 check)

Mandatory online W&B aggregate-only tracking, local visualizations, 47-sheet cumulative
workbook update, and sanitized version-controlled benchmark exports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import resource
import shutil
import subprocess
import sys
import time
import zipfile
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

from forestpersons import aos_visibility as av
from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_custom_metrics,
    evaluate_pycocotools,
)
from scripts.run_mr08_mr17_aos_single_integral_fusion import compute_froc
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.segmentation import load_dino_unet_inspired, mask_probabilities_to_detections
from forestpersons.thermal_preprocessing import preprocess_thermal

EXPECTED_YOLO_ZIP_MD5 = "f803a9af420f54944e18ca6a4ef5917c"

NON_TEST_SCENES: tuple[tuple[str, str, bool], ...] = (
    ("TRAIN", "O1", False),
    ("TRAIN", "O2", False),
    ("TRAIN", "O3", False),
    ("TRAIN", "O4", False),
    ("TRAIN", "O5", False),
    ("VALID", "O6", False),
    ("TRAIN", "F8", True),
    ("TRAIN", "F10", True),
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "thermal_frozen_full_mvr": {
        "expected_sha256": "62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650",
        "relative_output_path": "forestpersons_ir/phase5_thermal_scaling_20261116/train1000_frozen_steps750/final.pt",
        "source_threshold": 0.61,
    },
    "thermal_lora_full_mvr": {
        "expected_sha256": "1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383",
        "relative_output_path": "forestpersons_ir/phase5_thermal_scaling_20261116/train3000_lora_r4_steps750/final.pt",
        "source_threshold": 0.58,
    },
    "thermal_yolo11s": {
        "expected_sha256": "92258ecd8701c4f252e780ad55cfac4513cfab0d573dc6081b981b298f2e9245",
        "relative_output_path": "forestpersons_ir/phase16a6_thermal_yolo_20261126/train1000_e20_seed20261116/weights/last.pt",
        "source_threshold": 0.02,
    },
    "dino_unet_pseudo_mask_p16c7": {
        "expected_sha256": "2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161",
        "relative_output_path": "phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt",
        "source_threshold": 0.99,
        "mask_threshold": 0.30,
        "min_area": 64,
        "score_aggregation": "p90",
    },
}

# Pre-declared bounded candidate pool for real-data planar AOS reconstruction & C_det_opt selection
RECON_CANDIDATES: tuple[dict[str, Any], ...] = (
    {"id": "R0_single_view", "mode": "single", "focal": "none", "aperture_r": 0.0, "n_views": 1, "norm": "minmax"},
    {"id": "A_fixed_ref_integral", "mode": "integral", "focal": "fixed_colmap", "aperture_r": 3.5, "n_views": 64, "norm": "minmax"},
    {"id": "B_glv_opt_integral", "mode": "integral", "focal": "glv_opt", "aperture_r": 3.5, "n_views": 64, "norm": "minmax"},
    {"id": "B2_glv_small_ap_N32", "mode": "integral", "focal": "glv_opt", "aperture_r": 2.0, "n_views": 32, "norm": "minmax"},
    {"id": "B3_glv_wide_ap_N96", "mode": "integral", "focal": "glv_opt", "aperture_r": 6.0, "n_views": 96, "norm": "minmax"},
    {"id": "B4_glv_opt_p1p99", "mode": "integral", "focal": "glv_opt", "aperture_r": 3.5, "n_views": 64, "norm": "p1_p99"},
    {"id": "B5_fixed_compact_N16", "mode": "integral", "focal": "fixed_colmap", "aperture_r": 1.5, "n_views": 16, "norm": "minmax"},
)
INTEGRAL_CANDIDATE_IDS: tuple[str, ...] = tuple(c["id"] for c in RECON_CANDIDATES if c["mode"] == "integral")


def verify_digest(path: Path, expected: str, algo: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required {label}: {path}")
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise ValueError(f"{label} {algo} mismatch: {actual} != {expected}")
    return actual


def _sanitize_portable(path: Path, data_root: Path, outputs_root: Path) -> str:
    s = str(path)
    root = outputs_root.parent
    for prefix, token in ((str(outputs_root), "$LOGXY_OUTPUT_ROOT"), (str(data_root), "$LOGXY_DATA_ROOT"), (str(root), "$LOGXY_ROOT")):
        if s.startswith(prefix):
            return token + s[len(prefix):]
    return s


def parse_yolo_txt_to_gts(txt: str, image_id: str, width: int, height: int) -> list[EvaluationGroundTruth]:
    gts: list[EvaluationGroundTruth] = []
    for idx, line in enumerate(txt.splitlines()):
        s = line.strip()
        if not s:
            continue
        p = s.split()
        if len(p) != 5:
            continue
        cx, cy, w, h = float(p[1]) * width, float(p[2]) * height, float(p[3]) * width, float(p[4]) * height
        gts.append(
            EvaluationGroundTruth(
                image_id=image_id,
                box=[cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
                annotation_id=f"{image_id}_gt_{idx}",
            )
        )
    return gts


def run_synthetic_visibility_benchmark(device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reproduce Kurmi et al. (2020) occlusion-invariance comparison on controlled 3D light fields."""

    rows: list[dict[str, Any]] = []
    depth_curves: dict[str, Any] = {}
    d_grid = np.linspace(3.0, 11.0, 33)

    for density in (0.0, 0.40, 0.65, 0.80):
        syn = av.generate_synthetic_occluded_thermal_lightfield(
            grid_n=5,
            aperture_span=4.0,
            img_size=128,
            d_true=8.0,
            tx_true_deg=12.0,
            ty_true_deg=-8.0,
            occluder_z=3.5,
            occlusion_density=density,
            seed=20261211,
        )
        renderer = av.PlanarAOSRenderer(syn["images"], syn["extrinsics"], syn["intrinsics"], device=device)

        # 1D depth curve at true tilt for plotting GLV vs Tenengrad vs Laplacian
        margin = int(round(128 * 0.15))
        roi = np.zeros((128, 128), dtype=bool)
        roi[margin : 128 - margin, margin : 128 - margin] = True
        curve = {"d": [], "glv": [], "tenengrad": [], "laplacian_var": []}
        for d_val in d_grid:
            im, _, mask = renderer.render(syn["virtual_m3x4"], distance_d=float(d_val), tilt_x_deg=12.0, tilt_y_deg=-8.0)
            ok = float((mask & roi).sum()) / float(roi.sum()) >= 0.85
            m = av.compute_focus_metrics(im, roi, n_views=25, min_valid_frac=0.20) if ok else {"glv": 0.0, "tenengrad": 0.0, "laplacian_var": 0.0}
            curve["d"].append(float(d_val))
            curve["glv"].append(float(m["glv"]))
            curve["tenengrad"].append(float(m["tenengrad"]))
            curve["laplacian_var"].append(float(m["laplacian_var"]))
        depth_curves[f"D_{density:.2f}"] = curve

        for obj_name in ("glv", "tenengrad", "laplacian_var"):
            t0 = time.perf_counter()
            grid_res, slsqp_res = av.optimize_focal_plane_grid_and_slsqp(
                renderer,
                syn["virtual_m3x4"],
                d_bounds=(3.0, 11.0),
                tilt_bounds_deg=(-18.0, 18.0),
                d_steps=17,
                tilt_steps=7,
                objective_name=obj_name,
                run_slsqp=True,
                slsqp_maxiter=20,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            for res in (grid_res, slsqp_res):
                assert res is not None
                rows.append(
                    {
                        "occlusion_density": density,
                        "objective": obj_name,
                        "optimizer": res.method,
                        "d_true": 8.0,
                        "d_est": round(res.best_d, 4),
                        "abs_d_err": round(abs(res.best_d - 8.0), 4),
                        "tx_true_deg": 12.0,
                        "tx_est_deg": round(res.best_tx_deg, 3),
                        "abs_tx_err_deg": round(abs(res.best_tx_deg - 12.0), 3),
                        "ty_true_deg": -8.0,
                        "ty_est_deg": round(res.best_ty_deg, 3),
                        "abs_ty_err_deg": round(abs(res.best_ty_deg - (-8.0)), 3),
                        "best_objective_value": res.best_objective,
                        "evaluations": res.evaluations,
                        "elapsed_ms_total": round(dt_ms, 1),
                        "avoids_occluder_trap_d_gt_6": bool(res.best_d > 6.0),
                    }
                )
    return rows, depth_curves


def read_colmap_median_z(scene_dir: Path, max_pts: int = 12000) -> tuple[float, float, float]:
    p3d = scene_dir / "poses/COLMAP/points3D.txt"
    zs: list[float] = []
    with p3d.open("r", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 4:
                zs.append(float(parts[3]))
                if len(zs) >= max_pts:
                    break
    arr = np.asarray(zs, dtype=np.float64)
    return float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90))


def build_real_train_valid_reconstructions(
    raw_root: Path,
    yolo_zip: Path,
    out_dir: Path,
    device: torch.device,
    *,
    viewpoints_per_scene: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build 40 calibrated TRAIN/VALID viewpoints x 7 reconstruction arms with exact native GT."""

    img_out_root = out_dir / "reconstructed_images"
    for cand in RECON_CANDIDATES:
        (img_out_root / cand["id"]).mkdir(parents=True, exist_ok=True)

    K = av.flir_rectified_intrinsics()
    viewpoints: list[dict[str, Any]] = []
    opt_rows: list[dict[str, Any]] = []
    depth_sweep_example: dict[str, Any] = {}
    t_recon_by_cand: dict[str, list[float]] = {c["id"]: [] for c in RECON_CANDIDATES}

    with zipfile.ZipFile(yolo_zip, "r") as zf:
        for split, scene, is_empty in NON_TEST_SCENES:
            av.assert_non_test_scene(split, scene)
            sc_raw = raw_root / scene
            poses_data = json.loads((sc_raw / "poses/thermal_poses.json").read_text())["images"]
            z_p10, z_p50, z_p90 = read_colmap_median_z(sc_raw)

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

            imgs_arr = np.stack(imgs_list, axis=0)
            # Global scene radiometric normalization preserving cross-frame relative brightness
            lo_g, hi_g = float(imgs_arr.min()), float(imgs_arr.max())
            imgs_norm = (imgs_arr - lo_g) / max(hi_g - lo_g, 1e-6)
            Ms_arr = np.stack(Ms_list, axis=0)
            renderer = av.PlanarAOSRenderer(imgs_norm, Ms_arr, K, device=device)

            # Pick central viewpoints (inner 50% radial distance from mean XY) with temporal spacing
            c_mean_xy = renderer.centers[:, :2].mean(axis=0)
            r_xy = np.linalg.norm(renderer.centers[:, :2] - c_mean_xy, axis=1)
            r_cut = float(np.percentile(r_xy, 50.0))
            eligible_refs: list[int] = []
            for idx_i, stem in enumerate(stems):
                if r_xy[idx_i] > r_cut:
                    continue
                lbl_entry = f"YOLO/data/SARAOS/img/{split}/{scene}/orig_{stem}_rot000.txt"
                if lbl_entry not in zf.namelist():
                    continue
                if not is_empty:
                    # Prefer frames with >= 1 labeled person in positive scenes
                    txt = zf.read(lbl_entry).decode("utf-8", errors="replace").strip()
                    if not txt:
                        continue
                eligible_refs.append(idx_i)
            pick_pos = np.linspace(0, len(eligible_refs) - 1, min(viewpoints_per_scene, len(eligible_refs)), dtype=int)
            selected_refs = [eligible_refs[int(k)] for k in pick_pos]

            for local_rank, ref_idx in enumerate(selected_refs):
                stem = stems[ref_idx]
                vp_id = f"{split}_{scene}_{local_rank:02d}_{stem}"
                Mv = Ms_arr[ref_idx]
                Cv = renderer.centers[ref_idx]
                lbl_entry = f"YOLO/data/SARAOS/img/{split}/{scene}/orig_{stem}_rot000.txt"
                gts = parse_yolo_txt_to_gts(zf.read(lbl_entry).decode("utf-8", errors="replace"), vp_id, 512, 512)

                # Depth bounds relative to reference camera altitude Cv[2]
                d_colmap = max(2.5, z_p50 - float(Cv[2]))
                d_lo = max(2.0, min(z_p10, z_p50 - 2.0) - float(Cv[2]) - 1.5)
                d_hi = max(d_colmap + 2.5, max(z_p90, z_p50 + 2.0) - float(Cv[2]) + 2.0)

                # Run full deterministic Grid + SLSQP GLV optimization once per viewpoint at canonical
                # aperture (R_ap=3.5, N=64); reuse that physical 3D focal plane (d*, tx*, ty*) across
                # (R_ap, N) variants to isolate pure aperture/view-count effects cleanly.
                v_idxs_can = av.select_aperture_views(renderer.centers, Cv, aperture_radius=3.5, max_views=64, ref_index=ref_idx)
                t0 = time.perf_counter()
                grid_res, slsqp_res = av.optimize_focal_plane_grid_and_slsqp(
                    renderer,
                    Mv,
                    d_bounds=(d_lo, d_hi),
                    tilt_bounds_deg=(-8.0, 8.0),
                    d_steps=11,
                    tilt_steps=3,
                    view_indices=v_idxs_can,
                    objective_name="glv",
                    run_slsqp=True,
                    slsqp_maxiter=12,
                )
                opt_ms_can = (time.perf_counter() - t0) * 1000.0
                assert slsqp_res is not None
                glv_cache: dict[tuple[float, int], dict[str, Any]] = {}
                for ap_r, n_v in ((3.5, 64), (2.0, 32), (6.0, 96)):
                    v_idxs = v_idxs_can if (ap_r == 3.5 and n_v == 64) else av.select_aperture_views(
                        renderer.centers, Cv, aperture_radius=ap_r, max_views=n_v, ref_index=ref_idx
                    )
                    glv_cache[(ap_r, n_v)] = {
                        "view_indices": v_idxs,
                        "grid": grid_res,
                        "slsqp": slsqp_res,
                        "opt_ms": opt_ms_can,
                    }

                # Record one detailed 1D depth curve on O1 and O6 for diagnostic visualization
                if local_rank == 0 and scene in ("O1", "O6", "F8"):
                    v_idx64 = glv_cache[(3.5, 64)]["view_indices"]
                    d_vals = np.linspace(d_lo, d_hi, 25)
                    roi = np.zeros((512, 512), dtype=bool)
                    roi[77:435, 77:435] = True
                    c_rec = {"d": [], "glv": [], "tenengrad": [], "laplacian_var": [], "d_colmap": d_colmap, "d_glv": glv_cache[(3.5, 64)]["slsqp"].best_d}
                    for dv in d_vals:
                        im_d, _, mk_d = renderer.render(Mv, distance_d=float(dv), view_indices=v_idx64)
                        mt_d = av.compute_focus_metrics(im_d, roi, n_views=len(v_idx64), min_valid_frac=0.20)
                        c_rec["d"].append(float(dv))
                        c_rec["glv"].append(float(mt_d["glv"]))
                        c_rec["tenengrad"].append(float(mt_d["tenengrad"]))
                        c_rec["laplacian_var"].append(float(mt_d["laplacian_var"]))
                    depth_sweep_example[f"{split}/{scene}"] = c_rec

                # Materialize each candidate representation
                cand_metrics: dict[str, dict[str, Any]] = {}
                for cand in RECON_CANDIDATES:
                    cid = cand["id"]
                    t0 = time.perf_counter()
                    if cand["mode"] == "single":
                        im_f = imgs_norm[ref_idx]
                        mask_f = np.ones_like(im_f, dtype=bool)
                        d_used, tx_used, ty_used, n_used = 0.0, 0.0, 0.0, 1
                        opt_ms_used = 0.0
                    else:
                        ap_r, n_v = float(cand["aperture_r"]), int(cand["n_views"])
                        if cand["focal"] == "glv_opt":
                            entry = glv_cache[(ap_r, n_v)]
                            v_idxs = entry["view_indices"]
                            sl = entry["slsqp"]
                            d_used, tx_used, ty_used = sl.best_d, sl.best_tx_deg, sl.best_ty_deg
                            opt_ms_used = entry["opt_ms"]
                        else:
                            v_idxs = av.select_aperture_views(renderer.centers, Cv, aperture_radius=ap_r, max_views=n_v, ref_index=ref_idx)
                            d_used, tx_used, ty_used = d_colmap, 0.0, 0.0
                            opt_ms_used = 0.0
                        n_used = len(v_idxs)
                        im_f, _, mask_f = renderer.render(
                            Mv,
                            distance_d=d_used,
                            tilt_x_deg=tx_used,
                            tilt_y_deg=ty_used,
                            view_indices=v_idxs,
                        )
                    render_ms = (time.perf_counter() - t0) * 1000.0
                    t_recon_by_cand[cid].append(render_ms + opt_ms_used)
                    fm = av.compute_focus_metrics(im_f, mask_f, n_views=n_used, min_valid_frac=0.20)
                    u8 = av.normalize_integral_to_uint8(im_f, mask_f, mode=cand["norm"])
                    out_p = img_out_root / cid / f"{vp_id}.png"
                    Image.fromarray(u8, mode="L").save(out_p)
                    cand_metrics[cid] = {
                        "path": str(out_p),
                        "d_used": round(d_used, 4),
                        "tx_deg": round(tx_used, 3),
                        "ty_deg": round(ty_used, 3),
                        "n_views": n_used,
                        "glv": fm["glv"],
                        "n_var": fm["n_var"],
                        "tenengrad": fm["tenengrad"],
                        "laplacian_var": fm["laplacian_var"],
                        "render_ms": round(render_ms, 2),
                        "opt_ms": round(opt_ms_used, 2),
                    }
                    opt_rows.append(
                        {
                            "split": split,
                            "scene": scene,
                            "is_empty": is_empty,
                            "viewpoint_id": vp_id,
                            "candidate_id": cid,
                            "d_colmap": round(d_colmap, 4),
                            **{k: v for k, v in cand_metrics[cid].items() if k != "path"},
                        }
                    )

                viewpoints.append(
                    {
                        "viewpoint_id": vp_id,
                        "split": split,
                        "scene": scene,
                        "is_empty": is_empty,
                        "ref_stem": stem,
                        "gt_boxes": gts,
                        "candidates": cand_metrics,
                    }
                )
            print(f"  Reconstructed {split}/{scene}: {len(selected_refs)} viewpoints (z_p50={z_p50:.2f})", flush=True)

    overhead_ms = {cid: round(float(np.mean(vals)), 2) for cid, vals in t_recon_by_cand.items()}
    return viewpoints, opt_rows, {"depth_sweeps": depth_sweep_example, "mean_overhead_ms": overhead_ms}


def load_official_released_integrals(int_root: Path) -> list[dict[str, Any]]:
    """Load the 8 canonical official fpH0.00_rx0.0_ry0.0 TRAIN+VALID integral PNGs for reference."""

    items: list[dict[str, Any]] = []
    for split, scene, is_empty in NON_TEST_SCENES:
        av.assert_non_test_scene(split, scene)
        sc_dir = int_root / split / scene
        pngs = sorted(sc_dir.glob("*rot000_fpH0.0*_rx0.0_ry0.0.png"))
        if not pngs:
            raise FileNotFoundError(f"Missing official fpH0.00_rx0.0_ry0.0 PNG in {sc_dir}")
        p = pngs[0]
        lbl_p = p.with_suffix(".txt")
        vid = f"OFFICIAL_{split}_{scene}"
        gts = parse_yolo_txt_to_gts(lbl_p.read_text(encoding="utf-8", errors="replace"), vid, 512, 512) if lbl_p.is_file() else []
        items.append({"viewpoint_id": vid, "split": split, "scene": scene, "is_empty": is_empty, "path": str(p), "gt_boxes": gts})
    return items


# --- Reusable 4-detector runners (exact parity with MR-08 / MR-17 and MR-18A) ---
def _peak_device_mib(device: torch.device) -> float:
    if device.type == "mps":
        return float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def _rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


@torch.inference_mode()
def run_dinov3_mvr_on_images(
    model_name: str,
    ckpt_path: Path,
    image_items: list[dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    from scripts.evaluate_phase15_pop import load_model

    _, infer = load_model(ckpt_path, device)
    preds_by_key: dict[str, list[EvaluationPrediction]] = {}
    peak = 0
    t0 = time.perf_counter()
    for item in image_items:
        with Image.open(item["path"]) as im:
            decoded = infer(preprocess_thermal(im))
        preds_by_key[item["key"]] = [
            EvaluationPrediction(item["vp_id"], list(d["box"]), float(d["confidence"]))
            for d in decoded
        ]
        if device.type == "mps":
            peak = max(peak, int(torch.mps.driver_allocated_memory()))
        elif device.type == "cuda":
            peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    if device.type == "mps":
        torch.mps.empty_cache()
    return preds_by_key, {
        "model": model_name,
        "num_images": len(image_items),
        "ms_per_image": (dt / max(len(image_items), 1)) * 1000.0,
        "peak_device_memory_mib": peak / (1024.0 * 1024.0),
        "process_max_rss_mib": _rss_mib(),
    }


def run_yolo_on_images(
    yolo_python: Path,
    ckpt_path: Path,
    image_items: list[dict[str, Any]],
    device_str: str,
    work_dir: Path,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    manifest_p = work_dir / "_yolo_manifest.json"
    out_p = work_dir / "_yolo_preds.json"
    manifest_p.write_text(json.dumps(image_items), encoding="utf-8")
    helper = """
import json, resource, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

ckpt, inp, outp, dev = sys.argv[1:5]
rows = json.loads(Path(inp).read_text(encoding="utf-8"))
model = YOLO(ckpt)
preds = {}
peak = 0
t0 = time.perf_counter()
for r in rows:
    with Image.open(r["path"]) as im:
        rgb = np.asarray(im.convert("RGB"))
    boxes = model.predict(rgb, device=dev, imgsz=640, conf=0.001, iou=0.50, max_det=300, verbose=False, save=False)[0].boxes
    preds[r["key"]] = [
        {"vp_id": r["vp_id"], "box": [float(v) for v in x[:4]], "confidence": float(x[4])}
        for x in boxes.data.cpu().tolist() if int(x[5]) == 0
    ]
    if dev == "mps":
        peak = max(peak, int(torch.mps.driver_allocated_memory()))
    elif dev.startswith("cuda"):
        peak = max(peak, int(torch.cuda.max_memory_allocated()))
if dev == "mps":
    torch.mps.synchronize()
elif dev.startswith("cuda"):
    torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mib = (rss if sys.platform == "darwin" else rss * 1024) / (1024.0 * 1024.0)
Path(outp).write_text(json.dumps({
    "predictions": preds,
    "runtime": {
        "model": "thermal_yolo11s",
        "num_images": len(rows),
        "ms_per_image": (elapsed / max(1, len(rows))) * 1000.0,
        "peak_device_memory_mib": peak / (1024.0 * 1024.0),
        "process_max_rss_mib": rss_mib,
    },
}), encoding="utf-8")
"""
    subprocess.run([str(yolo_python), "-c", helper, str(ckpt_path), str(manifest_p), str(out_p), str(device_str)], check=True)
    payload = json.loads(out_p.read_text(encoding="utf-8"))
    preds_by_key = {
        k: [EvaluationPrediction(d["vp_id"], d["box"], float(d["confidence"])) for d in dets]
        for k, dets in payload["predictions"].items()
    }
    manifest_p.unlink(missing_ok=True)
    out_p.unlink(missing_ok=True)
    return preds_by_key, payload["runtime"]


@torch.inference_mode()
def run_dino_unet_on_images(
    ckpt_path: Path,
    image_items: list[dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    model = load_dino_unet_inspired(local_files_only=True)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trainable = payload["trainable_state"] if "trainable_state" in payload else payload
    model.load_trainable_state_dict(trainable)
    model.to(device).eval()

    preds_by_key: dict[str, list[EvaluationPrediction]] = {}
    peak = 0
    t_fwd, t_post = 0.0, 0.0
    for item in image_items:
        with Image.open(item["path"]) as im:
            gray = im.convert("L")
            sw, sh = gray.size
            resized = gray.resize((320, 256), Image.Resampling.BILINEAR)
        g = np.asarray(resized, dtype=np.float32) / 255.0
        rgb = np.stack([g, g, g], axis=0)[None, ...]
        x = torch.from_numpy(rgb).to(device=device, dtype=torch.float32)
        tf0 = time.perf_counter()
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
        if device.type == "mps":
            torch.mps.synchronize()
            peak = max(peak, int(torch.mps.driver_allocated_memory()))
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
        t_fwd += time.perf_counter() - tf0
        tp0 = time.perf_counter()
        dets = mask_probabilities_to_detections(
            prob,
            source_size=(sw, sh),
            mask_threshold=0.30,
            minimum_area=64,
            score_aggregation="p90",
        )
        t_post += time.perf_counter() - tp0
        preds_by_key[item["key"]] = [
            EvaluationPrediction(item["vp_id"], list(d["box"]), float(d["confidence"]))
            for d in dets
        ]
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    n = max(len(image_items), 1)
    return preds_by_key, {
        "model": "dino_unet_pseudo_mask_p16c7",
        "num_images": len(image_items),
        "forward_ms_per_image": (t_fwd / n) * 1000.0,
        "postproc_ms_per_image": (t_post / n) * 1000.0,
        "ms_per_image": ((t_fwd + t_post) / n) * 1000.0,
        "peak_device_memory_mib": peak / (1024.0 * 1024.0),
        "process_max_rss_mib": _rss_mib(),
    }


def evaluate_subset(
    image_ids: list[str],
    gt_map: dict[str, list[EvaluationGroundTruth]],
    pred_map: dict[str, list[EvaluationPrediction]],
    score_thr: float,
    *,
    include_pycoco: bool = True,
) -> dict[str, Any]:
    gt_flat = [g for iid in image_ids for g in gt_map.get(iid, [])]
    preds_flat = [p for iid in image_ids for p in pred_map.get(iid, [])]
    op50 = evaluate_custom_metrics(gt_map, pred_map, image_ids, score_thr, 0.50)
    op75 = evaluate_custom_metrics(gt_map, pred_map, image_ids, score_thr, 0.75)

    p = float(op50["overall"]["precision"])
    r = float(op50["overall"]["recall"])
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    small_gt, small_tp, med_gt, med_tp = 0, 0, 0, 0
    for iid in image_ids:
        gts = gt_map.get(iid, [])
        prs = sorted(
            [pr for pr in pred_map.get(iid, []) if pr.confidence >= score_thr],
            key=lambda x: x.confidence,
            reverse=True,
        )
        used: set[int] = set()
        for pr in prs:
            bi, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j in used:
                    continue
                ov = box_iou(g.box, pr.box)
                if ov > bi:
                    bi, bj = ov, j
            if bi >= 0.50 and bj >= 0:
                used.add(bj)
        for j, g in enumerate(gts):
            area = (g.box[2] - g.box[0]) * (g.box[3] - g.box[1])
            if area < 1024.0:
                small_gt += 1
                if j in used:
                    small_tp += 1
            else:
                med_gt += 1
                if j in used:
                    med_tp += 1

    if gt_flat:
        coco_loc = evaluate_coco_style(gt_flat, preds_flat, image_ids)
        pycoco = evaluate_pycocotools(gt_flat, preds_flat, image_ids) if include_pycoco else {"available": False}
        ap = float(pycoco["AP"]) if pycoco.get("available") else float(coco_loc["AP"])
        ap50 = float(pycoco["AP50"]) if pycoco.get("available") else float(coco_loc["AP50"])
        ap75 = float(pycoco["AP75"]) if pycoco.get("available") else float(coco_loc["AP75"])
        ar100 = float(pycoco["AR@100"]) if pycoco.get("available") else float(coco_loc["AR_by_max_dets"]["100"])
        froc50 = compute_froc(gt_map, pred_map, image_ids, 0.50)
        froc75 = compute_froc(gt_map, pred_map, image_ids, 0.75)
        f50 = float(froc50["at_fp_budgets"]["0.425"]["recall"])
        f75 = float(froc75["at_fp_budgets"]["0.425"]["recall"])
    else:
        ap = ap50 = ap75 = ar100 = f50 = f75 = None

    return {
        "num_images": len(image_ids),
        "gt_count": len(gt_flat),
        "AP": ap,
        "AP50": ap50,
        "AP75": ap75,
        "AR100": ar100,
        "recall": r if gt_flat else None,
        "locked_iou75_recall": float(op75["overall"]["recall"]) if gt_flat else None,
        "precision": p if gt_flat else None,
        "F1": f1 if gt_flat else None,
        "fp_per_image": float(op50["false_positives_per_image"]),
        "true_positives": int(op50["overall"]["true_positives"]),
        "false_positives": int(op50["overall"]["false_positives"]),
        "small_gt_count": small_gt,
        "recall_small_lt1024": (small_tp / small_gt) if small_gt > 0 else None,
        "recall_medium_ge1024": (med_tp / med_gt) if med_gt > 0 else None,
        "froc_iou50_at_0425": f50,
        "froc_iou75_at_0425": f75,
    }


def save_visualizations(
    syn_curves: dict[str, Any],
    real_depth_sweeps: dict[str, Any],
    viewpoints: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
    out_dir: Path,
) -> list[str]:
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Synthetic occlusion-invariance comparison: GLV vs Tenengrad vs Laplacian
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    for ax, metric, title in (
        (axes[0], "glv", "GLV = Var[X] (Kurmi et al. 2020)"),
        (axes[1], "tenengrad", "Tenengrad (Sobel Gradient Energy)"),
        (axes[2], "laplacian_var", "Laplacian Variance"),
    ):
        for tag, col in (("D_0.00", "#1e88e5"), ("D_0.40", "#43a047"), ("D_0.65", "#fb8c00"), ("D_0.80", "#e53935")):
            c = syn_curves[tag]
            vals = np.array(c[metric], dtype=np.float64)
            vmax = float(vals.max()) if vals.max() > 0 else 1.0
            ax.plot(c["d"], vals / vmax, label=tag.replace("_", "="), color=col, linewidth=1.8)
        ax.axvline(8.0, color="black", linestyle="--", label="Ground truth d=8.0")
        ax.axvspan(2.5, 4.5, color="#8d6e63", alpha=0.18, label="3D Canopy z=2.5..4.5")
        ax.set_title(title)
        ax.set_xlabel("Focal-plane distance d")
        ax.set_ylabel("Normalized focus score")
        ax.legend(fontsize=7)
    fig.suptitle("MR-18B Controlled Synthetic 3D Light Field — Occlusion Invariance of GLV vs. Classical Focus Metrics", fontsize=11)
    fig.tight_layout()
    p1 = vis_dir / "mr18b_synthetic_glv_vs_conventional.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Real TRAIN/VALID depth focus curves (O1, O6, F8)
    keys = list(real_depth_sweeps.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4.2), dpi=140)
    if len(keys) == 1:
        axes = [axes]
    for ax, k in zip(axes, keys):
        c = real_depth_sweeps[k]
        for m, col, lbl in (("glv", "#1e88e5", "GLV"), ("tenengrad", "#fb8c00", "Tenengrad"), ("laplacian_var", "#e53935", "Laplacian")):
            arr = np.array(c[m], dtype=np.float64)
            ax.plot(c["d"], arr / max(float(arr.max()), 1e-12), color=col, label=lbl, linewidth=1.7)
        ax.axvline(c["d_colmap"], color="gray", linestyle=":", label=f"COLMAP z={c['d_colmap']:.2f}")
        ax.axvline(c["d_glv"], color="#1e88e5", linestyle="--", label=f"GLV* d={c['d_glv']:.2f}")
        ax.set_title(f"{k} (N=64, R_ap=3.5)")
        ax.set_xlabel("Focal-plane distance d (COLMAP units)")
        ax.set_ylabel("Normalized focus score")
        ax.legend(fontsize=7)
    fig.suptitle("MR-18B Real Non-TEST Scenes — Automatic GLV vs. Classical Focus Curves", fontsize=11)
    fig.tight_layout()
    p2 = vis_dir / "mr18b_real_depth_focus_curves.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Visual side-by-side reconstructions on VALID/O6 viewpoint 0
    vp_o6 = next(v for v in viewpoints if v["scene"] == "O6")
    show_ids = ("R0_single_view", "A_fixed_ref_integral", "B_glv_opt_integral", "B3_glv_wide_ap_N96")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), dpi=140)
    for ax, cid in zip(axes, show_ids):
        cm = vp_o6["candidates"][cid]
        im = Image.open(cm["path"])
        ax.imshow(im, cmap="gray")
        for g in vp_o6["gt_boxes"]:
            x1, y1, x2, y2 = g.box
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.4, edgecolor="#00e676", facecolor="none"))
        ax.set_title(f"{cid}\nd={cm['d_used']:.2f} tx={cm['tx_deg']:+.1f} ty={cm['ty_deg']:+.1f}\nGLV={cm['glv']:.5f} N={cm['n_views']}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"MR-18B Real Reconstruction Comparison on Held-Out VALID/O6 ({vp_o6['ref_stem']}; Green = Native GT)", fontsize=11)
    fig.tight_layout()
    p3 = vis_dir / "mr18b_valid_o6_reconstruction_comparison.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Downstream Detector AP vs. Optical GLV across all 6 integral configurations
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)
    for model_name, col in (
        ("thermal_frozen_full_mvr", "#1e88e5"),
        ("thermal_lora_full_mvr", "#43a047"),
        ("thermal_yolo11s", "#fb8c00"),
        ("dino_unet_pseudo_mask_p16c7", "#8e24aa"),
    ):
        sub = [r for r in overall_rows if r["model"] == model_name and r["candidate_id"] in INTEGRAL_CANDIDATE_IDS]
        glvs = [r["mean_glv"] for r in sub]
        aps = [r["AP"] for r in sub]
        froc50 = [r["froc_iou50_at_0425"] for r in sub]
        lbl = model_name.replace("thermal_", "").replace("_pseudo_mask_p16c7", "")
        axes[0].scatter(glvs, aps, s=55, color=col, label=lbl)
        axes[1].scatter(glvs, froc50, s=55, color=col, label=lbl)
    axes[0].set_title("Downstream Ranked AP vs. Optical GLV (6 Integral Configs)")
    axes[0].set_xlabel("Mean Optical GLV = Var[X]")
    axes[0].set_ylabel("COCO AP (40 TRAIN+VALID viewpoints)")
    axes[0].legend(fontsize=8)
    axes[1].set_title("FROC IoU50@0.425 FP/img vs. Optical GLV")
    axes[1].set_xlabel("Mean Optical GLV = Var[X]")
    axes[1].set_ylabel("FROC Recall at <=0.425 FP/img")
    axes[1].legend(fontsize=8)
    fig.suptitle("MR-18B Core Hypothesis Test — Does Higher Optical Visibility (GLV) Improve Person Detection?", fontsize=11)
    fig.tight_layout()
    p4 = vis_dir / "mr18b_detector_ap_vs_optical_glv.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def update_workbook(
    source_wb: Path,
    dest_wb: Path,
    overall_rows: list[dict[str, Any]],
    loso_rows: list[dict[str, Any]],
) -> str:
    shutil.copy2(source_wb, dest_wb)
    wb = load_workbook(dest_wb)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(bold=True, color="FFFFFF")

    def add_sheet(name: str, rows: list[dict[str, Any]]) -> None:
        if name in wb.sheetnames:
            del wb[name]
        ws = wb.create_sheet(title=name)
        cols = list(rows[0].keys())
        ws.append(cols)
        for ci in range(1, len(cols) + 1):
            cell = ws.cell(row=1, column=ci)
            cell.fill = hdr_fill
            cell.font = hdr_font
        for r in rows:
            ws.append([r.get(c) for c in cols])

    add_sheet("MR18B VisibilityOpt", overall_rows)
    add_sheet("MR18B DetVsVis_LOSO", loso_rows)
    wb.save(dest_wb)
    return str(dest_wb)


def main() -> None:
    default_paths = ProjectPaths.from_environment()
    parser = argparse.ArgumentParser(description="MR-18 Stage 18B AOS automatic visibility optimization & 4-detector evaluation.")
    parser.add_argument("--raw-root", type=Path, default=default_paths.data / "aos/raw_lowres/RAW_lowresRGB")
    parser.add_argument("--integral-root", type=Path, default=default_paths.data / "aos/integral_images/Integral Images/data/SARAOS_thermal/AOS")
    parser.add_argument("--yolo-zip", type=Path, default=default_paths.data / "aos/downloads/YOLO.zip")
    parser.add_argument("--outputs-root", type=Path, default=default_paths.outputs)
    parser.add_argument("--output-dir", type=Path, default=default_paths.outputs / "mr18b_aos_visibility_optimization")
    parser.add_argument("--yolo-python", type=Path, default=default_paths.outputs.parent / ".venv-yolo/bin/python")
    parser.add_argument("--source-workbook", type=Path, default=default_paths.outputs / "mr03_wisard_stage_w0/LogXY_Benchmark_20261211_mr03_w0.xlsx")
    parser.add_argument("--viewpoints-per-scene", type=int, default=5)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--export-repo-benchmarks", type=Path, default=None)
    add_wandb_arguments(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output_dir}")

    # 1. Verify archive MD5 & all 4 checkpoint SHA-256 hashes
    yolo_md5 = verify_digest(args.yolo_zip, EXPECTED_YOLO_ZIP_MD5, "md5", "YOLO.zip")
    verified_ckpts: dict[str, dict[str, Any]] = {}
    for m_name, spec in MODEL_SPECS.items():
        p = args.outputs_root / spec["relative_output_path"]
        sha = verify_digest(p, spec["expected_sha256"], "sha256", m_name)
        verified_ckpts[m_name] = {**spec, "resolved_path": str(p), "sha256": sha}

    device = select_device(args.device)

    # 2. Initialize mandatory online W&B tracking BEFORE execution
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "mr18b_aos_visibility_optimization",
            group=tracking.group or "mr18b_aos_visibility_optimization",
            tags=(*tracking.tags, "mr-18b", "aos", "visibility-optimization", "glv", "thermal"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="mr18b_aos_visibility_optimization",
        ),
        config={
            "phase": "MR-18 Stage 18B",
            "date": "2026-12-11",
            "test_split_locked": True,
            "f0_excluded_as_protected_test": True,
            "non_test_scenes": [f"{sp}/{sc}" for sp, sc, _ in NON_TEST_SCENES],
            "viewpoints_per_scene": args.viewpoints_per_scene,
            "yolo_zip_md5": yolo_md5,
            "checkpoints": {k: v["sha256"] for k, v in verified_ckpts.items()},
            "device": str(device),
            "zero_retraining": True,
        },
        job_type="eval",
    )

    args.output_dir.mkdir(parents=True)

    # 3. Controlled synthetic 3D occluded light-field benchmark
    print("=== Part 1: Controlled Synthetic 3D Occluded Light-Field Benchmark ===", flush=True)
    syn_rows, syn_curves = run_synthetic_visibility_benchmark(device)
    print(f"  Completed {len(syn_rows)} synthetic optimization runs.", flush=True)

    # 4. Real TRAIN + VALID planar AOS reconstructions (40 viewpoints x 7 candidates)
    print("=== Part 2: Real TRAIN + VALID Planar AOS Reconstruction & GLV Optimization ===", flush=True)
    viewpoints, opt_rows, recon_meta = build_real_train_valid_reconstructions(
        args.raw_root,
        args.yolo_zip,
        args.output_dir,
        device,
        viewpoints_per_scene=args.viewpoints_per_scene,
    )
    official_items = load_official_released_integrals(args.integral_root)

    # Build unified image list for the 4 thermal detectors
    image_items: list[dict[str, Any]] = []
    for vp in viewpoints:
        for cand in RECON_CANDIDATES:
            cid = cand["id"]
            image_items.append(
                {
                    "key": f"{cid}|{vp['viewpoint_id']}",
                    "cand_id": cid,
                    "vp_id": vp["viewpoint_id"],
                    "path": vp["candidates"][cid]["path"],
                }
            )
    for oit in official_items:
        image_items.append(
            {
                "key": f"A0_official_released|{oit['viewpoint_id']}",
                "cand_id": "A0_official_released",
                "vp_id": oit["viewpoint_id"],
                "path": oit["path"],
            }
        )

    # 5. Run all 4 fixed thermal detectors across all 288 images
    print(f"=== Part 3: Running 4 Fixed Thermal Detectors on {len(image_items)} Images ===", flush=True)
    raw_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {}
    runtime_by_model: dict[str, dict[str, Any]] = {}
    for m_name in ("thermal_frozen_full_mvr", "thermal_lora_full_mvr"):
        pr, rt = run_dinov3_mvr_on_images(m_name, Path(verified_ckpts[m_name]["resolved_path"]), image_items, device)
        raw_preds[m_name] = pr
        runtime_by_model[m_name] = rt
        print(f"  {m_name}: {rt['ms_per_image']:.1f} ms/img", flush=True)

    y_pr, y_rt = run_yolo_on_images(args.yolo_python, Path(verified_ckpts["thermal_yolo11s"]["resolved_path"]), image_items, str(device), args.output_dir)
    raw_preds["thermal_yolo11s"] = y_pr
    runtime_by_model["thermal_yolo11s"] = y_rt
    print(f"  thermal_yolo11s: {y_rt['ms_per_image']:.1f} ms/img", flush=True)

    u_pr, u_rt = run_dino_unet_on_images(Path(verified_ckpts["dino_unet_pseudo_mask_p16c7"]["resolved_path"]), image_items, device)
    raw_preds["dino_unet_pseudo_mask_p16c7"] = u_pr
    runtime_by_model["dino_unet_pseudo_mask_p16c7"] = u_rt
    print(f"  dino_unet_pseudo_mask_p16c7: {u_rt['ms_per_image']:.1f} ms/img", flush=True)

    # 6. Aggregate evaluation across all 40 matched viewpoints + official 8-scene check
    gt_map = {vp["viewpoint_id"]: vp["gt_boxes"] for vp in viewpoints}
    all_ids = [vp["viewpoint_id"] for vp in viewpoints]
    empty_ids = [vp["viewpoint_id"] for vp in viewpoints if vp["is_empty"]]
    train_ids = [vp["viewpoint_id"] for vp in viewpoints if vp["split"] == "TRAIN"]
    valid_ids = [vp["viewpoint_id"] for vp in viewpoints if vp["split"] == "VALID"]
    pos_scenes = ["O1", "O2", "O3", "O4", "O5", "O6"]

    official_gt_map = {oit["viewpoint_id"]: oit["gt_boxes"] for oit in official_items}
    official_ids = [oit["viewpoint_id"] for oit in official_items]
    official_empty_ids = [oit["viewpoint_id"] for oit in official_items if oit["is_empty"]]

    overall_rows: list[dict[str, Any]] = []
    loso_rows: list[dict[str, Any]] = []
    glv_ap_corr_rows: list[dict[str, Any]] = []

    for m_name, spec in MODEL_SPECS.items():
        thr = float(spec["source_threshold"])
        preds_by_cand: dict[str, dict[str, list[EvaluationPrediction]]] = {}
        for cand in RECON_CANDIDATES:
            cid = cand["id"]
            pmap = {vp["viewpoint_id"]: raw_preds[m_name][f"{cid}|{vp['viewpoint_id']}"] for vp in viewpoints}
            preds_by_cand[cid] = pmap
            ev = evaluate_subset(all_ids, gt_map, pmap, thr, include_pycoco=True)
            ev_emp = evaluate_subset(empty_ids, gt_map, pmap, thr, include_pycoco=False)
            glvs = [vp["candidates"][cid]["glv"] for vp in viewpoints]
            nvars = [vp["candidates"][cid]["n_var"] for vp in viewpoints]
            overall_rows.append(
                {
                    "model": m_name,
                    "candidate_id": cid,
                    "eval_set": "matched_40_viewpoints_TRAIN_VALID",
                    "source_threshold": thr,
                    "mean_glv": round(float(np.mean(glvs)), 6),
                    "mean_n_var": round(float(np.mean(nvars)), 5),
                    "image_formation_ms": recon_meta["mean_overhead_ms"][cid],
                    **ev,
                    "empty_fp_per_image": ev_emp["fp_per_image"],
                    "detector_ms_per_image": round(runtime_by_model[m_name]["ms_per_image"], 2),
                    "peak_device_memory_mib": round(runtime_by_model[m_name]["peak_device_memory_mib"], 2),
                }
            )

        # Official 8-scene contextual reference
        off_pmap = {oit["viewpoint_id"]: raw_preds[m_name][f"A0_official_released|{oit['viewpoint_id']}"] for oit in official_items}
        ev_off = evaluate_subset(official_ids, official_gt_map, off_pmap, thr, include_pycoco=True)
        ev_off_emp = evaluate_subset(official_empty_ids, official_gt_map, off_pmap, thr, include_pycoco=False)
        overall_rows.append(
            {
                "model": m_name,
                "candidate_id": "A0_official_released",
                "eval_set": "official_8_scene_fpH0_reference",
                "source_threshold": thr,
                "mean_glv": None,
                "mean_n_var": None,
                "image_formation_ms": 0.0,
                **ev_off,
                "empty_fp_per_image": ev_off_emp["fp_per_image"],
                "detector_ms_per_image": round(runtime_by_model[m_name]["ms_per_image"], 2),
                "peak_device_memory_mib": round(runtime_by_model[m_name]["peak_device_memory_mib"], 2),
            }
        )

        # Correlation between optical GLV and detector AP across the 6 integral configurations
        int_rows = [r for r in overall_rows if r["model"] == m_name and r["candidate_id"] in INTEGRAL_CANDIDATE_IDS]
        glv_vec = np.array([r["mean_glv"] for r in int_rows], dtype=np.float64)
        ap_vec = np.array([r["AP"] for r in int_rows], dtype=np.float64)
        nvar_vec = np.array([r["mean_n_var"] for r in int_rows], dtype=np.float64)
        glv_ap_corr_rows.append(
            {
                "model": m_name,
                "pearson_r_glv_vs_AP": round(float(np.corrcoef(glv_vec, ap_vec)[0, 1]), 4) if np.std(ap_vec) > 1e-12 else 0.0,
                "pearson_r_nvar_vs_AP": round(float(np.corrcoef(nvar_vec, ap_vec)[0, 1]), 4) if np.std(ap_vec) > 1e-12 else 0.0,
                "best_glv_candidate": max(int_rows, key=lambda r: r["mean_glv"])["candidate_id"],
                "best_nvar_candidate": max(int_rows, key=lambda r: r["mean_n_var"])["candidate_id"],
                "best_AP_candidate": max(int_rows, key=lambda r: r["AP"])["candidate_id"],
            }
        )

        # Scene-disjoint calibration-only C_det_opt selection vs A_fixed_ref vs B_glv_opt:
        # (1) Official TRAIN (O1-O5, F8, F10) -> held-out VALID/O6
        best_tr_cid = max(
            INTEGRAL_CANDIDATE_IDS,
            key=lambda cid: evaluate_subset(train_ids, gt_map, preds_by_cand[cid], thr, include_pycoco=False)["AP"] or 0.0,
        )
        for tag, cid in (("A_fixed_ref", "A_fixed_ref_integral"), ("B_glv_opt", "B_glv_opt_integral"), ("C_det_opt_cal_selected", best_tr_cid)):
            ev_va = evaluate_subset(valid_ids, gt_map, preds_by_cand[cid], thr, include_pycoco=True)
            loso_rows.append(
                {
                    "protocol": "official_TRAIN7_to_VALID_O6",
                    "model": m_name,
                    "arm": tag,
                    "selected_candidate": cid,
                    "eval_AP": ev_va["AP"],
                    "eval_AP50": ev_va["AP50"],
                    "eval_AP75": ev_va["AP75"],
                    "eval_recall": ev_va["recall"],
                    "eval_fp_per_image": ev_va["fp_per_image"],
                    "eval_froc50_at_0425": ev_va["froc_iou50_at_0425"],
                }
            )

        # (2) 6-fold scene-disjoint LOSO over O1-O6
        fold_metrics: dict[str, list[dict[str, Any]]] = {"A_fixed_ref": [], "B_glv_opt": [], "C_det_opt_cal_selected": []}
        selected_cids_loso: list[str] = []
        for held_sc in pos_scenes:
            cal_ids = [vp["viewpoint_id"] for vp in viewpoints if vp["scene"] != held_sc]
            ev_ids = [vp["viewpoint_id"] for vp in viewpoints if vp["scene"] == held_sc]
            best_f_cid = max(
                INTEGRAL_CANDIDATE_IDS,
                key=lambda cid: evaluate_subset(cal_ids, gt_map, preds_by_cand[cid], thr, include_pycoco=False)["AP"] or 0.0,
            )
            selected_cids_loso.append(best_f_cid)
            for tag, cid in (("A_fixed_ref", "A_fixed_ref_integral"), ("B_glv_opt", "B_glv_opt_integral"), ("C_det_opt_cal_selected", best_f_cid)):
                fold_metrics[tag].append(evaluate_subset(ev_ids, gt_map, preds_by_cand[cid], thr, include_pycoco=True))

        for tag in ("A_fixed_ref", "B_glv_opt", "C_det_opt_cal_selected"):
            fms = fold_metrics[tag]
            loso_rows.append(
                {
                    "protocol": "LOSO_6fold_scene_disjoint",
                    "model": m_name,
                    "arm": tag,
                    "selected_candidate": "A_fixed_ref_integral" if tag == "A_fixed_ref" else ("B_glv_opt_integral" if tag == "B_glv_opt" else ",".join(sorted(set(selected_cids_loso)))),
                    "eval_AP": round(float(np.mean([x["AP"] for x in fms])), 4),
                    "eval_AP50": round(float(np.mean([x["AP50"] for x in fms])), 4),
                    "eval_AP75": round(float(np.mean([x["AP75"] for x in fms])), 4),
                    "eval_recall": round(float(np.mean([x["recall"] for x in fms])), 4),
                    "eval_fp_per_image": round(float(np.mean([x["fp_per_image"] for x in fms])), 4),
                    "eval_froc50_at_0425": round(float(np.mean([x["froc_iou50_at_0425"] for x in fms])), 4),
                }
            )

    # 7. Visualizations + 47-sheet cumulative workbook + online W&B tables & native charts
    vis_files = save_visualizations(syn_curves, recon_meta["depth_sweeps"], viewpoints, overall_rows, args.output_dir)
    dest_wb = args.output_dir / "LogXY_Benchmark_20261211_mr18b.xlsx"
    wb_path = update_workbook(args.source_workbook, dest_wb, overall_rows, loso_rows)

    matched_rows = [r for r in overall_rows if r["eval_set"] == "matched_40_viewpoints_TRAIN_VALID"]
    for r in matched_rows:
        pref = f"{r['model']}/{r['candidate_id']}"
        tracker.log(
            {
                f"{pref}/AP": r["AP"],
                f"{pref}/AP50": r["AP50"],
                f"{pref}/AP75": r["AP75"],
                f"{pref}/recall": r["recall"],
                f"{pref}/fp_per_image": r["fp_per_image"],
                f"{pref}/mean_glv": r["mean_glv"],
                f"{pref}/mean_n_var": r["mean_n_var"],
            }
        )

    tracker.log_table("mr18b_synthetic_benchmark", columns=list(syn_rows[0].keys()), rows=[[r[c] for c in syn_rows[0].keys()] for r in syn_rows])
    ov_cols = list(overall_rows[0].keys())
    tracker.log_table("mr18b_overall_detection_vs_visibility", columns=ov_cols, rows=[[r[c] for c in ov_cols] for r in overall_rows])
    loso_cols = list(loso_rows[0].keys())
    tracker.log_table("mr18b_scene_disjoint_A_vs_B_vs_C", columns=loso_cols, rows=[[r[c] for c in loso_cols] for r in loso_rows])
    corr_cols = list(glv_ap_corr_rows[0].keys())
    tracker.log_table("mr18b_glv_vs_ap_correlations", columns=corr_cols, rows=[[r[c] for c in corr_cols] for r in glv_ap_corr_rows])

    bar_rows = [
        [
            f"{r['model'].replace('thermal_', '').replace('_pseudo_mask_p16c7', '')}|{r['candidate_id'].split('_')[0]}",
            float(r["AP"] or 0.0),
            float(r["AP75"] or 0.0),
            float(r["recall"] or 0.0),
            float(r["fp_per_image"] or 0.0),
        ]
        for r in matched_rows
        if r["candidate_id"] in ("R0_single_view", "A_fixed_ref_integral", "B_glv_opt_integral", "B3_glv_wide_ap_N96")
    ]
    tbl_bar = tracker.log_table("mr18b_bar_summary", columns=["model_arm", "AP", "AP75", "recall", "fp_per_image"], rows=bar_rows)
    tracker.log_native_bar("mr18b_ap", tbl_bar, label="model_arm", value="AP", title="MR-18B AOS Visibility Opt — Ranked AP (40 TRAIN+VALID Viewpoints)")
    tracker.log_native_bar("mr18b_ap75", tbl_bar, label="model_arm", value="AP75", title="MR-18B AOS Visibility Opt — Ranked AP75")
    tracker.log_native_bar("mr18b_recall", tbl_bar, label="model_arm", value="recall", title="MR-18B AOS Visibility Opt — Locked Recall")
    tracker.log_native_bar("mr18b_fp", tbl_bar, label="model_arm", value="fp_per_image", title="MR-18B AOS Visibility Opt — Locked FP/image")

    tracker.update_summary(
        {
            "test_split_locked": True,
            "f0_excluded": True,
            "matched_viewpoints": len(viewpoints),
            "best_integral_AP": max(r["AP"] for r in matched_rows if r["candidate_id"] in INTEGRAL_CANDIDATE_IDS),
            "best_integral_AP75": max(r["AP75"] for r in matched_rows if r["candidate_id"] in INTEGRAL_CANDIDATE_IDS),
        }
    )
    wandb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
    tracker.finish()

    # 8. Save local & sanitized repo exports
    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        cols = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    write_csv(args.output_dir / "synthetic_visibility_benchmark.csv", syn_rows)
    write_csv(args.output_dir / "real_optimization_per_viewpoint.csv", opt_rows)
    write_csv(args.output_dir / "overall_detection_vs_visibility.csv", overall_rows)
    write_csv(args.output_dir / "scene_disjoint_A_vs_B_vs_C.csv", loso_rows)
    write_csv(args.output_dir / "glv_vs_ap_correlations.csv", glv_ap_corr_rows)

    aggregate = {
        "phase": "MR-18 Stage 18B",
        "date": "2026-12-11",
        "test_split_locked": True,
        "f0_excluded_as_protected_test": True,
        "yolo_zip_md5": yolo_md5,
        "checkpoints": {k: {fk: fv for fk, fv in v.items() if fk != "resolved_path"} for k, v in verified_ckpts.items()},
        "synthetic_benchmark": syn_rows,
        "image_formation_overhead_ms": recon_meta["mean_overhead_ms"],
        "detector_runtime": runtime_by_model,
        "overall_detection_vs_visibility": overall_rows,
        "scene_disjoint_A_vs_B_vs_C": loso_rows,
        "glv_vs_ap_correlations": glv_ap_corr_rows,
        "visualizations": [_sanitize_portable(Path(p), default_paths.data, default_paths.outputs) for p in vis_files],
        "workbook": _sanitize_portable(Path(wb_path), default_paths.data, default_paths.outputs),
        "wandb": wandb_meta,
    }
    (args.output_dir / "aggregate.json").write_text(json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.export_repo_benchmarks is not None:
        args.export_repo_benchmarks.mkdir(parents=True, exist_ok=True)
        (args.export_repo_benchmarks / "mr18b_aos_visibility_optimization_2026-12-11.json").write_text(
            json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        write_csv(args.export_repo_benchmarks / "mr18b_synthetic_benchmark_2026-12-11.csv", syn_rows)
        write_csv(args.export_repo_benchmarks / "mr18b_overall_detection_vs_visibility_2026-12-11.csv", overall_rows)
        write_csv(args.export_repo_benchmarks / "mr18b_scene_disjoint_A_vs_B_vs_C_2026-12-11.csv", loso_rows)

    print(
        json.dumps(
            {
                "wandb": wandb_meta,
                "workbook": aggregate["workbook"],
                "glv_vs_ap_correlations": glv_ap_corr_rows,
                "loso_summary": [r for r in loso_rows if r["protocol"] == "LOSO_6fold_scene_disjoint"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
