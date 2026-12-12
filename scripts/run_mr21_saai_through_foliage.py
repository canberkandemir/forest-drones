#!/usr/bin/env python3
"""MR-21: Synthetic Aperture Anomaly Imaging (SAAI) for Through-Foliage SAR Detection.

Executes all five stages of MR-21 without any model retraining, protected TEST access,
or unapproved downloads:
  Stage 1: Official Zenodo 7867080 SAAI archive audit, covariance conditioning audit,
           exact binary SAAI reproduction + Methods A–E, and unannotated RGB diagnostics.
  Stage 2: Controlled synthetic 3D AOS SAAI benchmark (RGB & thermal, 30/55/75% density,
           shaded vs. sunlit, non-person anomalous objects, empty forests, pose errors).
  Stage 3: Real calibrated AOS TRAIN+VALID (40 viewpoints, 192 confirmed person GTs +
           empty F8/F10; TEST strictly locked) comparing Approaches 1–7 across all 6
           verified thermal models against EXACT canonical MR-25 (MR-26B-verified FP32,
           scale=0.65, feasibility-aware exact atomic LOSO calibration) PLUS Approach 8
           (anomaly-guided selective SAHI tiling) on POP cal200 -> dev200.
  Stage 4: Non-TEST ForestBelongings (phase10d_development, 214 RGB images) confusion
           analysis strictly separating confirmed person boxes from non-person belongings
           (clothes, bag, hat, shoes, gloves, etc).
  Stage 5: 8 programmatic local PNG visualizations, 65-sheet cumulative benchmark workbook
           (extending MR-26B's 63-sheet workbook), sanitized repo CSV/JSON exports, and
           mandatory online W&B aggregate-only tracking with native bar charts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import resource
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

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forestpersons import aos_visibility as av
from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.mr21_saai import (
    SAAI_CONDITIONS,
    SAAI_DENSITIES,
    apply_saai_candidate_rescue,
    apply_saai_confidence_reranking,
    assert_mr21_split_allowed,
    audit_saai_archive,
    binarize_rx_map,
    compute_rx_map_conditioned,
    compute_saai_methods_multiview,
    extract_saai_proposals,
    load_saai_scene_from_zip,
    minmax_normalize_map,
    robust_normalize_anomaly_map,
    run_synthetic_saai_benchmark_suite,
    select_saai_guided_tiles,
    verify_saai_proposals_with_supervised,
)
from forestpersons.mr25_multiview_fusion import (
    fuse_projected_detections,
    project_multiview_detections,
)
from forestpersons.mr26_adaptive_postproc import (
    evaluate_predictions_with_size_and_visibility,
    extract_components_with_stats,
    filter_candidates_to_predictions,
)
from forestpersons.mr26b_reconciliation_sahi import (
    MR25_EXACT_MODEL_PARAMS,
    compute_tile_grid,
    merge_tile_box_detections,
    scale_min_area_for_grid,
    select_atomic_threshold_with_feasibility,
)
from forestpersons.paths import ProjectPaths
from scripts.run_mr20b_through_foliage_tracking import (
    RGB_DETECTOR_SPECS,
    _run_mvr_rgb_on_images,
    _run_yolo_rgb_on_images,
)
from scripts.run_mr25_geometric_multiview_detection import MODEL_SPECS as MR25_ALL_MODEL_SPECS
from scripts.run_mr26b_reconciliation_and_sahi import (
    MODEL_SPECS as DINO_UNET_SPECS,
    _eval_aos_loso_and_o6,
    _infer_batch_all_three,
    _load_aos_40vp_context,
    _load_shared_decoders,
    _parse_pop_altitude_and_seq,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(r) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 1)


def _peak_dev_mib(device: torch.device) -> float:
    try:
        if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            return round(float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0), 1)
        if device.type == "cuda":
            return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return 0.0


def _clear_mem(device: torch.device) -> None:
    gc.collect()
    try:
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def _resolve_device(dev_str: str) -> torch.device:
    if dev_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev_str)


# ---------------------------------------------------------------------------
# Stage 1: Official Zenodo 7867080 Audit, Covariance Conditioning & RGB Diagnostics
# ---------------------------------------------------------------------------


def run_stage1_zenodo_saai(
    data_root: Path,
    out_dir: Path,
    yolo_python: Path,
    device: torch.device,
) -> dict[str, Any]:
    zip_path = data_root / "data" / "saai" / "Data.zip"
    print(f"\n[MR-21 Stage 1] Auditing official Zenodo 7867080 archive: {zip_path.name} ...", flush=True)
    audit = audit_saai_archive(zip_path, verify_hashes=True)
    print(
        f"  size={audit['size_bytes']} match={audit['size_matches_official']} "
        f"md5_match={audit['md5_matches_official']} crc_ok={audit['zip_crc_ok']} "
        f"scenarios={audit['num_scenarios']} thermal={audit['has_thermal_images']} "
        f"poses={audit['has_camera_poses']} gt_masks={audit['has_target_gt_masks']}",
        flush=True,
    )

    cov_rows: list[dict[str, Any]] = []
    repro_rows: list[dict[str, Any]] = []
    rgb_diag_items: list[tuple[str, np.ndarray]] = []
    vis_bundle: dict[str, Any] = {}

    for cond in SAAI_CONDITIONS:
        for dens in SAAI_DENSITIES:
            sc = load_saai_scene_from_zip(zip_path, cond, dens)
            sid = sc["scenario_id"]
            singles = sc["single_images"]
            mid_idx = len(singles) // 2
            ref_rgb = singles[mid_idx]
            int_rgb = sc["official_integral"]

            # 1a. Covariance conditioning audit across eps in {0, 1e-6, 1e-3, 1e-2}
            for eps in (0.0, 1e-6, 1e-3, 1e-2):
                _, d_s = compute_rx_map_conditioned(ref_rgb, mode="rgb_3d", reg_eps=eps)
                _, d_i = compute_rx_map_conditioned(int_rgb, mode="rgb_3d", reg_eps=eps)
                cov_rows.append(
                    {
                        "scenario": sid,
                        "condition": cond,
                        "density": sc["density_trees_per_ha"],
                        "reg_eps": eps,
                        "single_eig_min": round(d_s["eig_min_raw"], 7),
                        "single_cond_raw": round(d_s["cond_raw"], 2) if math.isfinite(d_s["cond_raw"]) else "inf",
                        "single_cond_reg": round(d_s["cond_reg"], 2),
                        "integral_eig_min": round(d_i["eig_min_raw"], 7),
                        "integral_cond_raw": round(d_i["cond_raw"], 2) if math.isfinite(d_i["cond_raw"]) else "inf",
                        "integral_cond_reg": round(d_i["cond_reg"], 2),
                    }
                )

            # 1b. Reproduce Methods A-E directly on the 10 pre-aligned simulated RGB views
            # Note: Zenodo 7867080 provides pre-warped single_images without camera poses, so
            # exact binary SAAI averages the 10 per-view binary RX maps directly.
            t0 = time.perf_counter()
            rx_ref, _ = compute_rx_map_conditioned(ref_rgb, mode="rgb_3d", reg_eps=1e-3)
            rx_int, _ = compute_rx_map_conditioned(int_rgb, mode="rgb_3d", reg_eps=1e-3)
            bin_list, cont_list, rob_list = [], [], []
            for im in singles:
                rm, _ = compute_rx_map_conditioned(im, mode="rgb_3d", reg_eps=1e-3)
                bm, _ = binarize_rx_map(rm, method="quantile", quantile=0.985)
                bin_list.append(bm)
                cont_list.append(minmax_normalize_map(rm, p_hi=99.9))
                rob_list.append(robust_normalize_anomaly_map(rm, z_cap=12.0))
            saai_bin_repro = np.mean(np.stack(bin_list, axis=0), axis=0).astype(np.float32)
            saai_cont_repro = minmax_normalize_map(np.mean(np.stack(cont_list, axis=0), axis=0), p_hi=99.9)
            saai_rob_repro = minmax_normalize_map(np.mean(np.stack(rob_list, axis=0), axis=0), p_hi=99.9)
            saai_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            off_saai = sc["official_saai"]
            off_ad_int = sc["official_ad_on_integral"]
            off_rx_mean = np.mean(np.stack(sc["official_rx_images"], axis=0), axis=0)

            # Compare peak-to-background SNR proxy (p99.9 / (p50 + 1e-4)) & high-anomaly area fraction (>0.5)
            def _map_stats(m: np.ndarray) -> tuple[float, float, float]:
                p999 = float(np.percentile(m, 99.9))
                med = float(np.median(m))
                std = float(np.std(m))
                pbr = (p999 - med) / max(std, 1e-4)
                area_hi = float(np.mean(m >= 0.5))
                corr_off = float(np.corrcoef(m.ravel(), off_saai.ravel())[0, 1]) if std > 1e-6 and float(np.std(off_saai)) > 1e-6 else 0.0
                return round(pbr, 3), round(area_hi, 5), round(corr_off, 4)

            maps_s = {
                "official_AD_on_integral": off_ad_int,
                "official_SAAI": off_saai,
                "official_mean_Rx_exact": off_rx_mean,
                "A_single_rx": robust_normalize_anomaly_map(rx_ref, z_cap=12.0),
                "B_integral_then_rx": robust_normalize_anomaly_map(rx_int, z_cap=12.0),
                "C_binary_rx_then_integrate": saai_bin_repro,
                "D_continuous_rx_then_integrate": saai_cont_repro,
                "E_robust_saai_no_pose": saai_rob_repro,
            }
            for mname, mmap in maps_s.items():
                pbr, area_hi, corr_off = _map_stats(mmap)
                repro_rows.append(
                    {
                        "scenario": sid,
                        "condition": cond,
                        "density": sc["density_trees_per_ha"],
                        "method": mname,
                        "peak_to_bg_z": pbr,
                        "frac_pixels_ge_05": area_hi,
                        "corr_with_official_saai": corr_off,
                        "repro_latency_ms": saai_ms if mname.startswith(("C_", "D_", "E_")) else 0.0,
                    }
                )

            # Queue single & integral uint8 images for unannotated RGB detector diagnostics
            rgb_diag_items.append((f"{sid}__single", (np.clip(ref_rgb, 0, 1) * 255).astype(np.uint8)))
            rgb_diag_items.append((f"{sid}__integral", (np.clip(int_rgb, 0, 1) * 255).astype(np.uint8)))

            if cond == "cloudy":
                vis_bundle[dens] = {
                    "single": ref_rgb,
                    "integral": int_rgb,
                    "off_ad_int": off_ad_int,
                    "off_saai": off_saai,
                    "repro_C": saai_bin_repro,
                    "repro_D": saai_cont_repro,
                    "repro_E": saai_rob_repro,
                }

    # 1c. Run verified RGB detectors as unannotated diagnostics on Zenodo 7867080 simulated RGB
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rgb_diag_rows: list[dict[str, Any]] = []
    rgb_ckpt_hashes: dict[str, str] = {}
    for mkey, spec in RGB_DETECTOR_SPECS.items():
        ck_path = data_root / spec["rel_path"]
        h = _sha256_file(ck_path)
        if not h.startswith(spec["expected_sha256_prefix"]):
            raise RuntimeError(f"Checksum mismatch for {mkey}: {h}")
        rgb_ckpt_hashes[mkey] = h
        if spec["kind"] == "yolo11s":
            preds_map, lat_ms = _run_yolo_rgb_on_images(yolo_python, ck_path, rgb_diag_items, cache_dir / f"zenodo_{mkey}.json")
        else:
            preds_map, lat_ms, _ = _run_mvr_rgb_on_images(ck_path, rgb_diag_items, device, cache_dir / f"zenodo_{mkey}.json")
        src_thr = float(spec["source_thr"])
        for key, _ in rgb_diag_items:
            sid, view_type = key.split("__")
            dets = preds_map.get(key, [])
            above = [d for d in dets if float(d["confidence"]) >= src_thr]
            max_c = max((float(d["confidence"]) for d in dets), default=0.0)
            rgb_diag_rows.append(
                {
                    "scenario": sid,
                    "view_type": view_type,
                    "model": mkey,
                    "source_thr": src_thr,
                    "num_dets_at_src_thr": len(above),
                    "max_conf": round(max_c, 4),
                    "latency_ms": round(lat_ms, 2),
                }
            )
    _clear_mem(device)
    print(f"  Stage 1 complete: {len(cov_rows)} cov rows, {len(repro_rows)} repro rows, {len(rgb_diag_rows)} unannotated RGB diag rows.", flush=True)
    return {
        "audit": audit,
        "cov_rows": cov_rows,
        "repro_rows": repro_rows,
        "rgb_diag_rows": rgb_diag_rows,
        "rgb_ckpt_hashes": rgb_ckpt_hashes,
        "vis_bundle": vis_bundle,
    }


# ---------------------------------------------------------------------------
# Stage 3A: Real Calibrated AOS TRAIN+VALID — Exact MR-25 vs Approaches 1–7
# ---------------------------------------------------------------------------


def _load_mr25_cached_preds(data_root: Path, mr25_model_key: str) -> dict[str, Any]:
    p = data_root / "outputs" / "mr25_geometric_multiview_detection" / "pred_cache" / f"{mr25_model_key}.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing exact MR-25 pred cache: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _compute_recovered_lost_tps(
    vp_list: list[dict[str, Any]],
    base_preds: dict[str, list[EvaluationPrediction]],
    cand_preds: dict[str, list[EvaluationPrediction]],
    base_thr: float,
    cand_thr: float,
    iou_thr: float = 0.25,
) -> dict[str, int]:
    """Count exact GT IDs recovered and lost relative to baseline at their operating thresholds."""

    from forestpersons.evaluation import _match_predictions_at_iou

    rec_n = 0
    lost_n = 0
    both_n = 0
    neither_n = 0
    for v in vp_list:
        if v["is_empty"]:
            continue
        vid = v["vp_id"]
        gts = v["gts"]
        bp = [p for p in base_preds.get(vid, []) if p.confidence >= base_thr]
        cp = [p for p in cand_preds.get(vid, []) if p.confidence >= cand_thr]
        b_hit = {mgt.annotation_id for _, mgt, _ in _match_predictions_at_iou(gts, bp, iou_thr) if mgt is not None}
        c_hit = {mgt.annotation_id for _, mgt, _ in _match_predictions_at_iou(gts, cp, iou_thr) if mgt is not None}
        for g in gts:
            hb = g.annotation_id in b_hit
            hc = g.annotation_id in c_hit
            if hb and hc:
                both_n += 1
            elif (not hb) and hc:
                rec_n += 1
            elif hb and (not hc):
                lost_n += 1
            else:
                neither_n += 1
    return {"both_tp": both_n, "recovered_tp": rec_n, "lost_tp": lost_n, "missed_both": neither_n}


def run_stage3a_aos_approaches_1_to_7(data_root: Path) -> dict[str, Any]:
    """Compare Approaches 1–7 on real AOS TRAIN+VALID (40 viewpoints, 192 GTs, TEST locked)."""

    assert_mr21_split_allowed("aos_train_valid")
    print("\n[MR-21 Stage 3A] Loading real AOS 40-viewpoint TRAIN+VALID context ...", flush=True)
    vp_list, frame_u8, K = _load_aos_40vp_context(data_root)
    print(f"  Loaded {len(vp_list)} viewpoints, {sum(len(v['gts']) for v in vp_list)} confirmed person GTs.", flush=True)

    # 3A.1: Compute thermal SAAI maps A–E on all 40 viewpoints (measuring exact latency)
    saai_by_vp_hot: dict[str, dict[str, np.ndarray]] = {}
    saai_by_vp_abs: dict[str, dict[str, np.ndarray]] = {}
    integral_by_vp: dict[str, np.ndarray] = {}
    saai_times_ms: list[float] = []
    for v in vp_list:
        vid = v["vp_id"]
        sc = v["scene"]
        v_idxs = v["view_indices"]
        ref_local = v_idxs.index(v["ref_idx"])
        imgs_v = [frame_u8[f"{sc}:{vi:04d}"].astype(np.float32) / 255.0 for vi in v_idxs]
        Ms_v = [v["orig_Ms"][vi] for vi in v_idxs]

        t0 = time.perf_counter()
        out_hot = compute_saai_methods_multiview(
            imgs_v,
            Ms_v,
            K,
            ref_local_idx=ref_local,
            distance_d=v["d_opt"],
            tilt_x_deg=v["tx_opt"],
            tilt_y_deg=v["ty_opt"],
            rx_mode="thermal_1d_hot",
            reg_eps=1e-3,
            binary_quantile=0.985,
            baseline_length_scale=0.65,
        )
        saai_times_ms.append((time.perf_counter() - t0) * 1000.0)
        saai_by_vp_hot[vid] = out_hot["maps"]
        integral_by_vp[vid] = out_hot["integral_image"]

        out_abs = compute_saai_methods_multiview(
            imgs_v,
            Ms_v,
            K,
            ref_local_idx=ref_local,
            distance_d=v["d_opt"],
            tilt_x_deg=v["tx_opt"],
            tilt_y_deg=v["ty_opt"],
            rx_mode="thermal_1d_abs",
            reg_eps=1e-3,
            binary_quantile=0.985,
            baseline_length_scale=0.65,
        )
        saai_by_vp_abs[vid] = out_abs["maps"]

    saai_mean_ms = round(float(np.mean(saai_times_ms)), 2)
    print(f"  Computed 5-method thermal SAAI maps across 40 viewpoints ({saai_mean_ms} ms/viewpoint).", flush=True)

    # 3A.2: Approach 4 — Pure SAAI anomaly alerts alone (zero supervised detector)
    approach_rows: list[dict[str, Any]] = []
    saai_alert_preds_cache: dict[str, dict[str, list[EvaluationPrediction]]] = {}
    for rx_label, sdict in [("thermal_1d_hot", saai_by_vp_hot), ("thermal_1d_abs", saai_by_vp_abs)]:
        for mname in (
            "A_single_rx",
            "B_integral_then_rx",
            "C_binary_rx_then_integrate",
            "D_continuous_rx_then_integrate",
            "E_robust_diversity_weighted_saai",
        ):
            preds_vp: dict[str, list[EvaluationPrediction]] = {}
            for v in vp_list:
                vid = v["vp_id"]
                smap = sdict[vid][mname]
                # Use low extraction floor (0.15) so atomic calibration & FROC cover full ranked range
                preds_vp[vid] = extract_saai_proposals(
                    smap, image_id=vid, prob_thr=0.15, min_area=10, max_area=4000, score_agg="p90", pad_px=3.0, max_proposals=80
                )
            if rx_label == "thermal_1d_hot":
                saai_alert_preds_cache[mname] = preds_vp
            for bud in (0.425, 0.30):
                ev = _eval_aos_loso_and_o6(vp_list, preds_vp, fp_budget=bud, use_coarse_mr26_grid=False)
                approach_rows.append(
                    {
                        "model": f"pure_saai_{rx_label}",
                        "approach": f"4_saai_alone_{mname}",
                        "fp_budget": bud,
                        "overhead_ms_vp": saai_mean_ms,
                        **ev,
                        "recovered_tp": 0,
                        "lost_tp": 0,
                    }
                )

    # 3A.3: Evaluate all 6 verified thermal models on Approaches 1, 2, 3 (EXACT MR-25), 5, 6, 7
    model_order = [
        "dino_unet_pseudo_16c7",
        "dino_unet_box_16c7",
        "mr23_arm_c_pseudo",
        "thermal_frozen_full_mvr",
        "thermal_lora_full_mvr",
        "thermal_yolo11s",
    ]
    per_scene_rows: list[dict[str, Any]] = []
    qual_aos_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {}

    for mkey in model_order:
        spec = MR25_ALL_MODEL_SPECS[mkey]
        cache = _load_mr25_cached_preds(data_root, mkey)
        src_map = cache["src"]
        base_map = cache["base"]
        conf_floor = float(spec["conf_floor"])
        rescue_thr = float(spec["rescue_thr"])
        det_ms_per_img = float(cache["runtime"]["ms_per_image"])

        # Approach 1: Supervised single-view (R0_single_view)
        p1_single: dict[str, list[EvaluationPrediction]] = {}
        # Approach 2: Supervised integral-image (U_glv_N32_R35_mm)
        p2_integral: dict[str, list[EvaluationPrediction]] = {}
        # Approach 3: EXACT canonical MR-25 geometric detection fusion (MR-26B-verified settings!)
        p3_mr25: dict[str, list[EvaluationPrediction]] = {}
        # Auxiliary pool of sub-threshold projected + integral detections for Approach 6 rescue
        aux_pool_by_vp: dict[str, list[EvaluationPrediction]] = {}

        t_mr25_0 = time.perf_counter()
        for v in vp_list:
            vid = v["vp_id"]
            sc = v["scene"]
            p1_single[vid] = [
                EvaluationPrediction(vid, [float(b[0]), float(b[1]), float(b[2]), float(b[3])], float(b[4]))
                for b in base_map.get(f"R0_single_view:{vid}", [])
            ]
            p2_integral[vid] = [
                EvaluationPrediction(vid, [float(b[0]), float(b[1]), float(b[2]), float(b[3])], float(b[4]))
                for b in base_map.get(f"U_glv_N32_R35_mm:{vid}", [])
            ]

            # Exact canonical MR-25 projection & fusion
            per_view_src: dict[int, list[EvaluationPrediction]] = {}
            for vi in v["view_indices"]:
                raw_dets = src_map.get(f"{sc}:{vi:04d}", [])
                per_view_src[vi] = [
                    EvaluationPrediction(
                        image_id=f"{sc}:{vi:04d}",
                        box=[float(d[0]), float(d[1]), float(d[2]), float(d[3])],
                        confidence=float(d[4]),
                    )
                    for d in raw_dets
                    if float(d[4]) >= conf_floor
                ]
            projs = project_multiview_detections(
                per_view_src,
                v["view_indices"],
                v["orig_Ms"],
                v["ref_idx"],
                K,
                distance_d=v["d_opt"],
                tilt_x_deg=v["tx_opt"],
                tilt_y_deg=v["ty_opt"],
                projection_mode="center_scale",
                source_conf_floor=conf_floor,
            )
            p3_mr25[vid], _ = fuse_projected_detections(
                projs,
                image_id=vid,
                method="F_mv_consensus",
                all_view_indices=v["view_indices"],
                extrinsics_m3x4=v["orig_Ms"],
                ref_index=v["ref_idx"],
                K=K,
                distance_d=v["d_opt"],
                tilt_x_deg=v["tx_opt"],
                tilt_y_deg=v["ty_opt"],
                assoc_iou=0.25,
                center_dist_px=18.0,
                baseline_length_scale=0.65,
                min_distinct_views=2,
                single_view_rescue_conf=rescue_thr,
            )
            # Candidate pool for Approach 6: integral detections + relaxed projected WBF (no consensus gate)
            relaxed_proj, _ = fuse_projected_detections(
                projs,
                image_id=vid,
                method="E_proj_wbf",
                all_view_indices=v["view_indices"],
                extrinsics_m3x4=v["orig_Ms"],
                ref_index=v["ref_idx"],
                K=K,
                distance_d=v["d_opt"],
                tilt_x_deg=v["tx_opt"],
                tilt_y_deg=v["ty_opt"],
                assoc_iou=0.25,
                center_dist_px=18.0,
                baseline_length_scale=0.65,
                min_distinct_views=1,
                single_view_rescue_conf=conf_floor,
            )
            aux_pool_by_vp[vid] = p2_integral[vid] + relaxed_proj
        mr25_fusion_ms = round((time.perf_counter() - t_mr25_0) * 1000.0 / max(len(vp_list), 1), 2)

        # Approach 5: SAAI-assisted confidence ranking on exact MR-25 (boost_only=True, never drops low-SAAI people!)
        # Evaluate alpha=0.15 with strongest continuous SAAI (D_continuous_rx_then_integrate) & binary SAAI (C)
        p5_rerank_d: dict[str, list[EvaluationPrediction]] = {}
        p5_rerank_c: dict[str, list[EvaluationPrediction]] = {}
        # Approach 6: SAAI-assisted high-confidence candidate rescue layered non-destructively onto exact MR-25
        p6_rescue_d: dict[str, list[EvaluationPrediction]] = {}
        # Approach 7: SAAI-guided region proposals verified by supervised pool
        p7_prop_verify: dict[str, list[EvaluationPrediction]] = {}

        for v in vp_list:
            vid = v["vp_id"]
            smap_d = saai_by_vp_hot[vid]["D_continuous_rx_then_integrate"]
            smap_c = saai_by_vp_hot[vid]["C_binary_rx_then_integrate"]
            p5_rerank_d[vid] = apply_saai_confidence_reranking(p3_mr25[vid], smap_d, alpha=0.15, agg="p90", boost_only=True)
            p5_rerank_c[vid] = apply_saai_confidence_reranking(p3_mr25[vid], smap_c, alpha=0.15, agg="p90", boost_only=True)
            p6_rescue_d[vid] = apply_saai_candidate_rescue(
                p3_mr25[vid],
                aux_pool_by_vp[vid],
                smap_d,
                saai_thr=0.45,
                min_cand_conf=max(conf_floor, 0.35 * rescue_thr),
                rescue_blend=0.35,
                dedup_iou=0.30,
                agg="p90",
            )
            props_d = saai_alert_preds_cache["D_continuous_rx_then_integrate"][vid]
            sup_pool = p3_mr25[vid] + p2_integral[vid] + p1_single[vid]
            p7_prop_verify[vid] = verify_saai_proposals_with_supervised(props_d, sup_pool, match_iou=0.15, saai_weight=0.20)

        if mkey == "dino_unet_pseudo_16c7":
            qual_aos_preds = {
                "single": p1_single,
                "integral": p2_integral,
                "exact_mr25": p3_mr25,
                "saai_alone_D": saai_alert_preds_cache["D_continuous_rx_then_integrate"],
                "saai_rerank": p5_rerank_d,
                "saai_rescue": p6_rescue_d,
            }

        # Evaluate exact MR-25 first to get baseline selected threshold for recovered/lost TP audit
        base_ev_0425 = _eval_aos_loso_and_o6(vp_list, p3_mr25, fp_budget=0.425, use_coarse_mr26_grid=False)
        base_thr_0425 = float(base_ev_0425["median_sel_thr"])

        approaches_map = [
            ("1_sup_single_view", p1_single, round(det_ms_per_img, 2)),
            ("2_sup_integral", p2_integral, round(det_ms_per_img + 18.0, 2)),
            ("3_exact_mr25", p3_mr25, round(det_ms_per_img * 16.0 + mr25_fusion_ms, 2)),
            ("5a_saai_D_rerank_mr25", p5_rerank_d, round(det_ms_per_img * 16.0 + mr25_fusion_ms + saai_mean_ms, 2)),
            ("5b_saai_C_rerank_mr25", p5_rerank_c, round(det_ms_per_img * 16.0 + mr25_fusion_ms + saai_mean_ms, 2)),
            ("6_saai_D_rescue_mr25", p6_rescue_d, round(det_ms_per_img * 16.0 + mr25_fusion_ms + saai_mean_ms, 2)),
            ("7_saai_D_prop_sup_verify", p7_prop_verify, round(det_ms_per_img * 2.0 + saai_mean_ms, 2)),
        ]
        for app_name, pdict, lat_ms in approaches_map:
            for bud in (0.425, 0.30):
                ev = _eval_aos_loso_and_o6(vp_list, pdict, fp_budget=bud, use_coarse_mr26_grid=False)
                rl = _compute_recovered_lost_tps(
                    vp_list, p3_mr25, pdict, base_thr_0425, float(ev["median_sel_thr"]), iou_thr=0.25
                ) if abs(bud - 0.425) < 1e-6 else {"recovered_tp": 0, "lost_tp": 0}
                approach_rows.append(
                    {
                        "model": mkey,
                        "approach": app_name,
                        "fp_budget": bud,
                        "overhead_ms_vp": lat_ms,
                        **ev,
                        "recovered_tp": int(rl["recovered_tp"]),
                        "lost_tp": int(rl["lost_tp"]),
                    }
                )

        # Per-scene LOSO breakdown for 3_exact_mr25 vs 5a_saai_D_rerank_mr25 vs 6_saai_D_rescue_mr25 (budget 0.425)
        if mkey in ("dino_unet_pseudo_16c7", "mr23_arm_c_pseudo", "thermal_frozen_full_mvr", "thermal_yolo11s"):
            gt_by_vp = {v["vp_id"]: v["gts"] for v in vp_list}
            person_scenes = sorted({v["scene"] for v in vp_list if not v["is_empty"]})
            for app_name, pdict in [
                ("3_exact_mr25", p3_mr25),
                ("5a_saai_D_rerank_mr25", p5_rerank_d),
                ("6_saai_D_rescue_mr25", p6_rescue_d),
                ("4_saai_alone_D", saai_alert_preds_cache["D_continuous_rx_then_integrate"]),
            ]:
                for held in person_scenes:
                    cal_ids = [v["vp_id"] for v in vp_list if v["scene"] != held]
                    ev_ids = [v["vp_id"] for v in vp_list if v["scene"] == held]
                    cal = select_atomic_threshold_with_feasibility(
                        cal_image_ids=cal_ids, gt_by_image=gt_by_vp, preds_by_image=pdict, fp_budget=0.425, iou_thr=0.25
                    )
                    thr = float(cal["threshold"])
                    ev_gts = [g for iid in ev_ids for g in gt_by_vp[iid]]
                    ev_op = [p for iid in ev_ids for p in pdict.get(iid, []) if p.confidence >= thr]
                    s = evaluate_predictions_with_size_and_visibility(
                        ground_truth=ev_gts,
                        predictions_operating=ev_op,
                        predictions_ranked=ev_op,
                        image_ids=ev_ids,
                        source_size_by_image={iid: (512, 512) for iid in ev_ids},
                    )
                    per_scene_rows.append(
                        {
                            "model": mkey,
                            "approach": app_name,
                            "scene": held,
                            "num_gt": len(ev_gts),
                            "cal_thr": round(thr, 6),
                            "feasible": bool(cal["feasible_non_trivial"]),
                            "R25": round(float(s["R25"]), 4),
                            "FP25": round(float(s["FP25_img"]), 4),
                            "R50": round(float(s["R50"]), 4),
                        }
                    )

    print("\n[MR-21 Stage 3A] Real AOS Summary (Budget <= 0.425):", flush=True)
    for r in [x for x in approach_rows if abs(x["fp_budget"] - 0.425) < 1e-6]:
        if r["model"].startswith("pure_saai_thermal_1d_abs"):
            continue
        print(
            f"  {r['model']:26s} {r['approach']:28s} | LOSO R25={r['loso_R25']:.4f} FP25={r['loso_FP25']:.4f} "
            f"R50={r['loso_R50']:.4f} | FROC25={r['pooled_FROC25_0425']:.4f} AP25={r['pooled_AP25']:.4f} "
            f"| empFP={r['empty_FP_at_sel_thr']:.3f} infeas={r['infeasible_folds']} rec/lost=+{r['recovered_tp']}/-{r['lost_tp']}",
            flush=True,
        )

    return {
        "vp_list": vp_list,
        "frame_u8": frame_u8,
        "integral_by_vp": integral_by_vp,
        "saai_by_vp_hot": saai_by_vp_hot,
        "approach_rows": approach_rows,
        "per_scene_rows": per_scene_rows,
        "qual_aos_preds": qual_aos_preds,
        "saai_mean_ms": saai_mean_ms,
    }


# ---------------------------------------------------------------------------
# Stage 3B: Approach 8 — Anomaly-Guided Selective SAHI Tiling on POP cal200 -> dev200
# ---------------------------------------------------------------------------


def run_stage3b_selective_sahi_pop(
    data_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Compare full-frame, full 2x2/3x3 SAHI, and anomaly-guided selective top-k SAHI on POP."""

    assert_mr21_split_allowed("pop_calibration200")
    assert_mr21_split_allowed("pop_development200")
    print("\n[MR-21 Stage 3B] Running Approach 8 (Anomaly-Guided Selective SAHI) on POP cal200 -> dev200 ...", flush=True)

    pop_val_root = data_root / "data" / "pop_song_2024" / "extracted" / "POP" / "val"
    man_root = data_root / "data" / "pop_song_2024" / "phase16a5_adaptation_20261126_v2" / "manifests"
    coco = json.loads((pop_val_root / "Annotations" / "val.json").read_text(encoding="utf-8"))
    im_by_id = {int(im["id"]): im for im in coco["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    splits: dict[str, dict[str, Any]] = {}
    for skey, mname in [("cal", "calibration200"), ("eval", "development200")]:
        man = json.loads((man_root / f"{mname}.json").read_text(encoding="utf-8"))
        ids = [int(it["image_id"]) for it in man["images"]]
        imgs_u8, src_sizes, alt_by_id = {}, {}, {}
        gts, gt_by_img = [], defaultdict(list)
        for iid in ids:
            fn = str(im_by_id[iid]["file_name"])
            _, alt_s = _parse_pop_altitude_and_seq(fn)
            alt_by_id[iid] = alt_s
            arr = np.asarray(Image.open(pop_val_root / "JPEGImages" / fn).convert("L"), dtype=np.uint8)
            imgs_u8[iid] = arr
            src_sizes[iid] = (arr.shape[1], arr.shape[0])
            for a in anns_by_img.get(iid, []):
                x, y, w, h = map(float, a["bbox"])
                if w > 0 and h > 0:
                    g = EvaluationGroundTruth(iid, int(a["id"]), [x, y, x + w, y + h])
                    gts.append(g)
                    gt_by_img[iid].append(g)
        splits[skey] = {
            "ids": ids,
            "imgs_u8": imgs_u8,
            "src_sizes": src_sizes,
            "alt_by_id": alt_by_id,
            "gts": gts,
            "gt_by_img": dict(gt_by_img),
            "empty_ids": {iid for iid in ids if not gt_by_img.get(iid)},
        }

    all_ids = splits["cal"]["ids"] + splits["eval"]["ids"]
    all_u8 = {**splits["cal"]["imgs_u8"], **splits["eval"]["imgs_u8"]}
    all_sizes = {**splits["cal"]["src_sizes"], **splits["eval"]["src_sizes"]}

    # Verify checkpoints and load shared backbone + 3 DinoUNet decoders
    ckpt_paths: dict[str, Path] = {}
    for m, spec in DINO_UNET_SPECS.items():
        p = data_root / spec["rel_ckpt"]
        h = _sha256_file(p)
        if not h.startswith(spec["expected_sha256_prefix"]):
            raise RuntimeError(f"Checksum mismatch for {m}: {h}")
        ckpt_paths[m] = p
    base_model, decoders = _load_shared_decoders(ckpt_paths, device)

    # Step 1: Compute fast single-frame thermal anomaly map (thermal_1d_hot) on all 400 POP images
    t_anom0 = time.perf_counter()
    anom_maps: dict[int, np.ndarray] = {}
    for iid in all_ids:
        rx, _ = compute_rx_map_conditioned(all_u8[iid].astype(np.float32) / 255.0, mode="thermal_1d_hot", reg_eps=1e-3)
        anom_maps[iid] = robust_normalize_anomaly_map(rx, z_cap=12.0)
    anom_ms_img = round((time.perf_counter() - t_anom0) * 1000.0 / len(all_ids), 3)
    print(f"  Computed POP thermal anomaly routing maps: {anom_ms_img} ms/img.", flush=True)

    # Step 2: Run full-frame (256x320) once across all 400 images
    full_preds: dict[str, dict[int, list[EvaluationPrediction]]] = {m: {} for m in DINO_UNET_SPECS}
    t_bb_full = 0.0
    t_dec_full = {m: 0.0 for m in DINO_UNET_SPECS}
    bs = 16
    for i in range(0, len(all_ids), bs):
        b_ids = all_ids[i : i + bs]
        b_imgs = [all_u8[iid] for iid in b_ids]
        probs, tbb, tdec = _infer_batch_all_three(base_model, decoders, b_imgs, (256, 320), device)
        t_bb_full += tbb
        for m in DINO_UNET_SPECS:
            t_dec_full[m] += tdec[m]
            spec = MR25_EXACT_MODEL_PARAMS[m]
            for j, iid in enumerate(b_ids):
                cands = extract_components_with_stats(
                    probs[m][j], image_id=iid, source_size=all_sizes[iid], mask_threshold=float(spec["mask_thr"])
                )
                full_preds[m][iid] = filter_candidates_to_predictions(
                    cands, method="A_fixed_baseline", score_aggregation=str(spec["score_agg"]), min_area=int(spec["base_min_area"]), apply_score_cutoff=False
                )
    full_ms_by_m = {m: round((t_bb_full + t_dec_full[m]) * 1000.0 / len(all_ids), 2) for m in DINO_UNET_SPECS}

    # Step 3: Run 2x2 (4 tiles) and 3x3 (9 tiles) once and store per-tile detections + per-tile timing!
    # Storing per-tile detections lets us evaluate exact top-k selective routing (k=1..4 for 2x2,
    # k=1..9 for 3x3) with exact measured per-tile latency = full_ms + anom_ms + (k / N_tiles) * tile_ms!
    tile_dets_by_grid: dict[str, dict[str, dict[int, list[list[EvaluationPrediction]]]]] = {}
    tile_ms_per_tile_by_grid: dict[str, dict[str, float]] = {}
    tiles_meta_by_grid: dict[str, dict[int, list[tuple[int, int, int, int]]]] = {}

    for gname, gr, gc_n in [("2x2", 2, 2), ("3x3", 3, 3)]:
        n_tiles = gr * gc_n
        per_m_tile_dets: dict[str, dict[int, list[list[EvaluationPrediction]]]] = {m: {iid: [[] for _ in range(n_tiles)] for iid in all_ids} for m in DINO_UNET_SPECS}
        tiles_meta: dict[int, list[tuple[int, int, int, int]]] = {}
        flat_imgs: list[np.ndarray] = []
        flat_meta: list[tuple[int, int, tuple[int, int, int, int]]] = []
        for iid in all_ids:
            W_n, H_n = all_sizes[iid]
            tgrid = compute_tile_grid(W_n, H_n, rows=gr, cols=gc_n, overlap_frac=0.20)
            tiles_meta[iid] = tgrid
            arr = all_u8[iid]
            for ti, (x0, y0, x1, y1) in enumerate(tgrid):
                flat_imgs.append(arr[y0:y1, x0:x1])
                flat_meta.append((iid, ti, (x0, y0, x1, y1)))

        t_bb_t = 0.0
        t_dec_t = {m: 0.0 for m in DINO_UNET_SPECS}
        for i in range(0, len(flat_imgs), bs):
            b_imgs = flat_imgs[i : i + bs]
            b_meta = flat_meta[i : i + bs]
            probs, tbb, tdec = _infer_batch_all_three(base_model, decoders, b_imgs, (256, 320), device)
            t_bb_t += tbb
            for m in DINO_UNET_SPECS:
                t_dec_t[m] += tdec[m]
                spec = MR25_EXACT_MODEL_PARAMS[m]
                for j, (iid, ti, (x0, y0, x1, y1)) in enumerate(b_meta):
                    tw, th = x1 - x0, y1 - y0
                    cands = extract_components_with_stats(
                        probs[m][j], image_id=iid, source_size=(tw, th), mask_threshold=float(spec["mask_thr"])
                    )
                    dets_local = filter_candidates_to_predictions(
                        cands, method="A_fixed_baseline", score_aggregation=str(spec["score_agg"]), min_area=int(spec["base_min_area"]), apply_score_cutoff=False
                    )
                    shifted = [
                        EvaluationPrediction(
                            image_id=iid,
                            box=[d.box[0] + x0, d.box[1] + y0, d.box[2] + x0, d.box[3] + y0],
                            confidence=d.confidence,
                        )
                        for d in dets_local
                    ]
                    per_m_tile_dets[m][iid][ti] = shifted
        tile_dets_by_grid[gname] = per_m_tile_dets
        tiles_meta_by_grid[gname] = tiles_meta
        tile_ms_per_tile_by_grid[gname] = {
            m: round((t_bb_t + t_dec_t[m]) * 1000.0 / max(len(flat_imgs), 1), 2) for m in DINO_UNET_SPECS
        }
        print(f"  Completed POP {gname} tile inference ({len(flat_imgs)} tiles; ~{tile_ms_per_tile_by_grid[gname]['dino_unet_pseudo_mask']} ms/tile).", flush=True)

    # Free GPU/MPS decoders immediately
    del base_model, decoders
    _clear_mem(device)

    # Step 4: Evaluate full-frame, selective top-k (2x2 & 3x3), and full SAHI (2x2 & 3x3)
    # Also compute tile oracle GT coverage (what fraction of GT centers fall in selected top-k tiles!)
    pop_rows: list[dict[str, Any]] = []
    cal_ids = splits["cal"]["ids"]
    eval_ids = splits["eval"]["ids"]
    cal_gt_map = splits["cal"]["gt_by_img"]
    eval_gts = splits["eval"]["gts"]
    eval_empty = splits["eval"]["empty_ids"]

    # Precompute tiny/small GT ids in native pixels (< 32x32 = 1024 px^2)
    small_gt_ids = {g.annotation_id for g in eval_gts if (g.box[2] - g.box[0]) * (g.box[3] - g.box[1]) < 1024.0}
    tiny_gt_ids = {g.annotation_id for g in eval_gts if (g.box[2] - g.box[0]) * (g.box[3] - g.box[1]) < 256.0}

    def _eval_pop_config(
        mode_label: str,
        grid_name: str,
        top_k: int,
        n_tiles_tot: int,
        mkey: str,
        preds_by_id: dict[int, list[EvaluationPrediction]],
        est_ms: float,
        tile_gt_cov: float,
    ) -> dict[str, Any]:
        cal_sel = select_atomic_threshold_with_feasibility(
            cal_image_ids=cal_ids, gt_by_image=cal_gt_map, preds_by_image=preds_by_id, fp_budget=0.425, iou_thr=0.25
        )
        thr = float(cal_sel["threshold"])
        eval_ranked = [p for iid in eval_ids for p in preds_by_id.get(iid, [])]
        eval_op = [p for p in eval_ranked if p.confidence >= thr]
        ev_m = evaluate_predictions_with_size_and_visibility(
            ground_truth=eval_gts,
            predictions_operating=eval_op,
            predictions_ranked=eval_ranked,
            image_ids=eval_ids,
            source_size_by_image=splits["eval"]["src_sizes"],
            empty_image_ids=eval_empty,
        )

        # Small & tiny GT recall at operating point (IoU 0.25)
        from forestpersons.evaluation import _match_predictions_at_iou
        hit_ids = set()
        for iid in eval_ids:
            ig = splits["eval"]["gt_by_img"].get(iid, [])
            ip = [p for p in preds_by_id.get(iid, []) if p.confidence >= thr]
            for _, mgt, _ in _match_predictions_at_iou(ig, ip, 0.25):
                if mgt is not None:
                    hit_ids.add(mgt.annotation_id)
        small_r25 = len(hit_ids & small_gt_ids) / max(len(small_gt_ids), 1)
        tiny_r25 = len(hit_ids & tiny_gt_ids) / max(len(tiny_gt_ids), 1)
        emp_fp = sum(1 for iid in eval_empty for p in preds_by_id.get(iid, []) if p.confidence >= thr) / max(len(eval_empty), 1)

        return {
            "model": mkey,
            "mode": mode_label,
            "grid": grid_name,
            "top_k_tiles": top_k,
            "total_tiles": n_tiles_tot,
            "tile_gt_coverage": round(tile_gt_cov, 4),
            "est_latency_ms": round(est_ms, 2),
            "cal_thr_0425": round(thr, 6),
            "cal_feasible": bool(cal_sel["feasible_non_trivial"]),
            "eval_R25": round(float(ev_m["R25"]), 4),
            "eval_FP25": round(float(ev_m["FP25_img"]), 4),
            "eval_R50": round(float(ev_m["R50"]), 4),
            "FROC25_0425": round(float(ev_m["FROC25_0425"]), 4),
            "FROC25_030": round(float(ev_m["FROC25_030"]), 4),
            "AP25": round(float(ev_m["AP25"]), 4),
            "AP50": round(float(ev_m["AP50"]), 4),
            "small_R25": round(small_r25, 4),
            "tiny_R25": round(tiny_r25, 4),
            "empty_FP_at_sel": round(emp_fp, 4),
        }

    # Baseline full-frame 256x320
    for mkey in DINO_UNET_SPECS:
        pop_rows.append(
            _eval_pop_config("A_full_frame_256x320", "1x1", 0, 1, mkey, full_preds[mkey], full_ms_by_m[mkey], 1.0)
        )

    # Selective & Full SAHI configs (always merged with full-frame detections via WBF so valid full-frame people are NEVER dropped!)
    configs = [
        ("2x2", 4, [1, 2, 3, 4]),
        ("3x3", 9, [2, 3, 4, 6, 9]),
    ]
    for gname, n_tot, ks in configs:
        for k in ks:
            is_full = (k == n_tot)
            # Measure GT center coverage across eval200
            cov_hits = 0
            cov_tot = 0
            sel_by_id: dict[int, list[int]] = {}
            for iid in all_ids:
                tgrid = tiles_meta_by_grid[gname][iid]
                if is_full:
                    sel = list(range(n_tot))
                else:
                    sel, _ = select_saai_guided_tiles(anom_maps[iid], tgrid, top_k=k, score_agg="p95")
                sel_by_id[iid] = sel
                if iid in splits["eval"]["gt_by_img"]:
                    for g in splits["eval"]["gt_by_img"][iid]:
                        cx = 0.5 * (g.box[0] + g.box[2])
                        cy = 0.5 * (g.box[1] + g.box[3])
                        cov_tot += 1
                        if any(tgrid[ti][0] <= cx <= tgrid[ti][2] and tgrid[ti][1] <= cy <= tgrid[ti][3] for ti in sel):
                            cov_hits += 1
            gt_cov = cov_hits / max(cov_tot, 1)

            for mkey in DINO_UNET_SPECS:
                merged_by_id: dict[int, list[EvaluationPrediction]] = {}
                for iid in all_ids:
                    per_list = [full_preds[mkey][iid]] + [tile_dets_by_grid[gname][mkey][iid][ti] for ti in sel_by_id[iid]]
                    merged_by_id[iid] = merge_tile_box_detections(per_list, image_id=iid, iou_threshold=0.45, mode="wbf")
                est_ms = full_ms_by_m[mkey] + (0.0 if is_full else anom_ms_img) + k * tile_ms_per_tile_by_grid[gname][mkey]
                label = f"Full_{gname}_plus_FF" if is_full else f"8_SAAI_Sel_{gname}_top{k}_plus_FF"
                pop_rows.append(_eval_pop_config(label, gname, k, n_tot, mkey, merged_by_id, est_ms, gt_cov))

    print("\n[MR-21 Stage 3B] POP Approach 8 Selective SAHI Summary (dino_unet_pseudo_mask):", flush=True)
    for r in [x for x in pop_rows if x["model"] == "dino_unet_pseudo_mask"]:
        print(
            f"  {r['mode']:32s} | ms={r['est_latency_ms']:6.1f} | cov={r['tile_gt_coverage']:.3f} | "
            f"R25={r['eval_R25']:.4f} FP25={r['eval_FP25']:.4f} FROC25={r['FROC25_0425']:.4f} "
            f"smallR25={r['small_R25']:.4f} AP25={r['AP25']:.4f}",
            flush=True,
        )

    return {"pop_rows": pop_rows, "anom_ms_img": anom_ms_img}


# ---------------------------------------------------------------------------
# Stage 4: ForestBelongings Non-Person Confusion & False-Positive Analysis
# ---------------------------------------------------------------------------


def run_stage4_forestbelongings(
    data_root: Path,
    out_dir: Path,
    yolo_python: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Audit RX anomaly vs. supervised RGB person detectors on non-TEST ForestBelongings (214 images).

    Strictly keeps confirmed 'person' annotations separate from non-person belongings
    ('clothes', 'hat', 'shoes', 'gloves', 'bag', 'etc') and NEVER assumes images are person-free.
    """

    assert_mr21_split_allowed("forestbelongings_phase10d_development")
    print("\n[MR-21 Stage 4] Running ForestBelongings non-person confusion audit (214 dev images) ...", flush=True)

    fb_root = data_root / "data" / "forestbelongings" / "revision_380f4c8"
    tr_coco = json.loads((fb_root / "metadata" / "annotations" / "train.json").read_text(encoding="utf-8"))
    cat_by_id = {int(c["id"]): str(c["name"]) for c in tr_coco["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in tr_coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    man_dir = _REPO_ROOT / "docs" / "benchmarks" / "phase10d_forestbelongings_development_20261119"
    manifest_rows: list[dict[str, Any]] = []
    for part in ("calibration.jsonl", "development_evaluation.jsonl"):
        for ln in (man_dir / part).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                manifest_rows.append(json.loads(ln))

    items_rgb: list[tuple[str, np.ndarray]] = []
    meta_by_key: dict[str, dict[str, Any]] = {}
    rx_maps_norm: dict[str, np.ndarray] = {}
    rx_proposals: dict[str, list[EvaluationPrediction]] = {}
    per_cat_rx_scores: dict[str, list[float]] = defaultdict(list)
    bg_rx_scores: list[float] = []

    for r in manifest_rows:
        iid = int(r["image_id"])
        key = str(iid)
        img_path = fb_root / "phase10d_development" / "images" / r["file_name"]
        arr_u8 = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        items_rgb.append((key, arr_u8))

        # Compute 3-band RGB RX on 2x downsampled copy (640x360) for fast, exact Mahalanobis map
        arr_small = np.asarray(Image.fromarray(arr_u8).resize((640, 360), Image.BILINEAR), dtype=np.float32) / 255.0
        rx_s, _ = compute_rx_map_conditioned(arr_small, mode="rgb_3d", reg_eps=1e-3)
        rx_n = robust_normalize_anomaly_map(rx_s, z_cap=12.0)
        rx_maps_norm[key] = rx_n

        # Extract pure RX alerts scaled back to native 1280x720 coordinates
        sx = arr_u8.shape[1] / 640.0
        sy = arr_u8.shape[0] / 360.0
        props_s = extract_saai_proposals(rx_n, image_id=key, prob_thr=0.35, min_area=12, max_area=15000, score_agg="p90", pad_px=2.0, max_proposals=60)
        rx_proposals[key] = [
            EvaluationPrediction(key, [p.box[0] * sx, p.box[1] * sy, p.box[2] * sx, p.box[3] * sy], p.confidence)
            for p in props_s
        ]

        person_boxes: list[list[float]] = []
        belong_boxes: list[tuple[str, list[float]]] = []
        occ_mask = np.zeros((360, 640), dtype=bool)
        for a in anns_by_img.get(iid, []):
            x, y, w, h = map(float, a["bbox"])
            if w <= 0 or h <= 0:
                continue
            box = [x, y, x + w, y + h]
            cname = cat_by_id.get(int(a["category_id"]), "unknown")
            if cname.lower() == "person":
                person_boxes.append(box)
            else:
                belong_boxes.append((cname, box))
            # Measure RX anomaly peak inside this object's box
            bx0 = max(0, min(639, int(x / sx)))
            by0 = max(0, min(359, int(y / sy)))
            bx1 = max(bx0 + 1, min(640, int((x + w) / sx)))
            by1 = max(by0 + 1, min(360, int((y + h) / sy)))
            occ_mask[by0:by1, bx0:bx1] = True
            per_cat_rx_scores[cname].append(float(np.percentile(rx_n[by0:by1, bx0:bx1], 90)))

        if np.any(~occ_mask):
            bg_rx_scores.append(float(np.percentile(rx_n[~occ_mask], 90)))
        meta_by_key[key] = {
            "partition": r["phase10d_partition"],
            "file_name": r["file_name"],
            "person_boxes": person_boxes,
            "belong_boxes": belong_boxes,
        }

    # Summarize per-category RX anomaly fire rate (p90 >= 0.50)
    cat_summary_rows: list[dict[str, Any]] = []
    for cname in ["person", "clothes", "bag", "hat", "shoes", "gloves", "etc"]:
        vals = per_cat_rx_scores.get(cname, [])
        if not vals:
            continue
        arr_v = np.asarray(vals, dtype=np.float64)
        cat_summary_rows.append(
            {
                "category": cname,
                "is_person": cname == "person",
                "num_instances": len(vals),
                "mean_rx_p90": round(float(np.mean(arr_v)), 4),
                "median_rx_p90": round(float(np.median(arr_v)), 4),
                "frac_rx_ge_035": round(float(np.mean(arr_v >= 0.35)), 4),
                "frac_rx_ge_050": round(float(np.mean(arr_v >= 0.50)), 4),
                "frac_rx_ge_075": round(float(np.mean(arr_v >= 0.75)), 4),
            }
        )
    cat_summary_rows.append(
        {
            "category": "background_p90",
            "is_person": False,
            "num_instances": len(bg_rx_scores),
            "mean_rx_p90": round(float(np.mean(bg_rx_scores)), 4),
            "median_rx_p90": round(float(np.median(bg_rx_scores)), 4),
            "frac_rx_ge_035": round(float(np.mean(np.asarray(bg_rx_scores) >= 0.35)), 4),
            "frac_rx_ge_050": round(float(np.mean(np.asarray(bg_rx_scores) >= 0.50)), 4),
            "frac_rx_ge_075": round(float(np.mean(np.asarray(bg_rx_scores) >= 0.75)), 4),
        }
    )

    # Run the 3 verified RGB person detectors on all 214 ForestBelongings images (cached locally)
    cache_dir = out_dir / "cache"
    sup_preds_by_m: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for mkey, spec in RGB_DETECTOR_SPECS.items():
        ck_path = data_root / spec["rel_path"]
        if spec["kind"] == "yolo11s":
            pmap, _ = _run_yolo_rgb_on_images(yolo_python, ck_path, items_rgb, cache_dir / f"fb_{mkey}.json")
        else:
            pmap, _, _ = _run_mvr_rgb_on_images(ck_path, items_rgb, device, cache_dir / f"fb_{mkey}.json")
        sup_preds_by_m[mkey] = pmap
    _clear_mem(device)

    # Quantify belonging-confusion FP rate vs. confirmed person recall across:
    # (1) Pure RX alerts, (2) Standalone supervised RGB detectors, (3) RX-reranked supervised (alpha=0.20)
    def _audit_fb_detector(
        label: str,
        preds_by_k: dict[str, list[EvaluationPrediction]],
        thr: float,
    ) -> dict[str, Any]:
        tot_dets = 0
        hit_person = 0
        hit_belong = 0
        hit_bg = 0
        belong_by_cat: dict[str, int] = defaultdict(int)
        person_gt_tot = 0
        person_gt_hit = 0
        no_person_imgs = 0
        no_person_fp = 0

        for key, meta in meta_by_key.items():
            pboxes = meta["person_boxes"]
            bboxes = meta["belong_boxes"]
            person_gt_tot += len(pboxes)
            if not pboxes:
                no_person_imgs += 1
            dets = [p for p in preds_by_k.get(key, []) if p.confidence >= thr]
            matched_p = set()
            for d in dets:
                tot_dets += 1
                # Check person match first (IoU >= 0.25)
                best_pi, best_piou = -1, 0.0
                for pi, pb in enumerate(pboxes):
                    iou = box_iou(d.box, pb)
                    if iou > best_piou:
                        best_piou = iou
                        best_pi = pi
                if best_piou >= 0.25:
                    hit_person += 1
                    matched_p.add(best_pi)
                    continue
                if not pboxes:
                    no_person_fp += 1
                # Check belonging confusion (IoU >= 0.25)
                best_bcat, best_biou = None, 0.0
                for bcat, bb in bboxes:
                    iou = box_iou(d.box, bb)
                    if iou > best_biou:
                        best_biou = iou
                        best_bcat = bcat
                if best_biou >= 0.25 and best_bcat is not None:
                    hit_belong += 1
                    belong_by_cat[best_bcat] += 1
                else:
                    hit_bg += 1
            person_gt_hit += len(matched_p)

        n_imgs = len(meta_by_key)
        return {
            "method": label,
            "threshold": round(thr, 4),
            "num_images": n_imgs,
            "total_alerts": tot_dets,
            "alerts_per_img": round(tot_dets / max(n_imgs, 1), 3),
            "confirmed_person_R25": round(person_gt_hit / max(person_gt_tot, 1), 4),
            "belonging_fp_total": hit_belong,
            "belonging_fp_per_img": round(hit_belong / max(n_imgs, 1), 4),
            "bg_fp_per_img": round(hit_bg / max(n_imgs, 1), 4),
            "non_person_img_fp_rate": round(no_person_fp / max(no_person_imgs, 1), 4),
            "clothes_fp": belong_by_cat["clothes"],
            "bag_fp": belong_by_cat["bag"],
            "hat_fp": belong_by_cat["hat"],
            "shoes_fp": belong_by_cat["shoes"],
            "gloves_fp": belong_by_cat["gloves"],
        }

    fb_det_rows: list[dict[str, Any]] = []
    fb_det_rows.append(_audit_fb_detector("4_pure_rgb_rx_alerts_thr050", rx_proposals, 0.50))
    fb_det_rows.append(_audit_fb_detector("4_pure_rgb_rx_alerts_thr075", rx_proposals, 0.75))

    for mkey, spec in RGB_DETECTOR_SPECS.items():
        src_thr = float(spec["source_thr"])
        raw_p: dict[str, list[EvaluationPrediction]] = {}
        rerank_p: dict[str, list[EvaluationPrediction]] = {}
        for key, _ in items_rgb:
            ep = [EvaluationPrediction(key, list(d["box"]), float(d["confidence"])) for d in sup_preds_by_m[mkey].get(key, [])]
            raw_p[key] = ep
            # Scale box to 640x360 when reading RX map
            rr = []
            rx_n = rx_maps_norm[key]
            sx = 1280.0 / 640.0
            sy = 720.0 / 360.0
            for p in ep:
                sb = [p.box[0] / sx, p.box[1] / sy, p.box[2] / sx, p.box[3] / sy]
                # boost_only=True with alpha=0.20 (tests whether RX boosting pulls belonging false positives above src_thr!)
                from forestpersons.mr21_saai import saai_box_score
                s_val = saai_box_score(rx_n, sb, agg="p90")
                nc = min(1.0, p.confidence + 0.20 * (1.0 - p.confidence) * s_val)
                rr.append(EvaluationPrediction(key, list(p.box), nc))
            rerank_p[key] = rr

        fb_det_rows.append(_audit_fb_detector(f"{mkey}_standalone", raw_p, src_thr))
        fb_det_rows.append(_audit_fb_detector(f"{mkey}_plus_rx_boost_a20", rerank_p, src_thr))

    # Pick one vivid qualitative failure case: an image with NO person, multiple belongings, strong RX peak, & 0 YOLO alerts
    qual_fb: dict[str, Any] | None = None
    for key, arr_u8 in items_rgb:
        meta = meta_by_key[key]
        if meta["person_boxes"] or len(meta["belong_boxes"]) < 2:
            continue
        rx_a = [p for p in rx_proposals[key] if p.confidence >= 0.65]
        y_a = [d for d in sup_preds_by_m["rgb_yolo11s_train5000"].get(key, []) if float(d["confidence"]) >= 0.04]
        if len(rx_a) >= 2 and len(y_a) == 0:
            qual_fb = {
                "key": key,
                "rgb": arr_u8,
                "rx_norm": rx_maps_norm[key],
                "belong_boxes": meta["belong_boxes"],
                "rx_alerts": rx_a[:6],
                "yolo_alerts": y_a,
            }
            break

    print("\n[MR-21 Stage 4] ForestBelongings Confusion Summary:", flush=True)
    for r in fb_det_rows:
        print(
            f"  {r['method']:34s} | personR25={r['confirmed_person_R25']:.3f} | "
            f"belongFP/img={r['belonging_fp_per_img']:.3f} (tot={r['belonging_fp_total']:3d}) | "
            f"nonPersonImgFP/img={r['non_person_img_fp_rate']:.3f}",
            flush=True,
        )

    return {
        "cat_summary_rows": cat_summary_rows,
        "fb_det_rows": fb_det_rows,
        "qual_fb": qual_fb,
    }


# ---------------------------------------------------------------------------
# Stage 5: 8 Visualizations, 65-Sheet Workbook, Sanitized Exports & Online W&B
# ---------------------------------------------------------------------------


def _generate_8_visualizations(
    vis_dir: Path,
    st1: dict[str, Any],
    synth: dict[str, Any],
    st3a: dict[str, Any],
    st3b: dict[str, Any],
    st4: dict[str, Any],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 01: Official Zenodo 7867080 simulated RGB: Single vs Integral vs AD_on_integral vs Official SAAI vs Repro C/E
    fig, axes = plt.subplots(3, 5, figsize=(15, 9), dpi=130)
    col_titles = ["Single RGB View", "Official Integral", "Official AD_on_Integral", "Official SAAI (Bin)", "Our Repro SAAI (C)"]
    for ri, dens in enumerate(SAAI_DENSITIES):
        vb = st1["vis_bundle"][dens]
        imgs = [vb["single"], vb["integral"], vb["off_ad_int"], vb["off_saai"], vb["repro_C"]]
        cmaps = [None, None, "inferno", "inferno", "inferno"]
        for ci in range(5):
            ax = axes[ri, ci]
            ax.imshow(imgs[ci], cmap=cmaps[ci], vmin=0 if cmaps[ci] else None, vmax=1 if cmaps[ci] else None)
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=10, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(f"Cloudy {dens.replace('_', ' ')}", fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("MR-21 Fig 01: Official Zenodo 7867080 Simulated RGB — Image Integration vs. Binary SAAI Reproduction", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = vis_dir / "01_zenodo_saai_original_vs_integral_and_rx.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1.name)

    # 02: Controlled Synthetic 3D AOS SAAI: Single, Integral, A–E + Non-person anomaly highlight
    sv = synth["sample_visual"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=130)
    panels = [
        ("Ref Single View (75% veg)", sv["single_view"], None),
        ("AOS Integral Image", sv["integral_image"], None),
        ("GT Person (G) vs Non-Person (B)", np.stack([np.zeros_like(sv["target_mask"], float), sv["target_mask"].astype(float), sv["non_person_mask"].astype(float)], axis=2), None),
        ("A: Single-View RX", sv["maps"]["A_single_rx"], "inferno"),
        ("B: Integral -> RX", sv["maps"]["B_integral_then_rx"], "inferno"),
        ("C: Binary RX -> Int (SAAI)", sv["maps"]["C_binary_rx_then_integrate"], "inferno"),
        ("D: Continuous RX -> Int", sv["maps"]["D_continuous_rx_then_integrate"], "inferno"),
        ("E: Robust Diversity SAAI", sv["maps"]["E_robust_diversity_weighted_saai"], "inferno"),
    ]
    for ax, (title, im, cm) in zip(axes.flat, panels):
        ax.imshow(im, cmap=cm, vmin=0 if cm else None, vmax=1 if cm else None)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("MR-21 Fig 02: Controlled Synthetic 3D AOS (Dense Shaded RGB) — Person vs. Non-Person Anomaly", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p2 = vis_dir / "02_synthetic_saai_methods_and_nonperson_alert.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2.name)

    # 03: Real AOS Thermal Viewpoints (1 person-rich O6 + 1 empty forest F8) — Single, Integral, SAAI E, Exact MR-25
    vp_o6 = next(v for v in st3a["vp_list"] if v["scene"] == "O6" and len(v["gts"]) >= 3)
    vp_emp = next(v for v in st3a["vp_list"] if v["is_empty"])
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=130)
    for ri, v in enumerate([vp_o6, vp_emp]):
        vid = v["vp_id"]
        s_img = st3a["frame_u8"][v["ref_fkey"]]
        i_img = st3a["integral_by_vp"][vid]
        saai_d = st3a["saai_by_vp_hot"][vid]["D_continuous_rx_then_integrate"]
        mr25_b = [p for p in st3a["qual_aos_preds"]["exact_mr25"][vid] if p.confidence >= 0.90]
        saai_b = [p for p in st3a["qual_aos_preds"]["saai_alone_D"][vid] if p.confidence >= 0.45]

        axes[ri, 0].imshow(s_img, cmap="gray")
        axes[ri, 0].set_title(f"{v['scene']} Single Thermal + GT", fontsize=9)
        for g in v["gts"]:
            axes[ri, 0].add_patch(patches.Rectangle((g.box[0], g.box[1]), g.box[2] - g.box[0], g.box[3] - g.box[1], lw=1.6, ec="lime", fc="none"))

        axes[ri, 1].imshow(i_img, cmap="gray")
        axes[ri, 1].set_title(f"{v['scene']} GLV Integral", fontsize=9)

        axes[ri, 2].imshow(saai_d, cmap="inferno", vmin=0, vmax=1)
        axes[ri, 2].set_title(f"{v['scene']} Thermal SAAI (D) + Alerts", fontsize=9)
        for p in saai_b[:8]:
            axes[ri, 2].add_patch(patches.Rectangle((p.box[0], p.box[1]), p.box[2] - p.box[0], p.box[3] - p.box[1], lw=1.2, ec="cyan", fc="none"))

        axes[ri, 3].imshow(s_img, cmap="gray")
        axes[ri, 3].set_title(f"{v['scene']} Exact MR-25 (Cyan) vs GT (Lime)", fontsize=9)
        for g in v["gts"]:
            axes[ri, 3].add_patch(patches.Rectangle((g.box[0], g.box[1]), g.box[2] - g.box[0], g.box[3] - g.box[1], lw=1.8, ec="lime", fc="none"))
        for p in mr25_b:
            axes[ri, 3].add_patch(patches.Rectangle((p.box[0], p.box[1]), p.box[2] - p.box[0], p.box[3] - p.box[1], lw=1.4, ec="cyan", ls="--", fc="none"))
        for ci in range(4):
            axes[ri, ci].set_xticks([])
            axes[ri, ci].set_yticks([])
    fig.suptitle("MR-21 Fig 03: Real Calibrated AOS Thermal — Single, Integral, SAAI-E & Exact Canonical MR-25", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p3 = vis_dir / "03_aos_thermal_saai_maps_vs_mr25.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3.name)

    # 04: Real AOS Approaches 1–7 comparison across all 6 thermal models (Budget <= 0.425)
    rows_425 = [r for r in st3a["approach_rows"] if abs(r["fp_budget"] - 0.425) < 1e-6]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
    models_plot = ["dino_unet_pseudo_16c7", "mr23_arm_c_pseudo", "dino_unet_box_16c7", "thermal_frozen_full_mvr", "thermal_lora_full_mvr", "thermal_yolo11s"]
    short_m = ["Pseudo\n16C.7", "MR-23\nArm C", "Box\n16C.7", "Frozen\nMVR", "LoRA\nMVR", "Thermal\nYOLO11s"]
    apps_plot = ["1_sup_single_view", "2_sup_integral", "3_exact_mr25", "5a_saai_D_rerank_mr25", "6_saai_D_rescue_mr25", "7_saai_D_prop_sup_verify"]
    app_lbls = ["1: Single", "2: Integral", "3: Exact MR-25", "5: MR-25+SAAI Rerank", "6: MR-25+SAAI Rescue", "7: SAAI Prop+Sup"]
    x = np.arange(len(models_plot))
    w = 0.13
    for ai, (ak, al) in enumerate(zip(apps_plot, app_lbls)):
        vals_r25 = [next((r["loso_R25"] for r in rows_425 if r["model"] == m and r["approach"] == ak), 0.0) for m in models_plot]
        vals_froc = [next((r["pooled_FROC25_0425"] for r in rows_425 if r["model"] == m and r["approach"] == ak), 0.0) for m in models_plot]
        ax1.bar(x + (ai - 2.5) * w, vals_r25, width=w, label=al)
        ax2.bar(x + (ai - 2.5) * w, vals_froc, width=w, label=al)
    # Add horizontal reference line for pure SAAI alone (best D_continuous)
    saai_best_r25 = next((r["loso_R25"] for r in rows_425 if r["model"] == "pure_saai_thermal_1d_hot" and r["approach"] == "4_saai_alone_D_continuous_rx_then_integrate"), 0.0)
    saai_best_froc = next((r["pooled_FROC25_0425"] for r in rows_425 if r["model"] == "pure_saai_thermal_1d_hot" and r["approach"] == "4_saai_alone_D_continuous_rx_then_integrate"), 0.0)
    ax1.axhline(saai_best_r25, color="red", ls="--", lw=1.4, label=f"4: Pure SAAI-D ({saai_best_r25:.3f})")
    ax2.axhline(saai_best_froc, color="red", ls="--", lw=1.4, label=f"4: Pure SAAI-D ({saai_best_froc:.3f})")
    for ax, ttl in [(ax1, "Scene-Disjoint LOSO R25 (<=0.425 FP/img)"), (ax2, "Pooled FROC25 @ 0.425 FP/img")]:
        ax.set_xticks(x)
        ax.set_xticklabels(short_m, fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Recall@IoU25")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=7.5, ncol=2, loc="lower left")
    fig.suptitle("MR-21 Fig 04: Real AOS TRAIN+VALID — Approaches 1–7 Across All 6 Verified Thermal Models", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p4 = vis_dir / "04_aos_approaches_1_to_7_froc_comparison.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4.name)

    # 05: Per-scene LOSO R25 comparison for dino_unet_pseudo_16c7 & thermal_frozen_full_mvr
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=130)
    scenes_p = ["O1", "O2", "O3", "O4", "O5", "O6"]
    xs = np.arange(len(scenes_p))
    for ax, mkey, ttl in [
        (ax1, "dino_unet_pseudo_16c7", "Dino U-Net Pseudo 16C.7 (Per-Scene LOSO R25)"),
        (ax2, "thermal_frozen_full_mvr", "Frozen Full-MVR (Per-Scene LOSO R25)"),
    ]:
        for oi, (ak, al) in enumerate([
            ("3_exact_mr25", "Exact MR-25"),
            ("5a_saai_D_rerank_mr25", "MR-25 + SAAI-D Rerank"),
            ("6_saai_D_rescue_mr25", "MR-25 + SAAI-D Rescue"),
            ("4_saai_alone_D", "Pure SAAI-D"),
        ]):
            vs = [next((r["R25"] for r in st3a["per_scene_rows"] if r["model"] == mkey and r["approach"] == ak and r["scene"] == sc), 0.0) for sc in scenes_p]
            ax.bar(xs + (oi - 1.5) * 0.19, vs, width=0.19, label=al)
        ax.set_xticks(xs)
        ax.set_xticklabels(scenes_p)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("LOSO Recall@IoU25")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MR-21 Fig 05: Per-Scene LOSO Generalization — Exact MR-25 vs. SAAI-Assisted & Pure SAAI", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p5 = vis_dir / "05_aos_saai_recovered_vs_lost_and_per_scene.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5.name)

    # 06: POP dev200 Approach 8 Selective SAHI Pareto Frontier (Latency vs FROC25 & Small R25)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=130)
    for mkey, col, mk in [
        ("dino_unet_pseudo_mask", "#1f77b4", "o"),
        ("mr23_arm_c", "#ff7f0e", "s"),
        ("dino_unet_box_mask", "#2ca02c", "^"),
    ]:
        sub = [r for r in st3b["pop_rows"] if r["model"] == mkey]
        sub_2x2 = sorted([r for r in sub if r["grid"] in ("1x1", "2x2")], key=lambda r: r["est_latency_ms"])
        sub_3x3 = sorted([r for r in sub if r["grid"] in ("1x1", "3x3")], key=lambda r: r["est_latency_ms"])
        ax1.plot([r["est_latency_ms"] for r in sub_2x2], [r["FROC25_0425"] for r in sub_2x2], color=col, marker=mk, lw=1.8, label=f"{mkey} (2x2)")
        ax1.plot([r["est_latency_ms"] for r in sub_3x3], [r["FROC25_0425"] for r in sub_3x3], color=col, marker=mk, ls="--", alpha=0.75, label=f"{mkey} (3x3)")
        ax2.plot([r["est_latency_ms"] for r in sub_2x2], [r["small_R25"] for r in sub_2x2], color=col, marker=mk, lw=1.8, label=f"{mkey} (2x2)")
        ax2.plot([r["est_latency_ms"] for r in sub_3x3], [r["small_R25"] for r in sub_3x3], color=col, marker=mk, ls="--", alpha=0.75, label=f"{mkey} (3x3)")
    ax1.set_xlabel("Measured Total Latency (ms / image)")
    ax1.set_ylabel("FROC25 @ 0.425 FP/img")
    ax1.set_title("POP dev200: FROC25 vs. Selective SAHI Latency", fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.5)
    ax2.set_xlabel("Measured Total Latency (ms / image)")
    ax2.set_ylabel("Small-Person (<32x32 px) Recall@IoU25")
    ax2.set_title("POP dev200: Small-Person R25 vs. Selective SAHI Latency", fontsize=10, fontweight="bold")
    ax2.grid(alpha=0.3)
    fig.suptitle("MR-21 Fig 06: Approach 8 — Anomaly-Guided Selective SAHI vs. Full 2x2/3x3 Tiling on POP dev200", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p6 = vis_dir / "06_pop_selective_sahi_pareto_latency_vs_froc.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(p6.name)

    # 07: ForestBelongings Non-Person Confusion & Failure Panel
    fig = plt.figure(figsize=(14, 5.5), dpi=130)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.3])
    ax_a = fig.add_subplot(gs[0, 0])
    cats_p = [r for r in st4["cat_summary_rows"]]
    y_pos = np.arange(len(cats_p))
    colors_c = ["#2ca02c" if r["is_person"] else ("#7f7f7f" if "background" in r["category"] else "#d62728") for r in cats_p]
    ax_a.barh(y_pos, [r["frac_rx_ge_050"] for r in cats_p], color=colors_c)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([f"{r['category']} (n={r['num_instances']})" for r in cats_p], fontsize=8.5)
    ax_a.set_xlabel("Fraction with RX p90 >= 0.50")
    ax_a.set_title("Per-Category RGB RX Fire Rate", fontsize=9.5, fontweight="bold")
    ax_a.set_xlim(0, 1.05)
    ax_a.grid(axis="x", alpha=0.3)

    ax_b = fig.add_subplot(gs[0, 1])
    fb_m = st4["fb_det_rows"]
    yb = np.arange(len(fb_m))
    ax_b.barh(yb, [r["belonging_fp_per_img"] for r in fb_m], color=["#d62728" if "rx" in r["method"] else "#1f77b4" for r in fb_m])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r["method"].replace("_train5000", "").replace("4_pure_rgb_", "Pure ") for r in fb_m], fontsize=7.5)
    ax_b.set_xlabel("Belonging-Confusion FP / Image")
    ax_b.set_title("Belonging False Positives (214 Dev Imgs)", fontsize=9.5, fontweight="bold")
    ax_b.grid(axis="x", alpha=0.3)

    ax_c = fig.add_subplot(gs[0, 2])
    if st4["qual_fb"] is not None:
        q = st4["qual_fb"]
        ax_c.imshow(q["rgb"])
        for bcat, bb in q["belong_boxes"]:
            ax_c.add_patch(patches.Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], lw=1.6, ec="yellow", fc="none"))
            ax_c.text(bb[0], max(8, bb[1] - 4), bcat, color="yellow", fontsize=7.5, fontweight="bold")
        for rp in q["rx_alerts"]:
            ax_c.add_patch(patches.Rectangle((rp.box[0], rp.box[1]), rp.box[2] - rp.box[0], rp.box[3] - rp.box[1], lw=1.4, ec="red", ls="--", fc="none"))
        ax_c.set_title(f"Failure Case (0 Persons, 0 YOLO Alerts, {len(q['rx_alerts'])} RX Alerts)", fontsize=9, fontweight="bold")
    else:
        ax_c.text(0.5, 0.5, "No qualifying image", ha="center", va="center")
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    fig.suptitle("MR-21 Fig 07: ForestBelongings — RGB RX Fires on Non-Person Gear (Yellow=Belonging GT, Red=RX Alert)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p7 = vis_dir / "07_forestbelongings_nonperson_confusion.png"
    fig.savefig(p7)
    plt.close(fig)
    saved.append(p7.name)

    # 08: Recall / AUROC vs Forest Density (Synthetic 30/55/75%) + Non-Person Alert Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=130)
    dens_list = [0.30, 0.55, 0.75]
    scen_map = {
        "rgb": ["rgb_sparse_shaded", "rgb_medium_shaded", "rgb_dense_shaded"],
        "thermal": ["thermal_sparse_shaded", "thermal_medium_shaded", "thermal_dense_shaded"],
    }
    for ax, mod, ttl in [(ax1, "rgb", "Synthetic 3D AOS RGB: Pixel AUROC vs Vegetation Density"), (ax2, "thermal", "Synthetic 3D AOS Thermal: Pixel AUROC vs Vegetation Density")]:
        for mname, lbl in [
            ("A_single_rx", "A: Single RX"),
            ("B_integral_then_rx", "B: Integral -> RX"),
            ("C_binary_rx_then_integrate", "C: Binary SAAI"),
            ("D_continuous_rx_then_integrate", "D: Continuous SAAI"),
            ("E_robust_diversity_weighted_saai", "E: Robust Diversity SAAI"),
        ]:
            ys = [next((r["pixel_auroc"] for r in synth["rows"] if r["scenario"] == sc and r["method"] == mname), np.nan) for sc in scen_map[mod]]
            ax.plot([int(d * 100) for d in dens_list], ys, marker="o", lw=1.9, label=lbl)
        ax.set_xlabel("Canopy Vegetation Density (%)")
        ax.set_ylabel("Pixel-Level Person AUROC")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.set_ylim(0.55, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MR-21 Fig 08: Vegetation Density Sensitivity — Why Anomaly-Before-Integration Helps Pixel Visibility", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p8 = vis_dir / "08_mr21_recall_vs_density_and_compute_summary.png"
    fig.savefig(p8)
    plt.close(fig)
    saved.append(p8.name)

    return saved


def _update_cumulative_workbook(
    prev_wb_path: Path,
    out_wb_path: Path,
    st1: dict[str, Any],
    synth: dict[str, Any],
    st3a: dict[str, Any],
    st3b: dict[str, Any],
    st4: dict[str, Any],
) -> int:
    wb = load_workbook(prev_wb_path)
    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)

    def _add_sheet(name: str, blocks: list[tuple[str, list[dict[str, Any]]]]) -> None:
        if name in wb.sheetnames:
            del wb[name]
        ws = wb.create_sheet(title=name)
        r_idx = 1
        for title, rows in blocks:
            ws.cell(row=r_idx, column=1, value=title).font = Font(bold=True, size=11)
            r_idx += 1
            if not rows:
                r_idx += 1
                continue
            cols = list(rows[0].keys())
            for ci, c in enumerate(cols, start=1):
                cell = ws.cell(row=r_idx, column=ci, value=c)
                cell.fill = hdr_fill
                cell.font = hdr_font
            r_idx += 1
            for row in rows:
                for ci, c in enumerate(cols, start=1):
                    v = row.get(c, "")
                    if isinstance(v, (list, dict)):
                        v = json.dumps(v)
                    ws.cell(row=r_idx, column=ci, value=v)
                r_idx += 1
            r_idx += 1

    _add_sheet(
        "MR21_SAAI_Audit_Synth",
        [
            ("Official Zenodo 7867080 SAAI Scenarios Audit", st1["audit"]["scenarios"]),
            ("Zenodo 7867080 Covariance Conditioning Audit", st1["cov_rows"]),
            ("Controlled Synthetic 3D AOS SAAI Benchmark (Pixel Metrics)", synth["rows"]),
        ],
    )
    _add_sheet(
        "MR21_Sup_SAHI_Belongings",
        [
            ("Real AOS TRAIN+VALID: Approaches 1–7 vs Exact Canonical MR-25", st3a["approach_rows"]),
            ("POP dev200: Approach 8 Anomaly-Guided Selective SAHI Tiling", st3b["pop_rows"]),
            ("ForestBelongings (214 Dev Imgs): Per-Category RX Fire Rates", st4["cat_summary_rows"]),
            ("ForestBelongings (214 Dev Imgs): Belonging Confusion & Person Recall", st4["fb_det_rows"]),
        ],
    )
    out_wb_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_wb_path)
    return len(wb.sheetnames)


def _log_wandb_mr21(
    args: argparse.Namespace,
    st1: dict[str, Any],
    synth: dict[str, Any],
    st3a: dict[str, Any],
    st3b: dict[str, Any],
    st4: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    wcfg = wandb_config_from_args(args)
    if not wcfg.run_name:
        wcfg = WandbConfig(
            mode=wcfg.mode,
            project=wcfg.project,
            entity=wcfg.entity,
            run_name="mr21_saai_through_foliage_20261212",
            group=wcfg.group or "mr21_saai_through_foliage",
            tags=wcfg.tags or ("mr21", "saai", "rx_anomaly", "aos", "pop_sahi", "forestbelongings", "sar_evaluation"),
            directory=wcfg.directory,
            local_root=wcfg.local_root,
            phase=wcfg.phase if wcfg.phase != "unclassified" else "mr21_saai_through_foliage",
        )
    config_payload = {
        "experiment_id": "mr21_saai_through_foliage",
        "zenodo_record": 7867080,
        "device": str(device),
        "aos_viewpoints": len(st3a["vp_list"]),
        "pop_eval_images": 200,
        "forestbelongings_dev_images": 214,
        "retraining": False,
        "protected_test_accessed": False,
    }
    tracker = ExperimentTracker.start(wcfg, config=config_payload, job_type="evaluation")

    rows_425 = [r for r in st3a["approach_rows"] if abs(r["fp_budget"] - 0.425) < 1e-6]
    def _find_aos(m: str, a: str, k: str) -> float:
        for r in rows_425:
            if r["model"] == m and r["approach"] == a:
                return float(r[k])
        return 0.0

    pseudo_mr25_r25 = _find_aos("dino_unet_pseudo_16c7", "3_exact_mr25", "loso_R25")
    pseudo_mr25_fp = _find_aos("dino_unet_pseudo_16c7", "3_exact_mr25", "loso_FP25")
    pseudo_mr25_froc = _find_aos("dino_unet_pseudo_16c7", "3_exact_mr25", "pooled_FROC25_0425")
    pseudo_rerank_r25 = _find_aos("dino_unet_pseudo_16c7", "5a_saai_D_rerank_mr25", "loso_R25")
    pseudo_rescue_r25 = _find_aos("dino_unet_pseudo_16c7", "6_saai_D_rescue_mr25", "loso_R25")
    pure_saai_d_r25 = _find_aos("pure_saai_thermal_1d_hot", "4_saai_alone_D_continuous_rx_then_integrate", "loso_R25")
    pure_saai_d_froc = _find_aos("pure_saai_thermal_1d_hot", "4_saai_alone_D_continuous_rx_then_integrate", "pooled_FROC25_0425")

    # Best selective SAHI on POP for dino_unet_pseudo_mask (top2 of 2x2 and top3 of 3x3 vs full 2x2/3x3)
    pop_p = {r["mode"]: r for r in st3b["pop_rows"] if r["model"] == "dino_unet_pseudo_mask"}
    fb_by_m = {r["method"]: r for r in st4["fb_det_rows"]}

    summary = {
        "zenodo_7867080_md5_verified": bool(st1["audit"]["md5_matches_official"]),
        "aos_pseudo_exact_mr25_loso_R25": pseudo_mr25_r25,
        "aos_pseudo_exact_mr25_loso_FP25": pseudo_mr25_fp,
        "aos_pseudo_exact_mr25_pooled_FROC25": pseudo_mr25_froc,
        "aos_pseudo_saai_rerank_loso_R25": pseudo_rerank_r25,
        "aos_pseudo_saai_rescue_loso_R25": pseudo_rescue_r25,
        "aos_pure_saai_D_loso_R25": pure_saai_d_r25,
        "aos_pure_saai_D_pooled_FROC25": pure_saai_d_froc,
        "aos_saai_overhead_ms_vp": st3a["saai_mean_ms"],
        "pop_pseudo_ff_FROC25": float(pop_p["A_full_frame_256x320"]["FROC25_0425"]),
        "pop_pseudo_sel2x2_top2_FROC25": float(pop_p["8_SAAI_Sel_2x2_top2_plus_FF"]["FROC25_0425"]),
        "pop_pseudo_sel2x2_top2_ms": float(pop_p["8_SAAI_Sel_2x2_top2_plus_FF"]["est_latency_ms"]),
        "pop_pseudo_full2x2_FROC25": float(pop_p["Full_2x2_plus_FF"]["FROC25_0425"]),
        "pop_pseudo_full2x2_ms": float(pop_p["Full_2x2_plus_FF"]["est_latency_ms"]),
        "pop_pseudo_sel3x3_top3_FROC25": float(pop_p["8_SAAI_Sel_3x3_top3_plus_FF"]["FROC25_0425"]),
        "pop_pseudo_sel3x3_top3_ms": float(pop_p["8_SAAI_Sel_3x3_top3_plus_FF"]["est_latency_ms"]),
        "pop_pseudo_full3x3_FROC25": float(pop_p["Full_3x3_plus_FF"]["FROC25_0425"]),
        "pop_pseudo_full3x3_ms": float(pop_p["Full_3x3_plus_FF"]["est_latency_ms"]),
        "fb_pure_rx_belonging_fp_per_img": float(fb_by_m["4_pure_rgb_rx_alerts_thr050"]["belonging_fp_per_img"]),
        "fb_yolo_standalone_belonging_fp_per_img": float(fb_by_m["rgb_yolo11s_train5000_standalone"]["belonging_fp_per_img"]),
        "fb_yolo_plus_rx_boost_belonging_fp_per_img": float(fb_by_m["rgb_yolo11s_train5000_plus_rx_boost_a20"]["belonging_fp_per_img"]),
        "rss_mib": _rss_mib(),
    }
    tracker.log(summary, step=1)
    tracker.update_summary(summary)

    # Aggregate-only W&B tables + native bar charts (zero raw media/predictions)
    try:
        tracker.log_table(
            "mr21_aos_approaches",
            columns=["model", "approach", "loso_R25", "loso_FP25", "pooled_FROC25_0425", "pooled_AP25", "empty_FP", "overhead_ms"],
            rows=[
                [r["model"], r["approach"], r["loso_R25"], r["loso_FP25"], r["pooled_FROC25_0425"], r["pooled_AP25"], r["empty_FP_at_sel_thr"], r["overhead_ms_vp"]]
                for r in rows_425
                if not r["model"].startswith("pure_saai_thermal_1d_abs")
            ],
        )
        tracker.log_table(
            "mr21_pop_selective_sahi",
            columns=["model", "mode", "est_latency_ms", "tile_gt_coverage", "eval_R25", "FROC25_0425", "small_R25", "AP25"],
            rows=[
                [r["model"], r["mode"], r["est_latency_ms"], r["tile_gt_coverage"], r["eval_R25"], r["FROC25_0425"], r["small_R25"], r["AP25"]]
                for r in st3b["pop_rows"]
            ],
        )
        t_fb = tracker.log_table(
            "mr21_forestbelongings_confusion",
            columns=["method", "confirmed_person_R25", "belonging_fp_per_img", "non_person_img_fp_rate", "alerts_per_img"],
            rows=[
                [r["method"], r["confirmed_person_R25"], r["belonging_fp_per_img"], r["non_person_img_fp_rate"], r["alerts_per_img"]]
                for r in st4["fb_det_rows"]
            ],
        )
        t_pseudo_aos = tracker.log_table(
            "mr21_aos_pseudo_approaches",
            columns=["approach", "loso_R25", "pooled_FROC25"],
            rows=[
                [r["approach"], r["loso_R25"], r["pooled_FROC25_0425"]]
                for r in rows_425
                if r["model"] == "dino_unet_pseudo_16c7"
            ]
            + [["4_pure_saai_D", pure_saai_d_r25, pure_saai_d_froc]],
        )
        t_pseudo_pop = tracker.log_table(
            "mr21_pop_pseudo_selective_sahi",
            columns=["mode", "FROC25_0425", "est_latency_ms"],
            rows=[[r["mode"], r["FROC25_0425"], r["est_latency_ms"]] for r in st3b["pop_rows"] if r["model"] == "dino_unet_pseudo_mask"],
        )
        if t_pseudo_aos is not None:
            tracker.log_native_bar(
                "aos_pseudo_loso_R25",
                t_pseudo_aos,
                label="approach",
                value="loso_R25",
                title="MR-21 AOS (DinoUNet Pseudo): LOSO R25 Across Approaches",
            )
        if t_pseudo_pop is not None:
            tracker.log_native_bar(
                "pop_selective_sahi_froc25",
                t_pseudo_pop,
                label="mode",
                value="FROC25_0425",
                title="MR-21 POP dev200 (Pseudo): Selective vs Full SAHI FROC25",
            )
        if t_fb is not None:
            tracker.log_native_bar(
                "fb_belonging_fp_per_img",
                t_fb,
                label="method",
                value="belonging_fp_per_img",
                title="MR-21 ForestBelongings: Belonging-Confusion FP/Image",
            )
    except Exception as exc:
        print(f"[W&B warning] Native table/chart logging skipped: {exc}", flush=True)

    run_obj = getattr(tracker, "_run", None)
    run_info = {
        "run_id": getattr(run_obj, "id", None),
        "run_name": getattr(run_obj, "name", None),
        "run_url": getattr(run_obj, "url", None),
    }
    tracker.finish()
    return run_info


def main() -> None:
    parser = argparse.ArgumentParser(description="MR-21: Synthetic Aperture Anomaly Imaging (SAAI) for Through-Foliage SAR Detection")
    parser.add_argument("--data-root", type=Path, default=None, help="Override external LogXY data/outputs root.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--yolo-python", type=Path, default=None, help="Path to .venv-yolo python executable.")
    add_wandb_arguments(parser)
    args = parser.parse_args()

    paths = ProjectPaths.from_environment(root=_REPO_ROOT)
    data_root = args.data_root if args.data_root is not None else paths.data.parent
    yolo_py = args.yolo_python if args.yolo_python is not None else (data_root / ".venv-yolo" / "bin" / "python")
    device = _resolve_device(args.device)
    out_dir = data_root / "outputs" / "mr21_saai_through_foliage"
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = _REPO_ROOT / "docs" / "benchmarks" / "mr21_saai_through_foliage_20261212"
    bench_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(f"=== MR-21 SAAI Through-Foliage Pipeline (device={device}) ===", flush=True)

    # Stage 1: Official Zenodo 7867080 audit & reproduction
    st1 = run_stage1_zenodo_saai(data_root, out_dir, yolo_py, device)

    # Stage 2: Controlled synthetic 3D AOS SAAI benchmark
    print("\n[MR-21 Stage 2] Running controlled synthetic 3D AOS SAAI benchmark (12 scenarios x 5 methods) ...", flush=True)
    synth = run_synthetic_saai_benchmark_suite(seed=20261212)
    print(f"  Completed synthetic suite: {len(synth['rows'])} rows.", flush=True)

    # Stage 3A: Real AOS TRAIN+VALID Approaches 1–7 vs exact canonical MR-25
    st3a = run_stage3a_aos_approaches_1_to_7(data_root)

    # Stage 3B: POP Approach 8 Anomaly-Guided Selective SAHI
    st3b = run_stage3b_selective_sahi_pop(data_root, device)

    # Stage 4: ForestBelongings non-person confusion audit
    st4 = run_stage4_forestbelongings(data_root, out_dir, yolo_py, device)

    # Stage 5: Visualizations, Workbook, Sanitized Repo Exports & Online W&B
    print("\n[MR-21 Stage 5] Generating 8 visualizations, 65-sheet workbook, repo CSV/JSON & W&B ...", flush=True)
    vis_files = _generate_8_visualizations(out_dir / "visualizations", st1, synth, st3a, st3b, st4)

    prev_wb = data_root / "outputs" / "mr26b_reconciliation_sahi" / "LogXY_Benchmark_20261212_mr26b.xlsx"
    out_wb = out_dir / "LogXY_Benchmark_20261212_mr21.xlsx"
    n_sheets = _update_cumulative_workbook(prev_wb, out_wb, st1, synth, st3a, st3b, st4)
    print(f"  Saved cumulative workbook ({n_sheets} sheets): {out_wb.name}", flush=True)

    # Export sanitized CSV/JSON to repository docs/benchmarks/mr21_saai_through_foliage_20261212/
    _write_csv(bench_dir / "zenodo7867080_covariance_audit.csv", st1["cov_rows"])
    _write_csv(bench_dir / "zenodo7867080_reproduction_methods.csv", st1["repro_rows"])
    _write_csv(bench_dir / "zenodo7867080_rgb_unannotated_diag.csv", st1["rgb_diag_rows"])
    _write_csv(bench_dir / "synthetic_saai_benchmark.csv", synth["rows"])
    _write_csv(bench_dir / "aos_real_approaches_1_to_7.csv", st3a["approach_rows"])
    _write_csv(bench_dir / "aos_real_per_scene_loso.csv", st3a["per_scene_rows"])
    _write_csv(bench_dir / "pop_approach8_selective_sahi.csv", st3b["pop_rows"])
    _write_csv(bench_dir / "forestbelongings_category_rx_rates.csv", st4["cat_summary_rows"])
    _write_csv(bench_dir / "forestbelongings_detector_confusion.csv", st4["fb_det_rows"])

    wb_info = _log_wandb_mr21(args, st1, synth, st3a, st3b, st4, device)

    summary_json = {
        "experiment_id": "mr21_saai_through_foliage",
        "date": "2026-12-12",
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "rss_mib": _rss_mib(),
        "workbook_name": out_wb.name,
        "workbook_sheets": n_sheets,
        "visualizations": vis_files,
        "wandb": wb_info,
        "zenodo_7867080_audit": st1["audit"],
        "rgb_ckpt_sha256": st1["rgb_ckpt_hashes"],
        "synthetic_cal_thresholds": synth["calibration_thresholds"],
        "aos_saai_overhead_ms_vp": st3a["saai_mean_ms"],
        "pop_anom_routing_ms_img": st3b["anom_ms_img"],
    }
    (bench_dir / "mr21_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    (out_dir / "mr21_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== MR-21 COMPLETE in {summary_json['elapsed_seconds']}s | workbook={n_sheets} sheets | "
        f"W&B={wb_info.get('run_id')} ({wb_info.get('run_url')}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
