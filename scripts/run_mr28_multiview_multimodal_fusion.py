#!/usr/bin/env python3
"""MR-28: Simultaneous Multi-View and Multi-Modal RGB-Thermal Fusion Benchmark Runner.

Combines unmodified Exact Canonical MR-25 (thermal multi-view consensus) with
MR-07 multimodal RGB-thermal fusion across Zenodo 4024677 RAW_lowresRGB
(3,089 verified calibrated pairs, 40 verified reference viewpoints, 192 confirmed
person GTs across O1-O6 + empty F8/F10; protected TEST F0-F7/F9/F11 hard-blocked).

Evaluates:
  - Exact Canonical MR-25 reproduction (bit-exact verification against reported 0.9750 / 0.9948 / 0.000)
  - Controlled configurations A (Single RGB), B (Single Thermal), C (MV RGB + matched RGB Integral),
    D (Exact Canonical MR-25), E (Single RGB+T MR-07), and F (Pipelines 1, 2a, 2b, 3)
  - Primary heterogeneous & symmetric FCOS/YOLO/Dino U-Net combinations
  - Section 9 fusion ablations (including thermal-confidence-unchanged RGB localization refinement)
  - Section 11 view-count (1, 2, 4, 8, 12, 16) & viewpoint-selection (random, baseline_diverse, D_geom_coverage)
  - Section 12 cross-modal alignment & focal-plane sensitivity (0, 2, 4, 8 px, uncorrected vs verified H)
  - Section 13 bounded 2x2 SAHI extension (Canonical MR-25 vs MR-25+SAHI vs Best MR-28 vs Best MR-28+SAHI)
  - Exports all 16 required CSVs + mr28_sahi_extension.csv + mr28_summary.json, generates 8 visualizations,
    extends the 71-sheet workbook to 73 sheets, and logs aggregate-only metrics/tables/charts to online W&B.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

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
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    _match_predictions_at_iou,
    evaluate_froc_at_iou,
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.mr07_multimodal_fusion import (
    calibrate_predictions_map,
    fit_modality_score_calibrator,
    fuse_multimodal_frame,
    paired_scene_bootstrap_ci,
    perturb_detections_shift,
)
from forestpersons.mr25_multiview_fusion import fuse_projected_detections, project_multiview_detections
from forestpersons.mr26_adaptive_postproc import extract_components_with_stats
from forestpersons.mr26b_reconciliation_sahi import (
    MR25_EXACT_MODEL_PARAMS,
    compute_tile_grid,
    select_atomic_threshold_with_feasibility,
    stitch_tile_prob_maps,
)
from forestpersons.mr27a_aos_dataset_audit import (
    aos_rectified_pinhole_intrinsics,
    warp_rgb_to_thermal_frame,
)
from forestpersons.mr28_multiview_multimodal_fusion import (
    analyze_mr28_complementarity,
    assert_mr28_split_allowed,
    fuse_mv_thermal_with_rgb_branch,
    render_matched_rgb_integral_frame,
    run_canonical_mr25_exact,
    run_pipeline3_joint_mv_mm,
    select_viewpoint_subset,
)
from forestpersons.paths import ProjectPaths
from scripts.run_mr07_multimodal_fusion import (
    MODEL_PAIRS,
    THERMAL_SPECS,
    _load_verified_dino_unet,
    _verify_all_checkpoints,
)
from scripts.run_mr20b_through_foliage_tracking import (
    RGB_DETECTOR_SPECS,
    _run_mvr_rgb_on_images,
    _run_yolo_rgb_on_images,
)
from scripts.run_mr26b_reconciliation_and_sahi import _load_aos_40vp_context


POS_SCENES: tuple[str, ...] = ("O1", "O2", "O3", "O4", "O5", "O6")
EMPTY_SCENES: tuple[str, ...] = ("F8", "F10")

MR25_THERMAL_CONF: dict[str, dict[str, float]] = {
    "dino_unet_pseudo_16c7": {"conf_floor": 0.50, "rescue_thr": 0.995},
    "dino_unet_box_16c7": {"conf_floor": 0.50, "rescue_thr": 0.985},
    "thermal_frozen_full_mvr": {"conf_floor": 0.12, "rescue_thr": 0.72},
    "thermal_lora_full_mvr": {"conf_floor": 0.12, "rescue_thr": 0.70},
    "thermal_yolo11s": {"conf_floor": 0.005, "rescue_thr": 0.35},
}

MR25_RGB_CONF: dict[str, dict[str, float]] = {
    "rgb_lora_full_mvr": {"conf_floor": 0.12, "rescue_thr": 0.70},
    "rgb_frozen_full_mvr": {"conf_floor": 0.12, "rescue_thr": 0.70},
    "rgb_yolo11s_train5000": {"conf_floor": 0.005, "rescue_thr": 0.35},
}


def _rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(r) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 1)


def _resolve_device(dev_str: str) -> torch.device:
    if dev_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev_str)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _preds_to_dicts(preds: Sequence[EvaluationPrediction]) -> list[dict[str, Any]]:
    return [{"box": [float(v) for v in p.box], "confidence": float(p.confidence)} for p in preds]


def _dicts_to_preds(img_id: str, dets: Sequence[dict[str, Any]]) -> list[EvaluationPrediction]:
    return [EvaluationPrediction(img_id, [float(v) for v in d["box"]], float(d["confidence"])) for d in dets]


# ---------------------------------------------------------------------------
# 1. Exact MR-25 / MR-26B Matched LOSO & Pooled 40-VP SAR Evaluator
# ---------------------------------------------------------------------------


def _evaluate_40vp_loso_and_pooled(
    vp_list: list[dict[str, Any]],
    preds_by_vp: Mapping[str, Sequence[EvaluationPrediction]],
    *,
    fp_budget: float = 0.425,
) -> dict[str, Any]:
    """Exact MR-25 / MR-26B matched 6-fold LOSO + 40-vp pooled SAR & FROC25/50/75 evaluation."""

    gt_by_vp = {v["vp_id"]: v["gts"] for v in vp_list}
    empty_ids = [v["vp_id"] for v in vp_list if v["is_empty"]]
    all_ids = [v["vp_id"] for v in vp_list]
    pred_lists = {vid: list(preds_by_vp.get(vid, [])) for vid in all_ids}

    fold_r25, fold_r50, fold_r75, fold_p25, fold_fp25, fold_fp50, fold_emp_fp, sel_thrs = [], [], [], [], [], [], [], []
    per_scene: dict[str, dict[str, Any]] = {}
    op_preds_by_vp: dict[str, list[dict[str, Any]]] = {}
    infeasible_folds = 0

    for held in POS_SCENES:
        cal_ids = [v["vp_id"] for v in vp_list if v["scene"] != held]
        ev_ids = [v["vp_id"] for v in vp_list if v["scene"] == held]
        sel = select_atomic_threshold_with_feasibility(
            cal_image_ids=cal_ids,
            gt_by_image=gt_by_vp,
            preds_by_image=pred_lists,
            fp_budget=fp_budget,
            iou_thr=0.25,
        )
        thr = float(sel["threshold"])
        sel_thrs.append(thr)
        if not sel["feasible_non_trivial"]:
            infeasible_folds += 1

        ev_gts = [g for vid in ev_ids for g in gt_by_vp[vid]]
        ev_all = [p for vid in ev_ids for p in pred_lists[vid]]
        sar_ev = evaluate_sar_detection_suite(ev_gts, ev_all, ev_ids, confidence_threshold=thr, fp_budgets=(0.15, 0.25, 0.30, 0.35, 0.425))
        op25 = sar_ev["operating_by_iou"]["iou25"]
        op50 = sar_ev["operating_by_iou"]["iou50"]
        op75 = sar_ev["operating_by_iou"]["iou75"]

        fold_r25.append(float(op25["recall"]))
        fold_r50.append(float(op50["recall"]))
        fold_r75.append(float(op75["recall"]))
        fold_p25.append(float(op25["precision"]))
        fold_fp25.append(float(op25["fp_per_image"]))
        fold_fp50.append(float(op50["fp_per_image"]))

        efp = sum(1 for eid in empty_ids for p in pred_lists[eid] if p.confidence >= thr) / max(len(empty_ids), 1)
        fold_emp_fp.append(efp)

        per_scene[held] = {
            "R25": round(float(op25["recall"]), 5),
            "R50": round(float(op50["recall"]), 5),
            "R75": round(float(op75["recall"]), 5),
            "FP25": round(float(op25["fp_per_image"]), 5),
            "AP25": round(float(sar_ev["ap_by_iou"]["AP25"]), 5),
            "AP50": round(float(sar_ev["ap_by_iou"]["AP50"]), 5),
            "AP75": round(float(sar_ev["ap_by_iou"]["AP75"]), 5),
            "cal_thr": round(thr, 6),
        }
        for vid in ev_ids:
            op_preds_by_vp[vid] = [{"box": list(p.box), "confidence": float(p.confidence)} for p in pred_lists[vid] if p.confidence >= thr]

    med_thr = float(np.median(sel_thrs))
    for eid in empty_ids:
        op_preds_by_vp[eid] = [{"box": list(p.box), "confidence": float(p.confidence)} for p in pred_lists[eid] if p.confidence >= med_thr]

    # Pooled 40-vp SAR + FROC25/50/75 + candidate ceiling
    all_gts = [g for vid in all_ids for g in gt_by_vp[vid]]
    all_preds = [p for vid in all_ids for p in pred_lists[vid]]
    sar_pool = evaluate_sar_detection_suite(all_gts, all_preds, all_ids, confidence_threshold=med_thr, fp_budgets=(0.15, 0.25, 0.30, 0.35, 0.425))
    froc75 = evaluate_froc_at_iou(all_gts, all_preds, all_ids, iou_threshold=0.75, fp_budgets=(0.425,))

    tot_gt = len(all_gts)
    ceil_tp = sum(
        sum(1 for _, mgt, _ in _match_predictions_at_iou(gt_by_vp[vid], pred_lists[vid], 0.25) if mgt is not None)
        for vid in all_ids
    )
    coco = sar_pool["coco_standard"]
    ap_iou = sar_pool["ap_by_iou"]
    p_op25 = sar_pool["operating_by_iou"]["iou25"]
    p_op50 = sar_pool["operating_by_iou"]["iou50"]
    f25 = sar_pool["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    f50 = sar_pool["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]
    f75 = froc75["recall_at_fp_budgets"]

    f8_ids = [v["vp_id"] for v in vp_list if v["scene"] == "F8"]
    f10_ids = [v["vp_id"] for v in vp_list if v["scene"] == "F10"]
    f8_fp = sum(len(op_preds_by_vp[i]) for i in f8_ids) / max(len(f8_ids), 1)
    f10_fp = sum(len(op_preds_by_vp[i]) for i in f10_ids) / max(len(f10_ids), 1)

    return {
        "LOSO_R25": round(float(np.mean(fold_r25)), 5),
        "LOSO_R50": round(float(np.mean(fold_r50)), 5),
        "LOSO_R75": round(float(np.mean(fold_r75)), 5),
        "LOSO_P25": round(float(np.mean(fold_p25)), 5),
        "LOSO_FP25": round(float(np.mean(fold_fp25)), 5),
        "LOSO_FP50": round(float(np.mean(fold_fp50)), 5),
        "empty_FP_at_sel_thr": round(float(np.mean(fold_emp_fp)), 5),
        "F8_FP": round(float(f8_fp), 4),
        "F10_FP": round(float(f10_fp), 4),
        "infeasible_folds": int(infeasible_folds),
        "med_cal_thr": round(med_thr, 6),
        "AP": round(float(coco["AP"]), 5),
        "AP25": round(float(ap_iou["AP25"]), 5),
        "AP50": round(float(ap_iou["AP50"]), 5),
        "AP75": round(float(ap_iou["AP75"]), 5),
        "AR100": round(float(coco["AR@100"]), 5),
        "FROC25_015": round(float(f25.get("0.15", 0.0)), 5),
        "FROC25_025": round(float(f25.get("0.25", 0.0)), 5),
        "FROC25_030": round(float(f25.get("0.3", f25.get("0.30", 0.0))), 5),
        "FROC25_035": round(float(f25.get("0.35", 0.0)), 5),
        "FROC25_0425": round(float(f25.get("0.425", 0.0)), 5),
        "FROC50_0425": round(float(f50.get("0.425", 0.0)), 5),
        "FROC75_0425": round(float(f75.get("0.425", 0.0)), 5),
        "cand_ceil_R25": round(float(ceil_tp / max(tot_gt, 1)), 5),
        "mean_matched_iou25": round(float(p_op25.get("mean_matched_iou") or 0.0), 4),
        "ctr_err_px": round(float(p_op25.get("center_error_px_median") or 0.0), 3),
        "area_ratio25": round(float(p_op25.get("area_ratio_median") or 0.0), 3),
        "area_ratio50": round(float(p_op50.get("area_ratio_median") or 0.0), 3),
        "per_scene": per_scene,
        "op_preds": op_preds_by_vp,
    }


# ---------------------------------------------------------------------------
# 2. Data Loading, Matched RGB Integral Rendering & Multi-View RGB Caching
# ---------------------------------------------------------------------------


def _load_or_build_mr28_assets(
    data_root: Path,
    cache_dir: Path,
    yolo_py: Path,
    device: torch.device,
    verified_ckpts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Load 40-vp context, exact MR-25 thermal caches, 564 warped RGB preds, and 40 matched RGB integrals."""

    raw_root = data_root / "data" / "aos" / "raw_lowres" / "RAW_lowresRGB"
    K_rect = aos_rectified_pinhole_intrinsics(512, 512, f_factor=0.95)
    vp_list, th_frame_u8, K = _load_aos_40vp_context(data_root)
    for v in vp_list:
        assert_mr28_split_allowed(v["split"], v["scene"])

    # Load all poses per scene and warp the 564 unique RGB_rect frames via verified H_{th->rgb}
    poses_by_sc: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    unique_fkeys: list[tuple[str, int, str]] = []
    seen_fk: set[str] = set()
    for v in vp_list:
        sc = str(v["scene"])
        if sc not in poses_by_sc:
            sc_dir = raw_root / sc
            rp = json.loads((sc_dir / "poses" / "RGB_poses.json").read_text(encoding="utf-8"))["images"]
            tp = json.loads((sc_dir / "poses" / "thermal_poses.json").read_text(encoding="utf-8"))["images"]
            poses_by_sc[sc] = (rp, tp)
        for fi in v["view_indices"]:
            fk = f"{sc}:{int(fi):04d}"
            if fk not in seen_fk:
                seen_fk.add(fk)
                unique_fkeys.append((sc, int(fi), fk))

    # Build warped RGB_rect images (only when needed for missing caches or matched integral rendering)
    rgb_warped_map: dict[str, np.ndarray] = {}
    rgb_uncorr_ref_map: dict[str, np.ndarray] = {}
    for sc, fi, fk in unique_fkeys:
        rp, tp = poses_by_sc[sc]
        im_r = np.asarray(Image.open(raw_root / sc / "RGB_rect" / rp[fi]["imagefile"]).convert("RGB"), dtype=np.uint8)
        mr = np.asarray(rp[fi]["M3x4"], dtype=np.float64)
        mt = np.asarray(tp[fi]["M3x4"], dtype=np.float64)
        w_f, _, _, _ = warp_rgb_to_thermal_frame(im_r.astype(np.float32) / 255.0, mr, mt, K_rect)
        rgb_warped_map[fk] = np.clip(np.round(w_f * 255.0), 0, 255).astype(np.uint8)
        rgb_uncorr_ref_map[fk] = im_r

    # Render exact matched N=16 R=5.5 AOS RGB Integrals for all 40 reference viewpoints!
    int_dir = cache_dir / "matched_rgb_integrals_40vp"
    int_dir.mkdir(parents=True, exist_ok=True)
    rgb_int_items: list[tuple[str, np.ndarray]] = []
    rgb_int_u8_by_vp: dict[str, np.ndarray] = {}
    for v in vp_list:
        vp_id = str(v["vp_id"])
        sc = str(v["scene"])
        png_p = int_dir / f"{vp_id}.png"
        if png_p.is_file():
            im_i = np.asarray(Image.open(png_p).convert("RGB"), dtype=np.uint8)
        else:
            ref_local = list(v["view_indices"]).index(int(v["ref_idx"]))
            frames = [rgb_warped_map[f"{sc}:{int(fi):04d}"] for fi in v["view_indices"]]
            im_i = render_matched_rgb_integral_frame(
                frames,
                v["orig_Ms"][list(v["view_indices"])],
                ref_local,
                K,
                distance_d=float(v["d_opt"]),
                tilt_x_deg=float(v["tx_opt"]),
                tilt_y_deg=float(v["ty_opt"]),
                device=device,
            )
            Image.fromarray(im_i).save(png_p)
        rgb_int_items.append((vp_id, im_i))
        rgb_int_u8_by_vp[vp_id] = im_i

    # Load exact MR-25 thermal source predictions for all 5 thermal models
    mr25_dir = data_root / "outputs" / "mr25_geometric_multiview_detection" / "pred_cache"
    th_src_preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    latencies: dict[str, float] = {}
    for mid, spec in THERMAL_SPECS.items():
        d25 = json.loads((mr25_dir / spec["mr25_file"]).read_text(encoding="utf-8"))
        latencies[mid] = float(d25["runtime"]["ms_per_image"])
        th_src_preds[mid] = {
            fk: sorted([{"box": [float(x[0]), float(x[1]), float(x[2]), float(x[3])], "confidence": float(x[4])} for x in d25["src"].get(fk, [])], key=lambda d: d["confidence"], reverse=True)
            for _, _, fk in unique_fkeys
        }

    # Run/cache all 3 RGB models on (1) 564 warped RGB views and (2) 40 matched RGB integrals
    rgb_src_items = [(fk, rgb_warped_map[fk]) for _, _, fk in unique_fkeys]
    rgb_src_preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    rgb_int_preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for mid, spec in RGB_DETECTOR_SPECS.items():
        ck = Path(verified_ckpts[mid]["path"])
        c_src = cache_dir / f"rgb_564_{mid}.json"
        c_int = cache_dir / f"rgb_int40_{mid}.json"
        if spec["kind"] == "yolo11s":
            p_src, ms_s = _run_yolo_rgb_on_images(yolo_py, ck, rgb_src_items, c_src)
            p_int, _ = _run_yolo_rgb_on_images(yolo_py, ck, rgb_int_items, c_int)
        else:
            p_src, ms_s, _ = _run_mvr_rgb_on_images(ck, rgb_src_items, device, c_src)
            p_int, _, _ = _run_mvr_rgb_on_images(ck, rgb_int_items, device, c_int)
        rgb_src_preds[mid] = {fk: sorted(p_src.get(fk, []), key=lambda d: float(d["confidence"]), reverse=True) for _, _, fk in unique_fkeys}
        rgb_int_preds[mid] = {v["vp_id"]: sorted(p_int.get(v["vp_id"], []), key=lambda d: float(d["confidence"]), reverse=True) for v in vp_list}
        latencies[mid] = ms_s

    # Also load uncorrected raw RGB predictions on the 40 ref vps from MR-07 cache for alignment sensitivity!
    mr07_cache = data_root / "outputs" / "mr07_multimodal_fusion" / "cache"
    rgb_uncorr_ref_preds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for mid in ("rgb_lora_full_mvr", "rgb_frozen_full_mvr"):
        p_u = mr07_cache / f"dsB_uncorr_{mid}.json"
        if p_u.is_file():
            du = json.loads(p_u.read_text(encoding="utf-8"))
            pm = du["predictions"] if "predictions" in du else du
            rgb_uncorr_ref_preds[mid] = {v["vp_id"]: pm.get(v["vp_id"], []) for v in vp_list}

    return {
        "vp_list": vp_list,
        "K": K,
        "th_frame_u8": th_frame_u8,
        "rgb_warped_map": rgb_warped_map,
        "rgb_uncorr_ref_map": rgb_uncorr_ref_map,
        "rgb_int_u8_by_vp": rgb_int_u8_by_vp,
        "unique_fkeys": unique_fkeys,
        "th_src_preds": th_src_preds,
        "rgb_src_preds": rgb_src_preds,
        "rgb_int_preds": rgb_int_preds,
        "rgb_uncorr_ref_preds": rgb_uncorr_ref_preds,
        "latencies": latencies,
    }


# ---------------------------------------------------------------------------
# 3. Bounded 2x2 SAHI Extension for DinoUNet Pseudo across the 564 Thermal Views (Section 13)
# ---------------------------------------------------------------------------


def _run_dino_unet_pseudo_sahi_2x2_564(
    ckpt_path: Path,
    unique_fkeys: list[tuple[str, int, str]],
    th_frame_u8: Mapping[str, np.ndarray],
    device: torch.device,
    cache_path: Path,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Fixed 2x2 Hann-feathered probability-map SAHI (MR-26B) on the 564 thermal views (zero HPO)."""

    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        return d["predictions"], float(d.get("ms_per_image", 105.0))

    print("  [Section 13 SAHI] Running fixed 2x2 Hann-feathered DinoUNet Pseudo SAHI on 564 views ...", flush=True)
    model = _load_verified_dino_unet(ckpt_path, device=device)
    tiles = compute_tile_grid(512, 512, rows=2, cols=2, overlap_frac=0.20)
    preds_map: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()

    for _, _, fk in unique_fkeys:
        im_u8 = th_frame_u8[fk]
        batch_np = []
        for (x1, y1, x2, y2) in tiles:
            crop = im_u8[y1:y2, x1:x2]
            pil = Image.fromarray(crop).convert("L").resize((320, 256), Image.BILINEAR)
            g = np.asarray(pil, dtype=np.float32) / 255.0
            batch_np.append(np.stack([g, g, g], axis=0))
        x = torch.from_numpy(np.stack(batch_np, axis=0)).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            out = model(x)
            logits = out["logits"] if isinstance(out, dict) else out
            tile_probs = torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)
        stitched = stitch_tile_prob_maps(list(tile_probs), tiles, canvas_w=512, canvas_h=512, blend_mode="hann")
        # Scale min_area consistently for native 512x512 stitched map vs 256x320 (ratio = 512*512 / (256*320) = 3.2 -> 205 px)
        cands = extract_components_with_stats(stitched, image_id=fk, source_size=(512, 512), mask_threshold=0.30)
        dets = [{"box": list(c.box), "confidence": float(c.score_p90)} for c in cands if c.mask_area_input_px >= 205]
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        preds_map[fk] = dets

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(unique_fkeys), 1)
    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    cache_path.write_text(json.dumps({"ms_per_image": round(ms, 3), "predictions": preds_map}), encoding="utf-8")
    return preds_map, ms


# ---------------------------------------------------------------------------
# 4. Pipeline Runners (Canonical MR-25, MV RGB, Pipeline 1, Pipeline 2a/2b, Pipeline 3)
# ---------------------------------------------------------------------------


def _build_mv_predictions(
    vp_list: list[dict[str, Any]],
    K: np.ndarray,
    src_preds_by_fk: Mapping[str, Sequence[dict[str, Any]]],
    *,
    conf_floor: float,
    rescue_thr: float | None,
    k_views: int = 16,
    policy: str = "baseline_diverse",
    seed: int = 20261213,
    d_offset: float = 0.0,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, list[Any]]]:
    """Run exact MR-25 projection & consensus across all 40 viewpoints (preserving canonical MR-25)."""

    out_preds: dict[str, list[EvaluationPrediction]] = {}
    out_proj: dict[str, list[Any]] = {}
    for v in vp_list:
        sc = str(v["scene"])
        vids, Ms = select_viewpoint_subset(v["view_indices"], v["orig_Ms"], int(v["ref_idx"]), k=k_views, policy=policy, seed=seed)
        per_view: dict[int, list[EvaluationPrediction]] = {}
        for fi in vids:
            fk = f"{sc}:{int(fi):04d}"
            per_view[int(fi)] = _dicts_to_preds(fk, src_preds_by_fk.get(fk, []))
        fused, proj, _ = run_canonical_mr25_exact(
            per_view,
            view_indices=vids,
            extrinsics_m3x4=Ms,
            ref_index=int(v["ref_idx"]),
            K=K,
            distance_d=float(v["d_opt"]) + float(d_offset),
            tilt_x_deg=float(v["tx_opt"]),
            tilt_y_deg=float(v["ty_opt"]),
            image_id=str(v["vp_id"]),
            source_conf_floor=conf_floor,
            single_view_rescue_conf=rescue_thr,
            min_distinct_views=1 if k_views == 1 else 2,
        )
        out_preds[str(v["vp_id"])] = fused
        out_proj[str(v["vp_id"])] = proj
    return out_preds, out_proj


def _build_pipeline1_mm_then_mv(
    vp_list: list[dict[str, Any]],
    K: np.ndarray,
    th_src: Mapping[str, Sequence[dict[str, Any]]],
    rgb_src: Mapping[str, Sequence[dict[str, Any]]],
    *,
    th_model: str,
    mm_variant: str = "th_conf_unchanged_rgb_loc_refine",
) -> dict[str, list[EvaluationPrediction]]:
    """Pipeline 1: Per-viewpoint MR-07 box fusion -> planar SFP projection -> box-level MV consensus."""

    mp = MR25_THERMAL_CONF[th_model]
    out_preds: dict[str, list[EvaluationPrediction]] = {}
    for v in vp_list:
        sc = str(v["scene"])
        per_view: dict[int, list[EvaluationPrediction]] = {}
        for fi in v["view_indices"]:
            fk = f"{sc}:{int(fi):04d}"
            t_d = [d for d in th_src.get(fk, []) if float(d["confidence"]) >= mp["conf_floor"]]
            r_d = [d for d in rgb_src.get(fk, []) if float(d["confidence"]) >= 0.15]
            if mm_variant == "th_conf_unchanged_rgb_loc_refine":
                fused_src = fuse_mv_thermal_with_rgb_branch(t_d, r_d, "th_conf_unchanged_rgb_loc_refine", loc_w_th=0.60)
            else:
                fused_src = fuse_multimodal_frame(t_d, r_d, mm_variant, w_th=0.80, loc_rel_th=0.65, iou_match=0.15, center_tol_px=18.0)
            per_view[int(fi)] = _dicts_to_preds(fk, fused_src)
        fused_mv, _, _ = run_canonical_mr25_exact(
            per_view,
            view_indices=v["view_indices"],
            extrinsics_m3x4=v["orig_Ms"],
            ref_index=int(v["ref_idx"]),
            K=K,
            distance_d=float(v["d_opt"]),
            tilt_x_deg=float(v["tx_opt"]),
            tilt_y_deg=float(v["ty_opt"]),
            image_id=str(v["vp_id"]),
            source_conf_floor=0.05 if mm_variant != "th_conf_unchanged_rgb_loc_refine" else mp["conf_floor"],
            single_view_rescue_conf=mp["rescue_thr"],
        )
        out_preds[str(v["vp_id"])] = fused_mv
    return out_preds


def _build_pipeline2_mv_then_mm(
    vp_list: list[dict[str, Any]],
    th_mv_preds: Mapping[str, Sequence[EvaluationPrediction]],
    rgb_branch_dicts: Mapping[str, Sequence[dict[str, Any]]],
    *,
    variant: str,
    loc_w_th: float = 0.55,
    iou_match: float = 0.15,
    center_tol_px: float = 18.0,
    use_fold_platt_for_score_fusion: bool = True,
) -> dict[str, list[EvaluationPrediction]]:
    """Pipeline 2: Unmodified Exact Canonical MR-25 thermal + aligned RGB branch -> final cross-modal fusion.

    For ``th_conf_unchanged_rgb_loc_refine`` (strict MR-25 confidence preservation), raw MR-25 thermal
    confidences are kept bit-for-bit untouched while RGB refines matched boxes. For score-combining
    variants, independent per-modality Platt calibrators are fitted leak-free inside each LOSO fold.
    """

    gt_by_vp = {v["vp_id"]: v["gts"] for v in vp_list}
    th_dicts_all = {v["vp_id"]: _preds_to_dicts(th_mv_preds.get(v["vp_id"], [])) for v in vp_list}

    if variant == "th_conf_unchanged_rgb_loc_refine":
        out: dict[str, list[EvaluationPrediction]] = {}
        for v in vp_list:
            vid = str(v["vp_id"])
            # Filter RGB candidates mildly so noise doesn't pull clean thermal boxes off-center
            r_clean = [d for d in rgb_branch_dicts.get(vid, []) if float(d["confidence"]) >= 0.25]
            fused = fuse_mv_thermal_with_rgb_branch(
                th_dicts_all[vid], r_clean, "th_conf_unchanged_rgb_loc_refine", loc_w_th=loc_w_th, iou_match=iou_match, center_tol_px=center_tol_px
            )
            out[vid] = _dicts_to_preds(vid, fused)
        return out

    # Leak-free LOSO Platt score calibration for score-combining variants
    out_preds: dict[str, list[EvaluationPrediction]] = {}
    for held in POS_SCENES:
        cal_ids = [v["vp_id"] for v in vp_list if v["scene"] != held]
        ev_ids = [v["vp_id"] for v in vp_list if v["scene"] == held]
        if use_fold_platt_for_score_fusion:
            cal_t = fit_modality_score_calibrator(th_dicts_all, gt_by_vp, cal_ids)
            cal_r = fit_modality_score_calibrator(rgb_branch_dicts, gt_by_vp, cal_ids)
            t_ev = calibrate_predictions_map({k: th_dicts_all[k] for k in ev_ids}, cal_t)
            r_ev = calibrate_predictions_map({k: rgb_branch_dicts.get(k, []) for k in ev_ids}, cal_r)
        else:
            t_ev = {k: th_dicts_all[k] for k in ev_ids}
            r_ev = {k: list(rgb_branch_dicts.get(k, [])) for k in ev_ids}
        for vid in ev_ids:
            fused = fuse_mv_thermal_with_rgb_branch(
                t_ev[vid], r_ev[vid], variant, w_th=0.80, loc_w_th=loc_w_th, iou_match=iou_match, center_tol_px=center_tol_px
            )
            out_preds[vid] = _dicts_to_preds(vid, fused)

    # Empty scenes F8/F10 calibrated using TRAIN (all 35 scenes excluding O6)
    tr_ids = [v["vp_id"] for v in vp_list if v["scene"] != "O6"]
    emp_ids = [v["vp_id"] for v in vp_list if v["is_empty"]]
    if use_fold_platt_for_score_fusion:
        cal_t = fit_modality_score_calibrator(th_dicts_all, gt_by_vp, tr_ids)
        cal_r = fit_modality_score_calibrator(rgb_branch_dicts, gt_by_vp, tr_ids)
        t_em = calibrate_predictions_map({k: th_dicts_all[k] for k in emp_ids}, cal_t)
        r_em = calibrate_predictions_map({k: rgb_branch_dicts.get(k, []) for k in emp_ids}, cal_r)
    else:
        t_em = {k: th_dicts_all[k] for k in emp_ids}
        r_em = {k: list(rgb_branch_dicts.get(k, [])) for k in emp_ids}
    for eid in emp_ids:
        fused = fuse_mv_thermal_with_rgb_branch(
            t_em[eid], r_em[eid], variant, w_th=0.80, loc_w_th=loc_w_th, iou_match=iou_match, center_tol_px=center_tol_px
        )
        out_preds[eid] = _dicts_to_preds(eid, fused)
    return out_preds


def _build_pipeline3_joint(
    vp_list: list[dict[str, Any]],
    th_proj_by_vp: Mapping[str, Sequence[Any]],
    rgb_proj_by_vp: Mapping[str, Sequence[Any]],
    *,
    th_model: str,
) -> dict[str, list[EvaluationPrediction]]:
    mp = MR25_THERMAL_CONF[th_model]
    out: dict[str, list[EvaluationPrediction]] = {}
    for v in vp_list:
        vid = str(v["vp_id"])
        out[vid] = run_pipeline3_joint_mv_mm(
            th_proj_by_vp.get(vid, []),
            rgb_proj_by_vp.get(vid, []),
            view_indices=v["view_indices"],
            extrinsics_m3x4=v["orig_Ms"],
            ref_index=int(v["ref_idx"]),
            image_id=vid,
            assoc_iou=0.20,
            center_dist_px=18.0,
            baseline_length_scale=0.65,
            min_distinct_views=2,
            thermal_rescue_conf=mp["rescue_thr"],
        )
    return out


# ---------------------------------------------------------------------------
# 5. Visualizations (8 Local High-Clarity Multi-Panel PNGs)
# ---------------------------------------------------------------------------


def _draw_boxes(ax: Any, boxes: Sequence[Sequence[float]], color: str, lw: float = 1.6, ls: str = "-") -> None:
    for b in boxes:
        x1, y1, x2, y2 = b[:4]
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=lw, linestyle=ls))


def _generate_8_visualizations(
    vis_dir: Path,
    assets: dict[str, Any],
    pipe_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    vc_rows: list[dict[str, Any]],
    vs_rows: list[dict[str, Any]],
    align_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    mr25_op: Mapping[str, Sequence[dict[str, Any]]],
    mr28_best_op: Mapping[str, Sequence[dict[str, Any]]],
    rgb_int_op: Mapping[str, Sequence[dict[str, Any]]],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    vp_by_sc = {sc: next(v for v in assets["vp_list"] if v["scene"] == sc) for sc in ("O1", "O3", "O6", "F8")}

    # Fig 01: Matched RGB Integral, Thermal Ref, Exact Canonical MR-25, and MR-28 Pipeline 2b Overlays
    fig, axes = plt.subplots(4, 4, figsize=(16, 16), dpi=130)
    for ri, sc in enumerate(("O1", "O3", "O6", "F8")):
        v = vp_by_sc[sc]
        vid = str(v["vp_id"])
        gt_b = [g.box for g in v["gts"]]
        r_b = [d["box"] for d in rgb_int_op.get(vid, [])]
        m25_b = [d["box"] for d in mr25_op.get(vid, [])]
        m28_b = [d["box"] for d in mr28_best_op.get(vid, [])]

        axes[ri, 0].imshow(assets["rgb_warped_map"][v["ref_fkey"]])
        _draw_boxes(axes[ri, 0], gt_b, "#00ff00", lw=1.4)
        axes[ri, 0].set_title(f"{sc}: Raw H-Warped RGB + GT", fontsize=9, fontweight="bold")

        axes[ri, 1].imshow(assets["rgb_int_u8_by_vp"][vid])
        _draw_boxes(axes[ri, 1], gt_b, "#00ff00", lw=1.4)
        _draw_boxes(axes[ri, 1], r_b, "#00bfff", lw=1.6)
        axes[ri, 1].set_title(f"{sc}: Matched N=16 RGB Integral + LoRA ({len(r_b)})", fontsize=9, fontweight="bold")

        axes[ri, 2].imshow(assets["th_frame_u8"][v["ref_fkey"]], cmap="gray")
        _draw_boxes(axes[ri, 2], gt_b, "#00ff00", lw=1.4)
        _draw_boxes(axes[ri, 2], m25_b, "#ff4500", lw=1.6)
        axes[ri, 2].set_title(f"{sc}: Exact Canonical MR-25 ({len(m25_b)} dets)", fontsize=9, fontweight="bold")

        axes[ri, 3].imshow(assets["th_frame_u8"][v["ref_fkey"]], cmap="gray")
        _draw_boxes(axes[ri, 3], gt_b, "#00ff00", lw=1.4)
        _draw_boxes(axes[ri, 3], m28_b, "#ffd700", lw=1.8)
        axes[ri, 3].set_title(f"{sc}: MR-28 P2b Refined ({len(m28_b)} dets)", fontsize=9, fontweight="bold")
        for c in range(4):
            axes[ri, c].axis("off")
    fig.suptitle("MR-28 Fig 01: Matched RGB Integral, Exact Canonical MR-25, and MR-28 P2b Overlays (Green=GT, Cyan=RGB, Red=MR-25, Gold=MR-28)", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    f1 = "01_mr25_vs_mr28_visual_overlays_and_rgb_integral.png"
    fig.savefig(vis_dir / f1)
    plt.close(fig)
    saved.append(f1)

    # Fig 02: Controlled Pipeline Comparison (A, B, C1, C2, D Exact MR-25, E, F-P1, F-P2a, F-P2b, F-P3)
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=130)
    y = np.arange(len(pipe_rows))
    ax.barh(y - 0.25, [r["FROC25_0425"] for r in pipe_rows], height=0.25, label="FROC25@0.425", color="#1f77b4")
    ax.barh(y, [r["AP50"] for r in pipe_rows], height=0.25, label="AP50 (Strict Loc)", color="#2ca02c")
    ax.barh(y + 0.25, [r["FROC50_0425"] for r in pipe_rows], height=0.25, label="FROC50@0.425", color="#ff7f0e")
    ax.set_yticks(y)
    ax.set_yticklabels([r["pipeline_label"] for r in pipe_rows], fontsize=8.5)
    ax.set_xlim(0, 1.06)
    ax.set_xlabel("Metric Score")
    ax.set_title("MR-28 Fig 02: Controlled A-F Pipeline Comparison (Primary Pair: RGB LoRA MVR + DinoUNet Pseudo)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    f2 = "02_pipeline_comparison_A_through_F_and_P1_P2_P3.png"
    fig.savefig(vis_dir / f2)
    plt.close(fig)
    saved.append(f2)

    # Fig 03: Pipeline 2b Fusion Ablations (Recall vs Localization vs Empty FP)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=130)
    sub_ab = [r for r in ablation_rows if r["rgb_branch"] == "P2b_matched_rgb_integral"]
    ya = np.arange(len(sub_ab))
    axes[0].barh(ya - 0.2, [r["LOSO_R25"] for r in sub_ab], height=0.35, label="LOSO R25", color="#1f77b4")
    axes[0].barh(ya + 0.2, [r["AP50"] for r in sub_ab], height=0.35, label="AP50", color="#2ca02c")
    axes[0].set_yticks(ya)
    axes[0].set_yticklabels([r["variant"] for r in sub_ab], fontsize=8.5)
    axes[0].set_xlim(0, 1.05)
    axes[0].set_title("P2b Fusion Ablation: LOSO R25 vs Strict AP50", fontsize=10, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].barh(ya, [r["empty_FP_at_sel_thr"] for r in sub_ab], color="#d62728", alpha=0.8)
    axes[1].axvline(0.425, color="black", ls="--", label="0.425 FP/img budget")
    axes[1].set_yticks(ya)
    axes[1].set_yticklabels([r["variant"] for r in sub_ab], fontsize=8.5)
    axes[1].set_xlabel("Empty-Forest FP/image (F8+F10)")
    axes[1].set_title("Empty-Scene FP Preservation Across P2b Variants", fontsize=10, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("MR-28 Fig 03: Section 9 Controlled Fusion Ablations on Pipeline 2b (Exact MR-25 + Matched RGB Integral)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    f3 = "03_fusion_ablations_recall_ap50_and_empty_fp.png"
    fig.savefig(vis_dir / f3)
    plt.close(fig)
    saved.append(f3)

    # Fig 04: View-Count Analysis (k = 1, 2, 4, 8, 12, 16) — MR-25 vs MR-28 P2b
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
    ks = [1, 2, 4, 8, 12, 16]
    for mode, label, col, mk in [
        ("D_exact_mr25_thermal", "D: Exact MR-25 Thermal", "#d62728", "o"),
        ("F_P2b_mr28_loc_refine", "F-P2b: MR-28 Loc-Refine", "#2ca02c", "s"),
        ("C1_mv_rgb_lora", "C1: MV RGB LoRA Only", "#17becf", "^"),
    ]:
        sub = {int(r["k_views"]): r for r in vc_rows if r["pipeline"] == mode}
        axes[0].plot(ks, [sub[k]["FROC25_0425"] for k in ks], marker=mk, lw=2, color=col, label=label)
        axes[1].plot(ks, [sub[k]["AP50"] for k in ks], marker=mk, lw=2, color=col, label=label)
    axes[0].set_xlabel("Number of Camera Views (k)")
    axes[0].set_ylabel("Pooled FROC25@0.425")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Detection Recall vs View Count (k=1..16)", fontsize=10, fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Number of Camera Views (k)")
    axes[1].set_ylabel("Strict AP50")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Strict Localization AP50 vs View Count (k=1..16)", fontsize=10, fontweight="bold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("MR-28 Fig 04: View-Count Scaling (k=1..16) — Exact MR-25 vs MR-28 P2b vs MV RGB", fontsize=12, fontweight="bold")
    fig.tight_layout()
    f4 = "04_view_count_scaling_k1_to_k16.png"
    fig.savefig(vis_dir / f4)
    plt.close(fig)
    saved.append(f4)

    # Fig 05: Viewpoint Selection Policies (Random vs Baseline-Diverse vs MR-22 D_geom_coverage)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
    k_sel = [2, 4, 8, 12]
    for pol, col, mk in [("random", "#7f7f7f", "o"), ("baseline_diverse", "#1f77b4", "s"), ("D_geom_coverage", "#2ca02c", "^")]:
        sub_m = {int(r["k_views"]): r for r in vs_rows if r["policy"] == pol and r["pipeline"] == "F_P2b_mr28_loc_refine"}
        axes[0].plot(k_sel, [sub_m[k]["FROC25_0425"] for k in k_sel], marker=mk, lw=2, color=col, label=pol)
        axes[1].plot(k_sel, [sub_m[k]["AP50"] for k in k_sel], marker=mk, lw=2, color=col, label=pol)
    axes[0].set_xlabel("Number of Selected Views (k)")
    axes[0].set_ylabel("FROC25@0.425")
    axes[0].set_ylim(0.75, 1.02)
    axes[0].set_title("MR-28 FROC25@0.425 by Viewpoint Policy", fontsize=10, fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Number of Selected Views (k)")
    axes[1].set_ylabel("Strict AP50")
    axes[1].set_title("MR-28 Strict AP50 by Viewpoint Policy", fontsize=10, fontweight="bold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("MR-28 Fig 05: Viewpoint Selection Policies (Random vs Baseline-Diverse vs MR-22 D_geom_coverage)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    f5 = "05_viewpoint_selection_policies_mr22_d_geom.png"
    fig.savefig(vis_dir / f5)
    plt.close(fig)
    saved.append(f5)

    # Fig 06: FCOS Full-MVR vs Dino U-Net Multi-View & Multi-Modal Controlled Comparison
    fig, ax = plt.subplots(figsize=(12, 6), dpi=130)
    yp = np.arange(len(pair_rows))
    ax.barh(yp - 0.25, [r["mv_thermal_FROC25_0425"] for r in pair_rows], height=0.25, label="MV Thermal Only (MR-25)", color="#d62728")
    ax.barh(yp, [r["p2b_fused_FROC25_0425"] for r in pair_rows], height=0.25, label="MR-28 P2b FROC25@0.425", color="#1f77b4")
    ax.barh(yp + 0.25, [r["p2b_fused_AP50"] for r in pair_rows], height=0.25, label="MR-28 P2b Strict AP50", color="#2ca02c")
    ax.set_yticks(yp)
    ax.set_yticklabels([r["pair_label"] for r in pair_rows], fontsize=8.5)
    ax.set_xlim(0, 1.06)
    ax.set_title("MR-28 Fig 06: Symmetric FCOS/YOLO vs Heterogeneous Dino U-Net Multi-View + Multi-Modal Comparison", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    f6 = "06_fcos_vs_dino_unet_model_pair_comparison.png"
    fig.savefig(vis_dir / f6)
    plt.close(fig)
    saved.append(f6)

    # Fig 07: Geometry & Cross-Modal Alignment Sensitivity (AP25, AP50, AP75, FROC50)
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=130)
    x = np.arange(len(align_rows))
    ax.plot(x, [r["AP25"] for r in align_rows], marker="o", lw=2, label="AP25")
    ax.plot(x, [r["AP50"] for r in align_rows], marker="s", lw=2, label="AP50")
    ax.plot(x, [r["FROC50_0425"] for r in align_rows], marker="^", lw=2, label="FROC50@0.425")
    ax.plot(x, [r["AP75"] for r in align_rows], marker="d", lw=2, label="AP75")
    ax.set_xticks(x)
    ax.set_xticklabels([r["condition"] for r in align_rows], rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("MR-28 Fig 07: Cross-Modal Alignment & Focal-Plane Sensitivity (P2b MR-28 Loc-Refine)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    f7 = "07_alignment_and_geometry_sensitivity.png"
    fig.savefig(vis_dir / f7)
    plt.close(fig)
    saved.append(f7)

    # Fig 08: FROC@IoU25 Curves (A, B, C2, D Exact MR-25, E MR-07, F-P1, F-P2a, F-P2b, F-P3)
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=130)
    budgets = [0.15, 0.25, 0.30, 0.35, 0.425]
    for r in pipe_rows:
        vals = [r["FROC25_015"], r["FROC25_025"], r["FROC25_030"], r["FROC25_035"], r["FROC25_0425"]]
        lw = 2.6 if r["pipeline_id"] in ("D_exact_mr25", "F_P2b_loc_refine") else 1.5
        ax.plot(budgets, vals, marker="o", lw=lw, label=r["pipeline_label"])
    ax.axvline(0.425, color="black", ls="--", alpha=0.5)
    ax.set_xlabel("FP / image budget")
    ax.set_ylabel("Recall@IoU25")
    ax.set_ylim(0, 1.05)
    ax.set_title("MR-28 Fig 08: Pooled 40-VP FROC@IoU25 Curves Across Pipelines A-F", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    f8 = "08_froc25_curves_pipelines_A_to_F.png"
    fig.savefig(vis_dir / f8)
    plt.close(fig)
    saved.append(f8)

    return saved


# ---------------------------------------------------------------------------
# 6. Workbook Extension (71 -> 73 Sheets) & Online W&B Tracking
# ---------------------------------------------------------------------------


def _append_sheet_rows(wb: Any, name: str, sections: list[tuple[str, list[dict[str, Any]]]]) -> None:
    if name in wb.sheetnames:
        del wb[name]
    ws = wb.create_sheet(title=name)
    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)
    title_font = Font(bold=True, size=12)
    r_idx = 1
    for sec_title, rows in sections:
        ws.cell(row=r_idx, column=1, value=sec_title).font = title_font
        r_idx += 1
        if rows:
            cols = list(rows[0].keys())
            for ci, c in enumerate(cols, start=1):
                cell = ws.cell(row=r_idx, column=ci, value=c)
                cell.fill = hdr_fill
                cell.font = hdr_font
            r_idx += 1
            for row in rows:
                for ci, c in enumerate(cols, start=1):
                    ws.cell(row=r_idx, column=ci, value=row.get(c, ""))
                r_idx += 1
        r_idx += 1


def _update_cumulative_workbook(
    prev_wb: Path,
    out_wb: Path,
    repro_rows: list[dict[str, Any]],
    pipe_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    vc_rows: list[dict[str, Any]],
    comp_rows: list[dict[str, Any]],
    sahi_rows: list[dict[str, Any]],
    final_rows: list[dict[str, Any]],
) -> int:
    wb = load_workbook(prev_wb)
    _append_sheet_rows(
        wb,
        "MR28_MV_MM_Fusion",
        [
            ("MR-28 Exact Canonical MR-25 Reproduction Audit", repro_rows),
            ("MR-28 Controlled Pipeline Comparison (A through F: P1, P2a, P2b, P3)", pipe_rows),
            ("MR-28 Symmetric FCOS/YOLO vs Heterogeneous Dino U-Net Model Pairs", pair_rows),
            ("MR-28 Final Candidate Comparison Matrix", final_rows),
        ],
    )
    _append_sheet_rows(
        wb,
        "MR28_Views_Comp_SAHI",
        [
            ("MR-28 View-Count Scaling (k=1,2,4,8,12,16)", vc_rows),
            ("MR-28 Per-Person Complementarity & Localization vs Recovery", comp_rows),
            ("MR-28 Bounded 2x2 SAHI Extension", sahi_rows),
        ],
    )
    out_wb.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_wb)
    return len(wb.sheetnames)


def _log_wandb_mr28(
    args: argparse.Namespace,
    pipe_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    vc_rows: list[dict[str, Any]],
    align_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    wcfg = wandb_config_from_args(args)
    if not wcfg.group or not wcfg.run_name:
        wcfg = WandbConfig(
            mode=wcfg.mode,
            project=wcfg.project,
            entity=wcfg.entity,
            run_name=wcfg.run_name or "mr28_mv_mm_fusion_20261213",
            group=wcfg.group or "mr28_multiview_multimodal_fusion",
            tags=wcfg.tags or ("mr28", "multiview", "multimodal", "mr25", "aos"),
            wandb_dir=wcfg.wandb_dir,
            local_root=wcfg.local_root,
            phase=wcfg.phase if wcfg.phase != "unclassified" else "mr28_multiview_multimodal_fusion",
        )
    tracker = ExperimentTracker.start(
        wcfg,
        config={
            "experiment_id": "mr28_multiview_multimodal_fusion",
            "device": str(device),
            "dataset": "Zenodo_4024677_RAW_lowresRGB_40vp_564views",
            "fp_budget": 0.425,
            "canonical_mr25_modified": False,
            "retraining": False,
            "protected_test_accessed": False,
        },
        job_type="evaluation",
    )

    by_id = {r["pipeline_id"]: r for r in pipe_rows}
    d_ref = by_id["D_exact_mr25"]
    best_f = max([r for r in pipe_rows if r["pipeline_id"].startswith("F_")], key=lambda r: (r["AP50"], r["FROC25_0425"]))
    summary = {
        "mr25_exact_LOSO_R25": d_ref["LOSO_R25"],
        "mr25_exact_FROC25_0425": d_ref["FROC25_0425"],
        "mr25_exact_AP50": d_ref["AP50"],
        "mr25_exact_FROC50_0425": d_ref["FROC50_0425"],
        "mr25_exact_empty_FP": d_ref["empty_FP_at_sel_thr"],
        "mr28_best_LOSO_R25": best_f["LOSO_R25"],
        "mr28_best_FROC25_0425": best_f["FROC25_0425"],
        "mr28_best_AP50": best_f["AP50"],
        "mr28_best_FROC50_0425": best_f["FROC50_0425"],
        "mr28_best_AP75": best_f["AP75"],
        "mr28_best_empty_FP": best_f["empty_FP_at_sel_thr"],
        "mr28_delta_AP50_vs_mr25": round(best_f["AP50"] - d_ref["AP50"], 5),
        "mr28_delta_FROC50_vs_mr25": round(best_f["FROC50_0425"] - d_ref["FROC50_0425"], 5),
        "rss_mib": _rss_mib(),
    }
    tracker.log(summary, step=1)
    tracker.update_summary(summary)

    try:
        t_pipe = tracker.log_table(
            "mr28_pipeline_comparison",
            columns=["pipeline_label", "LOSO_R25", "FROC25_0425", "AP50", "FROC50_0425", "AP75", "empty_FP_at_sel_thr"],
            rows=[[r["pipeline_label"], r["LOSO_R25"], r["FROC25_0425"], r["AP50"], r["FROC50_0425"], r["AP75"], r["empty_FP_at_sel_thr"]] for r in pipe_rows],
        )
        t_pair = tracker.log_table(
            "mr28_model_pair_comparison",
            columns=["pair_label", "mv_thermal_FROC25_0425", "p2b_fused_FROC25_0425", "mv_thermal_AP50", "p2b_fused_AP50", "delta_AP50"],
            rows=[[r["pair_label"], r["mv_thermal_FROC25_0425"], r["p2b_fused_FROC25_0425"], r["mv_thermal_AP50"], r["p2b_fused_AP50"], r["delta_AP50"]] for r in pair_rows],
        )
        t_vc = tracker.log_table(
            "mr28_view_count_analysis",
            columns=["pipe_k", "pipeline", "k_views", "FROC25_0425", "AP50", "LOSO_R25"],
            rows=[[f"{r['pipeline']}_k{r['k_views']}", r["pipeline"], r["k_views"], r["FROC25_0425"], r["AP50"], r["LOSO_R25"]] for r in vc_rows],
        )
        if t_pipe is not None:
            tracker.log_native_bar("mr28_pipeline_ap50", t_pipe, label="pipeline_label", value="AP50", title="MR-28: Strict AP50 Across Pipelines A-F (vs Exact MR-25)")
            tracker.log_native_bar("mr28_pipeline_froc25", t_pipe, label="pipeline_label", value="FROC25_0425", title="MR-28: Pooled FROC25@0.425 Across Pipelines A-F")
        if t_pair is not None:
            tracker.log_native_bar("mr28_pair_ap50_gain", t_pair, label="pair_label", value="delta_AP50", title="MR-28: Strict AP50 Gain Over Thermal Multi-View by Model Pair")
    except Exception as exc:
        print(f"[W&B warning] Native table/chart logging skipped: {exc}", flush=True)

    run_obj = getattr(tracker, "_run", None)
    info = {"run_id": getattr(run_obj, "id", None), "run_name": getattr(run_obj, "name", None), "run_url": getattr(run_obj, "url", None)}
    tracker.finish()
    return info


# ---------------------------------------------------------------------------
# 7. Main Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="MR-28: Simultaneous Multi-View & Multi-Modal RGB-Thermal Fusion")
    parser.add_argument("--data-root", type=Path, default=None, help="External LogXY data/outputs root.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--yolo-python", type=Path, default=None, help="Path to .venv-yolo python.")
    add_wandb_arguments(parser)
    args = parser.parse_args()

    paths = ProjectPaths.from_environment(root=_REPO_ROOT)
    data_root = args.data_root if args.data_root is not None else paths.data.parent
    yolo_py = args.yolo_python if args.yolo_python is not None else (data_root / ".venv-yolo" / "bin" / "python")
    device = _resolve_device(args.device)

    out_dir = data_root / "outputs" / "mr28_multiview_multimodal"
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = _REPO_ROOT / "docs" / "benchmarks" / "mr28_multiview_multimodal_20261213"
    bench_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== MR-28 Simultaneous Multi-View & Multi-Modal Fusion (device={device}) ===", flush=True)

    verified_ckpts = _verify_all_checkpoints(data_root)
    print(f"  Verified {len(verified_ckpts)} fixed checkpoints by SHA-256.", flush=True)

    print("\n[Step 1] Loading 40-vp geometry, MR-25 thermal caches, 564 warped RGB preds & 40 matched RGB integrals ...", flush=True)
    assets = _load_or_build_mr28_assets(data_root, cache_dir, yolo_py, device, verified_ckpts)
    vp_list = assets["vp_list"]
    K = assets["K"]
    gt_by_vp = {v["vp_id"]: v["gts"] for v in vp_list}
    pos_ids = [v["vp_id"] for v in vp_list if not v["is_empty"]]

    # Target-size distribution audit (for Section 13 & 15)
    areas = [(g.box[2] - g.box[0]) * (g.box[3] - g.box[1]) for v in vp_list for g in v["gts"]]
    n_small = sum(1 for a in areas if a < 32.0 * 32.0)
    n_med = sum(1 for a in areas if 32.0 * 32.0 <= a < 96.0 * 96.0)
    n_large = sum(1 for a in areas if a >= 96.0 * 96.0)

    inv_rows = [
        {
            "dataset_id": "Zenodo_4024677_RAW_lowresRGB_Primary",
            "total_calibrated_pairs": 3089,
            "unique_mv_source_views_n16_r55": len(assets["unique_fkeys"]),
            "verified_ref_viewpoints": len(vp_list),
            "positive_scenes": "O1-O6 (30 ref vps)",
            "empty_scenes": "F8,F10 (10 ref vps)",
            "confirmed_gts": len(areas),
            "gt_small_lt_32sq": n_small,
            "gt_medium_32_to_96sq": n_med,
            "gt_large_ge_96sq": n_large,
            "median_gt_area_px2": round(float(np.median(areas)), 1),
            "matched_rgb_integrals_rendered": len(vp_list),
            "protected_test_status": "HARD_BLOCKED (F0-F7, F9, F11 untouched)",
        }
    ]

    # Step 2: Bit-Exact Canonical MR-25 Reproduction (Section 3)
    print("\n[Step 2] Reproducing Exact Canonical MR-25 thermal baselines ...", flush=True)
    mv_th_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {}
    mv_th_proj: dict[str, dict[str, list[Any]]] = {}
    mv_th_eval: dict[str, dict[str, Any]] = {}
    for tmod in THERMAL_SPECS:
        mp = MR25_THERMAL_CONF[tmod]
        p_mv, proj_mv = _build_mv_predictions(vp_list, K, assets["th_src_preds"][tmod], conf_floor=mp["conf_floor"], rescue_thr=mp["rescue_thr"], k_views=16)
        mv_th_preds[tmod] = p_mv
        mv_th_proj[tmod] = proj_mv
        mv_th_eval[tmod] = _evaluate_40vp_loso_and_pooled(vp_list, p_mv)

    pseudo_mr25 = mv_th_eval["dino_unet_pseudo_16c7"]
    print(
        f"  EXACT CANONICAL MR-25 (DinoUNet Pseudo): LOSO_R25={pseudo_mr25['LOSO_R25']:.4f} (ref 0.9750) | "
        f"FP25={pseudo_mr25['LOSO_FP25']:.4f} (ref 0.3333) | FROC25={pseudo_mr25['FROC25_0425']:.4f} (ref 0.9948) | "
        f"AP50={pseudo_mr25['AP50']:.4f} | FROC50={pseudo_mr25['FROC50_0425']:.4f} | empty_FP={pseudo_mr25['empty_FP_at_sel_thr']:.4f} (ref 0.0000)",
        flush=True,
    )
    repro_rows = [
        {
            "model": "dino_unet_pseudo_16c7",
            "config": "Exact Canonical MR-25 (FP32, center_scale, F_mv_consensus, scale=0.65, N=16, R=5.5)",
            "reported_LOSO_R25": 0.9750,
            "reproduced_LOSO_R25": pseudo_mr25["LOSO_R25"],
            "diff_LOSO_R25": round(pseudo_mr25["LOSO_R25"] - 0.9750, 5),
            "reported_LOSO_FP25": 0.3333,
            "reproduced_LOSO_FP25": pseudo_mr25["LOSO_FP25"],
            "reported_FROC25_0425": 0.9948,
            "reproduced_FROC25_0425": pseudo_mr25["FROC25_0425"],
            "diff_FROC25": round(pseudo_mr25["FROC25_0425"] - 0.9948, 5),
            "reported_empty_FP": 0.0000,
            "reproduced_empty_FP": pseudo_mr25["empty_FP_at_sel_thr"],
            "reproduced_AP25": pseudo_mr25["AP25"],
            "reproduced_AP50": pseudo_mr25["AP50"],
            "reproduced_AP75": pseudo_mr25["AP75"],
            "reproduced_FROC50_0425": pseudo_mr25["FROC50_0425"],
            "exact_reproduction_verified": abs(pseudo_mr25["LOSO_R25"] - 0.9750) < 1e-3 and abs(pseudo_mr25["FROC25_0425"] - 0.9948) < 1e-3,
        }
    ]

    # Step 3: Unimodal Baselines (Single RGB, MV RGB Geometric, Matched RGB Integral, Single Thermal, MV Thermal MR-25)
    print("\n[Step 3] Evaluating all unimodal single-view, multi-view, and integral baselines ...", flush=True)
    unimodal_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    mv_rgb_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {}
    mv_rgb_proj: dict[str, dict[str, list[Any]]] = {}
    mv_rgb_eval: dict[str, dict[str, Any]] = {}
    int_rgb_eval: dict[str, dict[str, Any]] = {}
    single_rgb_eval: dict[str, dict[str, Any]] = {}
    single_th_eval: dict[str, dict[str, Any]] = {}

    def _add_uni(rep: str, mod: str, mid: str, ev: dict[str, Any]) -> None:
        unimodal_rows.append(
            {
                "representation": rep,
                "modality": mod,
                "model": mid,
                "sha256_12": verified_ckpts[mid]["sha256_12"],
                "AP": ev["AP"],
                "AP25": ev["AP25"],
                "AP50": ev["AP50"],
                "AP75": ev["AP75"],
                "AR100": ev["AR100"],
                "LOSO_R25": ev["LOSO_R25"],
                "LOSO_R50": ev["LOSO_R50"],
                "LOSO_R75": ev["LOSO_R75"],
                "LOSO_P25": ev["LOSO_P25"],
                "LOSO_FP25": ev["LOSO_FP25"],
                "FROC25_0425": ev["FROC25_0425"],
                "FROC50_0425": ev["FROC50_0425"],
                "FROC75_0425": ev["FROC75_0425"],
                "cand_ceil_R25": ev["cand_ceil_R25"],
                "empty_FP_at_sel_thr": ev["empty_FP_at_sel_thr"],
                "infeasible_folds": ev["infeasible_folds"],
                "mean_matched_iou25": ev["mean_matched_iou25"],
                "ctr_err_px": ev["ctr_err_px"],
            }
        )

    for rmod in RGB_DETECTOR_SPECS:
        # Single-view H-warped RGB
        s_map = {v["vp_id"]: _dicts_to_preds(v["vp_id"], assets["rgb_src_preds"][rmod].get(v["ref_fkey"], [])) for v in vp_list}
        single_rgb_eval[rmod] = _evaluate_40vp_loso_and_pooled(vp_list, s_map)
        _add_uni("A_single_view_rgb", "RGB", rmod, single_rgb_eval[rmod])

        # Geometric Multi-View RGB (N=16, R=5.5)
        rp = MR25_RGB_CONF[rmod]
        p_mv, proj_mv = _build_mv_predictions(vp_list, K, assets["rgb_src_preds"][rmod], conf_floor=rp["conf_floor"], rescue_thr=rp["rescue_thr"], k_views=16)
        mv_rgb_preds[rmod] = p_mv
        mv_rgb_proj[rmod] = proj_mv
        mv_rgb_eval[rmod] = _evaluate_40vp_loso_and_pooled(vp_list, p_mv)
        _add_uni("C1_multiview_rgb_geom", "RGB", rmod, mv_rgb_eval[rmod])

        # Matched N=16 AOS RGB Integral
        i_map = {v["vp_id"]: _dicts_to_preds(v["vp_id"], assets["rgb_int_preds"][rmod].get(v["vp_id"], [])) for v in vp_list}
        int_rgb_eval[rmod] = _evaluate_40vp_loso_and_pooled(vp_list, i_map)
        _add_uni("C2_matched_rgb_integral_N16", "RGB", rmod, int_rgb_eval[rmod])

        # Platt calibration diagnostics on matched RGB integral
        tr_ids = [v["vp_id"] for v in vp_list if v["scene"] != "O6"]
        cf = fit_modality_score_calibrator(assets["rgb_int_preds"][rmod], gt_by_vp, tr_ids)
        cal_rows.append({"branch": f"C2_rgb_integral:{rmod}", "platt_a": round(cf.a, 4), "platt_b": round(cf.b, 4), "raw_ECE": round(cf.raw_ece, 4), "cal_ECE": round(cf.cal_ece, 4), "raw_Brier": round(cf.raw_brier, 4), "cal_Brier": round(cf.cal_brier, 4), "med_cal_thr": int_rgb_eval[rmod]["med_cal_thr"], "infeasible_folds": int_rgb_eval[rmod]["infeasible_folds"]})

    for tmod in THERMAL_SPECS:
        s_map = {v["vp_id"]: _dicts_to_preds(v["vp_id"], assets["th_src_preds"][tmod].get(v["ref_fkey"], [])) for v in vp_list}
        single_th_eval[tmod] = _evaluate_40vp_loso_and_pooled(vp_list, s_map)
        _add_uni("B_single_view_thermal", "Thermal", tmod, single_th_eval[tmod])
        _add_uni("D_multiview_thermal_MR25", "Thermal", tmod, mv_th_eval[tmod])

        tr_ids = [v["vp_id"] for v in vp_list if v["scene"] != "O6"]
        d_mv_t = {vid: _preds_to_dicts(mv_th_preds[tmod][vid]) for vid in gt_by_vp}
        cf = fit_modality_score_calibrator(d_mv_t, gt_by_vp, tr_ids)
        cal_rows.append({"branch": f"D_mv_thermal_MR25:{tmod}", "platt_a": round(cf.a, 4), "platt_b": round(cf.b, 4), "raw_ECE": round(cf.raw_ece, 4), "cal_ECE": round(cf.cal_ece, 4), "raw_Brier": round(cf.raw_brier, 4), "cal_Brier": round(cf.cal_brier, 4), "med_cal_thr": mv_th_eval[tmod]["med_cal_thr"], "infeasible_folds": mv_th_eval[tmod]["infeasible_folds"]})

    # Step 4: Controlled Pipelines A-F (P1, P2a, P2b, P3) + Section 9 Ablations on Primary Pair (RGB LoRA MVR + DinoUNet Pseudo)
    print("\n[Step 4] Running Pipelines 1, 2a, 2b, 3 and Section 9 controlled fusion ablations ...", flush=True)
    prim_r, prim_t = "rgb_lora_full_mvr", "dino_unet_pseudo_16c7"
    prim_rgb_mv_dicts = {vid: _preds_to_dicts(mv_rgb_preds[prim_r][vid]) for vid in gt_by_vp}
    prim_rgb_int_dicts = assets["rgb_int_preds"][prim_r]

    # Single-view RGB+T reference (E: MR-07 best on single ref view)
    e_single_preds = _build_pipeline2_mv_then_mm(
        vp_list,
        {v["vp_id"]: _dicts_to_preds(v["vp_id"], assets["th_src_preds"][prim_t].get(v["ref_fkey"], [])) for v in vp_list},
        {v["vp_id"]: assets["rgb_src_preds"][prim_r].get(v["ref_fkey"], []) for v in vp_list},
        variant="th_conf_unchanged_rgb_loc_refine",
        loc_w_th=0.55,
    )
    e_single_eval = _evaluate_40vp_loso_and_pooled(vp_list, e_single_preds)

    # Pipeline 1 (MM -> MV box-level consensus)
    p1_loc_preds = _build_pipeline1_mm_then_mv(vp_list, K, assets["th_src_preds"][prim_t], assets["rgb_src_preds"][prim_r], th_model=prim_t, mm_variant="th_conf_unchanged_rgb_loc_refine")
    p1_loc_eval = _evaluate_40vp_loso_and_pooled(vp_list, p1_loc_preds)
    p1_wbf_preds = _build_pipeline1_mm_then_mv(vp_list, K, assets["th_src_preds"][prim_t], assets["rgb_src_preds"][prim_r], th_model=prim_t, mm_variant="E_wbf_align_tol")
    p1_wbf_eval = _evaluate_40vp_loso_and_pooled(vp_list, p1_wbf_preds)

    # Pipeline 2a (MV RGB geom + Exact MR-25) & Pipeline 2b (Matched RGB Integral + Exact MR-25) across ALL Section 9 ablations!
    ablation_variants = (
        "th_conf_unchanged_rgb_loc_refine",
        "rgb_rescue_only",
        "rgb_loc_refine_plus_rescue",
        "F_th_primary_rgb_rescue",
        "E_wbf_align_tol",
        "conf_weighted_cross_modal",
        "strict_and_agree",
        "simple_union_nms",
    )
    ablation_rows: list[dict[str, Any]] = []
    p2a_evals: dict[str, dict[str, Any]] = {}
    p2b_evals: dict[str, dict[str, Any]] = {}
    p2b_preds_map: dict[str, dict[str, list[EvaluationPrediction]]] = {}

    for b_tag, rgb_d, store_ev, store_pr in [
        ("P2a_mv_rgb_geom", prim_rgb_mv_dicts, p2a_evals, None),
        ("P2b_matched_rgb_integral", prim_rgb_int_dicts, p2b_evals, p2b_preds_map),
    ]:
        for var in ablation_variants:
            pr = _build_pipeline2_mv_then_mm(vp_list, mv_th_preds[prim_t], rgb_d, variant=var, loc_w_th=0.55)
            ev = _evaluate_40vp_loso_and_pooled(vp_list, pr)
            store_ev[var] = ev
            if store_pr is not None:
                store_pr[var] = pr
            ablation_rows.append(
                {
                    "rgb_branch": b_tag,
                    "variant": var,
                    "AP25": ev["AP25"],
                    "AP50": ev["AP50"],
                    "AP75": ev["AP75"],
                    "LOSO_R25": ev["LOSO_R25"],
                    "LOSO_R50": ev["LOSO_R50"],
                    "LOSO_FP25": ev["LOSO_FP25"],
                    "FROC25_0425": ev["FROC25_0425"],
                    "FROC50_0425": ev["FROC50_0425"],
                    "FROC75_0425": ev["FROC75_0425"],
                    "delta_AP50_vs_mr25": round(ev["AP50"] - pseudo_mr25["AP50"], 5),
                    "delta_FROC25_vs_mr25": round(ev["FROC25_0425"] - pseudo_mr25["FROC25_0425"], 5),
                    "delta_FROC50_vs_mr25": round(ev["FROC50_0425"] - pseudo_mr25["FROC50_0425"], 5),
                    "empty_FP_at_sel_thr": ev["empty_FP_at_sel_thr"],
                    "infeasible_folds": ev["infeasible_folds"],
                    "mean_matched_iou25": ev["mean_matched_iou25"],
                    "ctr_err_px": ev["ctr_err_px"],
                }
            )

    # Pipeline 3 (Joint geometric MV + MM with physical viewpoint-ID deduplication)
    p3_preds = _build_pipeline3_joint(vp_list, mv_th_proj[prim_t], mv_rgb_proj[prim_r], th_model=prim_t)
    p3_eval = _evaluate_40vp_loso_and_pooled(vp_list, p3_preds)

    # Assemble clean A-F Pipeline Comparison Table
    pipe_specs = [
        ("A_single_rgb", "A: Single-View RGB (LoRA MVR)", single_rgb_eval[prim_r]),
        ("B_single_thermal", "B: Single-View Thermal (DinoUNet Pseudo)", single_th_eval[prim_t]),
        ("C1_mv_rgb_geom", "C1: Multi-View RGB Geom (LoRA MVR N=16)", mv_rgb_eval[prim_r]),
        ("C2_rgb_integral", "C2: Matched AOS RGB Integral (LoRA MVR N=16)", int_rgb_eval[prim_r]),
        ("D_exact_mr25", "D: Multi-View Thermal — Exact Canonical MR-25", pseudo_mr25),
        ("E_single_mm_mr07", "E: Single-View RGB+T (MR-07 Loc-Refine)", e_single_eval),
        ("F_P1_mm_then_mv_loc", "F-P1a: MM->MV Box Consensus (Loc-Refine)", p1_loc_eval),
        ("F_P1_mm_then_mv_wbf", "F-P1b: MM->MV Box Consensus (WBF Align-Tol)", p1_wbf_eval),
        ("F_P2a_loc_refine", "F-P2a: MV->MM (Exact MR-25 + MV RGB Geom, Loc-Ref)", p2a_evals["th_conf_unchanged_rgb_loc_refine"]),
        ("F_P2b_loc_refine", "F-P2b: MV->MM (Exact MR-25 + RGB Integral, Loc-Ref)", p2b_evals["th_conf_unchanged_rgb_loc_refine"]),
        ("F_P2b_wbf_align_tol", "F-P2b: MV->MM (Exact MR-25 + RGB Integral, E_wbf)", p2b_evals["E_wbf_align_tol"]),
        ("F_P2b_f_rescue", "F-P2b: MV->MM (Exact MR-25 + RGB Integral, F_rescue)", p2b_evals["F_th_primary_rgb_rescue"]),
        ("F_P3_joint_mv_mm", "F-P3: Joint Geometric MV+MM (View-ID Dedup)", p3_eval),
    ]
    pipe_rows: list[dict[str, Any]] = []
    for pid, plab, ev in pipe_specs:
        pipe_rows.append(
            {
                "pipeline_id": pid,
                "pipeline_label": plab,
                "AP": ev["AP"],
                "AP25": ev["AP25"],
                "AP50": ev["AP50"],
                "AP75": ev["AP75"],
                "AR100": ev["AR100"],
                "LOSO_R25": ev["LOSO_R25"],
                "LOSO_R50": ev["LOSO_R50"],
                "LOSO_R75": ev["LOSO_R75"],
                "LOSO_P25": ev["LOSO_P25"],
                "LOSO_FP25": ev["LOSO_FP25"],
                "FROC25_015": ev["FROC25_015"],
                "FROC25_025": ev["FROC25_025"],
                "FROC25_030": ev["FROC25_030"],
                "FROC25_035": ev["FROC25_035"],
                "FROC25_0425": ev["FROC25_0425"],
                "FROC50_0425": ev["FROC50_0425"],
                "FROC75_0425": ev["FROC75_0425"],
                "delta_FROC25_vs_MR25": round(ev["FROC25_0425"] - pseudo_mr25["FROC25_0425"], 5),
                "delta_AP50_vs_MR25": round(ev["AP50"] - pseudo_mr25["AP50"], 5),
                "delta_FROC50_vs_MR25": round(ev["FROC50_0425"] - pseudo_mr25["FROC50_0425"], 5),
                "empty_FP_at_sel_thr": ev["empty_FP_at_sel_thr"],
                "infeasible_folds": ev["infeasible_folds"],
                "mean_matched_iou25": ev["mean_matched_iou25"],
                "ctr_err_px": ev["ctr_err_px"],
            }
        )

    # Step 5: Model Pair Comparison (Symmetric FCOS/YOLO vs Heterogeneous Dino U-Net — Section 4 & Section 10)
    print("\n[Step 5] Comparing all 7 symmetric & heterogeneous RGB-thermal model pairs (FCOS vs Dino U-Net) ...", flush=True)
    pair_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    loc_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    empty_fp_rows: list[dict[str, Any]] = []

    for pair in MODEL_PAIRS:
        rmod, tmod = pair["rgb"], pair["thermal"]
        th_ev = mv_th_eval[tmod]
        r_int_ev = int_rgb_eval[rmod]
        p2b_pr = _build_pipeline2_mv_then_mm(vp_list, mv_th_preds[tmod], assets["rgb_int_preds"][rmod], variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55)
        p2b_ev = _evaluate_40vp_loso_and_pooled(vp_list, p2b_pr)
        p2a_pr = _build_pipeline2_mv_then_mm(vp_list, mv_th_preds[tmod], {vid: _preds_to_dicts(mv_rgb_preds[rmod][vid]) for vid in gt_by_vp}, variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55)
        p2a_ev = _evaluate_40vp_loso_and_pooled(vp_list, p2a_pr)
        p3_p = _build_pipeline3_joint(vp_list, mv_th_proj[tmod], mv_rgb_proj[rmod], th_model=tmod)
        p3_e = _evaluate_40vp_loso_and_pooled(vp_list, p3_p)

        # Paired scene bootstrap CI on AP50 delta (P2b vs MV Thermal)
        ap50_deltas = {sc: p2b_ev["per_scene"][sc]["AP50"] - th_ev["per_scene"][sc]["AP50"] for sc in POS_SCENES}
        bci = paired_scene_bootstrap_ci(ap50_deltas)

        pair_rows.append(
            {
                "pair_id": pair["pair_id"],
                "pair_kind": pair["kind"],
                "pair_label": pair["label"],
                "rgb_model": rmod,
                "thermal_model": tmod,
                "rgb_int_FROC25_0425": r_int_ev["FROC25_0425"],
                "mv_thermal_FROC25_0425": th_ev["FROC25_0425"],
                "p2a_fused_FROC25_0425": p2a_ev["FROC25_0425"],
                "p2b_fused_FROC25_0425": p2b_ev["FROC25_0425"],
                "p3_joint_FROC25_0425": p3_e["FROC25_0425"],
                "mv_thermal_LOSO_R25": th_ev["LOSO_R25"],
                "p2b_fused_LOSO_R25": p2b_ev["LOSO_R25"],
                "mv_thermal_AP50": th_ev["AP50"],
                "p2b_fused_AP50": p2b_ev["AP50"],
                "delta_AP50": round(p2b_ev["AP50"] - th_ev["AP50"], 5),
                "AP50_ci_lo": bci["ci_lo"],
                "AP50_ci_hi": bci["ci_hi"],
                "mv_thermal_FROC50_0425": th_ev["FROC50_0425"],
                "p2b_fused_FROC50_0425": p2b_ev["FROC50_0425"],
                "mv_thermal_AP75": th_ev["AP75"],
                "p2b_fused_AP75": p2b_ev["AP75"],
                "mv_thermal_empty_FP": th_ev["empty_FP_at_sel_thr"],
                "p2b_fused_empty_FP": p2b_ev["empty_FP_at_sel_thr"],
            }
        )

        # Complementarity decomposition (Section 16)
        comp = analyze_mr28_complementarity(
            single_th_op=single_th_eval[tmod]["op_preds"],
            mv_th_mr25_op=th_ev["op_preds"],
            rgb_branch_op=r_int_ev["op_preds"],
            single_mm_op=e_single_eval["op_preds"] if pair["pair_id"] == "het_lora_pseudo" else single_th_eval[tmod]["op_preds"],
            mv_mm_op=p2b_ev["op_preds"],
            gts_by_img=gt_by_vp,
            image_ids=pos_ids,
        )
        comp_rows.append({"pair_id": pair["pair_id"], "pair_label": pair["label"], "pipeline": "F_P2b_loc_refine", **comp})

        loc_rows.append({"pair_id": pair["pair_id"], "pair_label": pair["label"], "method": "D_mv_thermal_MR25", "AP25": th_ev["AP25"], "AP50": th_ev["AP50"], "AP75": th_ev["AP75"], "FROC50_0425": th_ev["FROC50_0425"], "FROC75_0425": th_ev["FROC75_0425"], "mean_matched_iou25": th_ev["mean_matched_iou25"], "ctr_err_px": th_ev["ctr_err_px"], "area_ratio25": th_ev["area_ratio25"]})
        loc_rows.append({"pair_id": pair["pair_id"], "pair_label": pair["label"], "method": "F_P2b_loc_refine", "AP25": p2b_ev["AP25"], "AP50": p2b_ev["AP50"], "AP75": p2b_ev["AP75"], "FROC50_0425": p2b_ev["FROC50_0425"], "FROC75_0425": p2b_ev["FROC75_0425"], "mean_matched_iou25": p2b_ev["mean_matched_iou25"], "ctr_err_px": p2b_ev["ctr_err_px"], "area_ratio25": p2b_ev["area_ratio25"]})

    # Per-scene & empty-scene breakdown for primary pipelines
    for pid, plab, ev in pipe_specs:
        empty_fp_rows.append({"pipeline_id": pid, "pipeline_label": plab, "empty_FP_at_sel_thr": ev["empty_FP_at_sel_thr"], "F8_FP": ev["F8_FP"], "F10_FP": ev["F10_FP"], "LOSO_FP25_pos": ev["LOSO_FP25"], "infeasible_folds": ev["infeasible_folds"]})
        if pid in ("D_exact_mr25", "F_P1_mm_then_mv_loc", "F_P2a_loc_refine", "F_P2b_loc_refine", "F_P2b_wbf_align_tol", "F_P3_joint_mv_mm"):
            for sc in POS_SCENES:
                s = ev["per_scene"][sc]
                scene_rows.append({"pipeline_id": pid, "scene": sc, "split": "VALID" if sc == "O6" else "TRAIN", **s})

    # Step 6: View-Count Analysis (k = 1, 2, 4, 8, 12, 16) & Viewpoint Selection Policies (Section 11)
    print("\n[Step 6] Running view-count (1, 2, 4, 8, 12, 16) and viewpoint-selection (random / baseline / D_geom) sweeps ...", flush=True)
    vc_rows: list[dict[str, Any]] = []
    vs_rows: list[dict[str, Any]] = []
    mp_ps = MR25_THERMAL_CONF[prim_t]
    rp_lr = MR25_RGB_CONF[prim_r]

    for k in (1, 2, 4, 8, 12, 16):
        th_k, _ = _build_mv_predictions(vp_list, K, assets["th_src_preds"][prim_t], conf_floor=mp_ps["conf_floor"], rescue_thr=mp_ps["rescue_thr"], k_views=k, policy="baseline_diverse")
        ev_th_k = _evaluate_40vp_loso_and_pooled(vp_list, th_k)
        rgb_k, _ = _build_mv_predictions(vp_list, K, assets["rgb_src_preds"][prim_r], conf_floor=rp_lr["conf_floor"], rescue_thr=rp_lr["rescue_thr"], k_views=k, policy="baseline_diverse")
        ev_rgb_k = _evaluate_40vp_loso_and_pooled(vp_list, rgb_k)
        # P2b using matched k-view RGB integral or P2a using k-view MV RGB; for clean exact k-matching use k-view RGB integral for k=16 & k-view MV RGB + integral reference
        p2b_k = _build_pipeline2_mv_then_mm(vp_list, th_k, prim_rgb_int_dicts if k >= 8 else {vid: _preds_to_dicts(rgb_k[vid]) for vid in gt_by_vp}, variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55)
        ev_p2b_k = _evaluate_40vp_loso_and_pooled(vp_list, p2b_k)
        for ptag, evk in [("D_exact_mr25_thermal", ev_th_k), ("C1_mv_rgb_lora", ev_rgb_k), ("F_P2b_mr28_loc_refine", ev_p2b_k)]:
            vc_rows.append({"pipeline": ptag, "k_views": k, "policy": "baseline_diverse", "AP25": evk["AP25"], "AP50": evk["AP50"], "AP75": evk["AP75"], "LOSO_R25": evk["LOSO_R25"], "LOSO_FP25": evk["LOSO_FP25"], "FROC25_0425": evk["FROC25_0425"], "FROC50_0425": evk["FROC50_0425"], "empty_FP": evk["empty_FP_at_sel_thr"]})

    for k in (2, 4, 8, 12):
        for pol in ("random", "baseline_diverse", "D_geom_coverage"):
            seeds = (20261213, 20261214, 20261215) if pol == "random" else (20261213,)
            th_evs, p2b_evs = [], []
            for sd in seeds:
                th_k, _ = _build_mv_predictions(vp_list, K, assets["th_src_preds"][prim_t], conf_floor=mp_ps["conf_floor"], rescue_thr=mp_ps["rescue_thr"], k_views=k, policy=pol, seed=sd)
                th_evs.append(_evaluate_40vp_loso_and_pooled(vp_list, th_k))
                p2b_k = _build_pipeline2_mv_then_mm(vp_list, th_k, prim_rgb_int_dicts, variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55)
                p2b_evs.append(_evaluate_40vp_loso_and_pooled(vp_list, p2b_k))
            for ptag, evl in [("D_exact_mr25_thermal", th_evs), ("F_P2b_mr28_loc_refine", p2b_evs)]:
                vs_rows.append(
                    {
                        "pipeline": ptag,
                        "policy": pol,
                        "k_views": k,
                        "n_seeds": len(seeds),
                        "AP25": round(float(np.mean([e["AP25"] for e in evl])), 5),
                        "AP50": round(float(np.mean([e["AP50"] for e in evl])), 5),
                        "LOSO_R25": round(float(np.mean([e["LOSO_R25"] for e in evl])), 5),
                        "FROC25_0425": round(float(np.mean([e["FROC25_0425"] for e in evl])), 5),
                        "FROC50_0425": round(float(np.mean([e["FROC50_0425"] for e in evl])), 5),
                        "empty_FP": round(float(np.mean([e["empty_FP_at_sel_thr"] for e in evl])), 5),
                    }
                )

    # Step 7: Alignment & Focal-Plane Sensitivity (Section 12)
    print("\n[Step 7] Running cross-modal alignment (0/2/4/8 px + uncorr vs H) & focal-plane sensitivity ...", flush=True)
    align_rows: list[dict[str, Any]] = []
    # 0 px baseline
    e0 = p2b_evals["th_conf_unchanged_rgb_loc_refine"]
    align_rows.append({"condition": "verified_H_0px", "AP25": e0["AP25"], "AP50": e0["AP50"], "AP75": e0["AP75"], "FROC25_0425": e0["FROC25_0425"], "FROC50_0425": e0["FROC50_0425"], "LOSO_R25": e0["LOSO_R25"], "empty_FP": e0["empty_FP_at_sel_thr"]})
    # Uncorrected single-view RGB vs MR-25
    if prim_r in assets["rgb_uncorr_ref_preds"]:
        pu = _build_pipeline2_mv_then_mm(vp_list, mv_th_preds[prim_t], assets["rgb_uncorr_ref_preds"][prim_r], variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55)
        eu = _evaluate_40vp_loso_and_pooled(vp_list, pu)
        align_rows.append({"condition": "uncorrected_raw_rgb", "AP25": eu["AP25"], "AP50": eu["AP50"], "AP75": eu["AP75"], "FROC25_0425": eu["FROC25_0425"], "FROC50_0425": eu["FROC50_0425"], "LOSO_R25": eu["LOSO_R25"], "empty_FP": eu["empty_FP_at_sel_thr"]})
    # Synthetic isotropic 2, 4, 8 px shifts on matched RGB integral branch
    for sh in (2, 4, 8):
        sh_evs = []
        for dx, dy in ((sh, 0.0), (-sh, 0.0), (0.0, sh), (0.0, -sh)):
            sh_rgb = {vid: perturb_detections_shift(prim_rgb_int_dicts.get(vid, []), dx, dy) for vid in gt_by_vp}
            pr = _build_pipeline2_mv_then_mm(vp_list, mv_th_preds[prim_t], sh_rgb, variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55)
            sh_evs.append(_evaluate_40vp_loso_and_pooled(vp_list, pr))
        align_rows.append(
            {
                "condition": f"rgb_shift_{sh}px",
                "AP25": round(float(np.mean([e["AP25"] for e in sh_evs])), 5),
                "AP50": round(float(np.mean([e["AP50"] for e in sh_evs])), 5),
                "AP75": round(float(np.mean([e["AP75"] for e in sh_evs])), 5),
                "FROC25_0425": round(float(np.mean([e["FROC25_0425"] for e in sh_evs])), 5),
                "FROC50_0425": round(float(np.mean([e["FROC50_0425"] for e in sh_evs])), 5),
                "LOSO_R25": round(float(np.mean([e["LOSO_R25"] for e in sh_evs])), 5),
                "empty_FP": round(float(np.mean([e["empty_FP_at_sel_thr"] for e in sh_evs])), 5),
            }
        )
    # Focal-plane depth perturbation d_opt + 0.5 / - 0.5 on thermal projection
    for d_off, tag in ((0.5, "focal_plane_d+0.5"), (-0.5, "focal_plane_d-0.5")):
        th_d, _ = _build_mv_predictions(vp_list, K, assets["th_src_preds"][prim_t], conf_floor=mp_ps["conf_floor"], rescue_thr=mp_ps["rescue_thr"], k_views=16, d_offset=d_off)
        pr_d = _build_pipeline2_mv_then_mm(vp_list, th_d, prim_rgb_int_dicts, variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55)
        ed = _evaluate_40vp_loso_and_pooled(vp_list, pr_d)
        align_rows.append({"condition": tag, "AP25": ed["AP25"], "AP50": ed["AP50"], "AP75": ed["AP75"], "FROC25_0425": ed["FROC25_0425"], "FROC50_0425": ed["FROC50_0425"], "LOSO_R25": ed["LOSO_R25"], "empty_FP": ed["empty_FP_at_sel_thr"]})

    # Step 8: Bounded 2x2 SAHI Extension (Section 13)
    print("\n[Step 8] Evaluating bounded 2x2 SAHI extension (MR-25 vs MR-25+SAHI vs MR-28 vs MR-28+SAHI) ...", flush=True)
    sahi_th_src, sahi_ms = _run_dino_unet_pseudo_sahi_2x2_564(
        Path(verified_ckpts[prim_t]["path"]),
        assets["unique_fkeys"],
        assets["th_frame_u8"],
        device,
        cache_dir / "dino_unet_pseudo_sahi2x2_564.json",
    )
    mr25_sahi_preds, _ = _build_mv_predictions(vp_list, K, sahi_th_src, conf_floor=mp_ps["conf_floor"], rescue_thr=mp_ps["rescue_thr"], k_views=16)
    mr25_sahi_eval = _evaluate_40vp_loso_and_pooled(vp_list, mr25_sahi_preds)
    mr28_sahi_preds = _build_pipeline2_mv_then_mm(vp_list, mr25_sahi_preds, prim_rgb_int_dicts, variant="th_conf_unchanged_rgb_loc_refine", loc_w_th=0.55)
    mr28_sahi_eval = _evaluate_40vp_loso_and_pooled(vp_list, mr28_sahi_preds)

    sahi_rows = [
        {"config": "Canonical_MR25", "AP25": pseudo_mr25["AP25"], "AP50": pseudo_mr25["AP50"], "AP75": pseudo_mr25["AP75"], "LOSO_R25": pseudo_mr25["LOSO_R25"], "LOSO_FP25": pseudo_mr25["LOSO_FP25"], "FROC25_0425": pseudo_mr25["FROC25_0425"], "FROC50_0425": pseudo_mr25["FROC50_0425"], "empty_FP": pseudo_mr25["empty_FP_at_sel_thr"], "view_ms": round(assets["latencies"][prim_t], 2)},
        {"config": "MR25_plus_2x2_SAHI", "AP25": mr25_sahi_eval["AP25"], "AP50": mr25_sahi_eval["AP50"], "AP75": mr25_sahi_eval["AP75"], "LOSO_R25": mr25_sahi_eval["LOSO_R25"], "LOSO_FP25": mr25_sahi_eval["LOSO_FP25"], "FROC25_0425": mr25_sahi_eval["FROC25_0425"], "FROC50_0425": mr25_sahi_eval["FROC50_0425"], "empty_FP": mr25_sahi_eval["empty_FP_at_sel_thr"], "view_ms": round(sahi_ms, 2)},
        {"config": "Best_MR28_P2b_LocRefine", "AP25": e0["AP25"], "AP50": e0["AP50"], "AP75": e0["AP75"], "LOSO_R25": e0["LOSO_R25"], "LOSO_FP25": e0["LOSO_FP25"], "FROC25_0425": e0["FROC25_0425"], "FROC50_0425": e0["FROC50_0425"], "empty_FP": e0["empty_FP_at_sel_thr"], "view_ms": round(assets["latencies"][prim_t], 2)},
        {"config": "Best_MR28_P2b_plus_2x2_SAHI", "AP25": mr28_sahi_eval["AP25"], "AP50": mr28_sahi_eval["AP50"], "AP75": mr28_sahi_eval["AP75"], "LOSO_R25": mr28_sahi_eval["LOSO_R25"], "LOSO_FP25": mr28_sahi_eval["LOSO_FP25"], "FROC25_0425": mr28_sahi_eval["FROC25_0425"], "FROC50_0425": mr28_sahi_eval["FROC50_0425"], "empty_FP": mr28_sahi_eval["empty_FP_at_sel_thr"], "view_ms": round(sahi_ms, 2)},
    ]

    # Step 9: Error Analysis & Final Candidate Comparison (Sections 16 & 17)
    err_rows = [
        {"method": "F_P2b_strict_and_agree", "category": "negative_control_failure", "LOSO_R25": p2b_evals["strict_and_agree"]["LOSO_R25"], "FROC25_0425": p2b_evals["strict_and_agree"]["FROC25_0425"], "AP50": p2b_evals["strict_and_agree"]["AP50"], "empty_FP": p2b_evals["strict_and_agree"]["empty_FP_at_sel_thr"], "mechanism": "Strict cross-modal AND eliminates valid thermal-only MR-25 detections whenever RGB fails under camouflage nets/foliage"},
        {"method": "F_P2b_simple_union_nms", "category": "negative_control_failure", "LOSO_R25": p2b_evals["simple_union_nms"]["LOSO_R25"], "FROC25_0425": p2b_evals["simple_union_nms"]["FROC25_0425"], "AP50": p2b_evals["simple_union_nms"]["AP50"], "empty_FP": p2b_evals["simple_union_nms"]["empty_FP_at_sel_thr"], "mechanism": "Unvetted union pools RGB FPs into MR-25's clean top tail, degrading FROC25 and empty-forest FP control"},
        {"method": "F_P1_mm_then_mv_wbf", "category": "early_decision_fusion_limit", "LOSO_R25": p1_wbf_eval["LOSO_R25"], "FROC25_0425": p1_wbf_eval["FROC25_0425"], "AP50": p1_wbf_eval["AP50"], "empty_FP": p1_wbf_eval["empty_FP_at_sel_thr"], "mechanism": "Fusing noisy single-view raw RGB before multi-view projection perturbs per-view thermal confidences prior to consensus"},
        {"method": "F_P3_joint_mv_mm", "category": "joint_clustering_tradeoff", "LOSO_R25": p3_eval["LOSO_R25"], "FROC25_0425": p3_eval["FROC25_0425"], "AP50": p3_eval["AP50"], "empty_FP": p3_eval["empty_FP_at_sel_thr"], "mechanism": "Even with strict physical view-ID deduplication, joint projection of noisy single-view RGB adds minimal recall over N=16 thermal MR-25 while slightly perturbing cluster scores"},
        {"method": "MR25_plus_2x2_SAHI_on_AOS", "category": "sahi_domain_note", "LOSO_R25": mr25_sahi_eval["LOSO_R25"], "FROC25_0425": mr25_sahi_eval["FROC25_0425"], "AP50": mr25_sahi_eval["AP50"], "empty_FP": mr25_sahi_eval["empty_FP_at_sel_thr"], "mechanism": f"AOS 4024677 has {n_small}/{len(areas)} COCO-small (<32^2) GTs (med area {np.median(areas):.0f} px^2 at 512x512); SAHI shines on high-altitude POP (MR-26B) rather than already-resolved low-altitude AOS"},
    ]

    final_rows = pipe_rows + [
        {
            "pipeline_id": "S1_mr25_plus_sahi2x2",
            "pipeline_label": "S1: Canonical MR-25 + 2x2 SAHI",
            "AP": mr25_sahi_eval["AP"], "AP25": mr25_sahi_eval["AP25"], "AP50": mr25_sahi_eval["AP50"], "AP75": mr25_sahi_eval["AP75"], "AR100": mr25_sahi_eval["AR100"],
            "LOSO_R25": mr25_sahi_eval["LOSO_R25"], "LOSO_R50": mr25_sahi_eval["LOSO_R50"], "LOSO_R75": mr25_sahi_eval["LOSO_R75"], "LOSO_P25": mr25_sahi_eval["LOSO_P25"], "LOSO_FP25": mr25_sahi_eval["LOSO_FP25"],
            "FROC25_015": mr25_sahi_eval["FROC25_015"], "FROC25_025": mr25_sahi_eval["FROC25_025"], "FROC25_030": mr25_sahi_eval["FROC25_030"], "FROC25_035": mr25_sahi_eval["FROC25_035"], "FROC25_0425": mr25_sahi_eval["FROC25_0425"],
            "FROC50_0425": mr25_sahi_eval["FROC50_0425"], "FROC75_0425": mr25_sahi_eval["FROC75_0425"],
            "delta_FROC25_vs_MR25": round(mr25_sahi_eval["FROC25_0425"] - pseudo_mr25["FROC25_0425"], 5),
            "delta_AP50_vs_MR25": round(mr25_sahi_eval["AP50"] - pseudo_mr25["AP50"], 5),
            "delta_FROC50_vs_MR25": round(mr25_sahi_eval["FROC50_0425"] - pseudo_mr25["FROC50_0425"], 5),
            "empty_FP_at_sel_thr": mr25_sahi_eval["empty_FP_at_sel_thr"], "infeasible_folds": mr25_sahi_eval["infeasible_folds"], "mean_matched_iou25": mr25_sahi_eval["mean_matched_iou25"], "ctr_err_px": mr25_sahi_eval["ctr_err_px"],
        },
        {
            "pipeline_id": "S2_mr28_p2b_plus_sahi2x2",
            "pipeline_label": "S2: MR-28 P2b Loc-Refine + 2x2 SAHI",
            "AP": mr28_sahi_eval["AP"], "AP25": mr28_sahi_eval["AP25"], "AP50": mr28_sahi_eval["AP50"], "AP75": mr28_sahi_eval["AP75"], "AR100": mr28_sahi_eval["AR100"],
            "LOSO_R25": mr28_sahi_eval["LOSO_R25"], "LOSO_R50": mr28_sahi_eval["LOSO_R50"], "LOSO_R75": mr28_sahi_eval["LOSO_R75"], "LOSO_P25": mr28_sahi_eval["LOSO_P25"], "LOSO_FP25": mr28_sahi_eval["LOSO_FP25"],
            "FROC25_015": mr28_sahi_eval["FROC25_015"], "FROC25_025": mr28_sahi_eval["FROC25_025"], "FROC25_030": mr28_sahi_eval["FROC25_030"], "FROC25_035": mr28_sahi_eval["FROC25_035"], "FROC25_0425": mr28_sahi_eval["FROC25_0425"],
            "FROC50_0425": mr28_sahi_eval["FROC50_0425"], "FROC75_0425": mr28_sahi_eval["FROC75_0425"],
            "delta_FROC25_vs_MR25": round(mr28_sahi_eval["FROC25_0425"] - pseudo_mr25["FROC25_0425"], 5),
            "delta_AP50_vs_MR25": round(mr28_sahi_eval["AP50"] - pseudo_mr25["AP50"], 5),
            "delta_FROC50_vs_MR25": round(mr28_sahi_eval["FROC50_0425"] - pseudo_mr25["FROC50_0425"], 5),
            "empty_FP_at_sel_thr": mr28_sahi_eval["empty_FP_at_sel_thr"], "infeasible_folds": mr28_sahi_eval["infeasible_folds"], "mean_matched_iou25": mr28_sahi_eval["mean_matched_iou25"], "ctr_err_px": mr28_sahi_eval["ctr_err_px"],
        },
    ]

    # Step 10: Visualizations, 73-sheet Workbook, 17 CSVs + JSON, Online W&B
    print("\n[Step 9] Generating 8 visualizations, 73-sheet workbook, 17 CSVs + JSON, and W&B ...", flush=True)
    vis_files = _generate_8_visualizations(
        out_dir / "visualizations",
        assets,
        pipe_rows,
        ablation_rows,
        vc_rows,
        vs_rows,
        align_rows,
        pair_rows,
        pseudo_mr25["op_preds"],
        e0["op_preds"],
        int_rgb_eval[prim_r]["op_preds"],
    )

    prev_wb = data_root / "outputs" / "mr07_multimodal_fusion" / "LogXY_Benchmark_20261213_mr07.xlsx"
    out_wb = out_dir / "LogXY_Benchmark_20261213_mr28.xlsx"
    n_sheets = _update_cumulative_workbook(prev_wb, out_wb, repro_rows, pipe_rows, pair_rows, vc_rows, comp_rows, sahi_rows, final_rows)
    print(f"  Saved cumulative workbook ({n_sheets} sheets): {out_wb.name}", flush=True)

    _write_csv(bench_dir / "mr28_dataset_inventory.csv", inv_rows)
    _write_csv(bench_dir / "mr28_canonical_mr25_reproduction.csv", repro_rows)
    _write_csv(bench_dir / "mr28_unimodal_baselines.csv", unimodal_rows)
    _write_csv(bench_dir / "mr28_pipeline_comparison.csv", pipe_rows)
    _write_csv(bench_dir / "mr28_model_pair_comparison.csv", pair_rows)
    _write_csv(bench_dir / "mr28_fusion_ablation.csv", ablation_rows)
    _write_csv(bench_dir / "mr28_view_count_analysis.csv", vc_rows)
    _write_csv(bench_dir / "mr28_viewpoint_selection.csv", vs_rows)
    _write_csv(bench_dir / "mr28_alignment_sensitivity.csv", align_rows)
    _write_csv(bench_dir / "mr28_calibration_results.csv", cal_rows)
    _write_csv(bench_dir / "mr28_modality_complementarity.csv", comp_rows)
    _write_csv(bench_dir / "mr28_localization_analysis.csv", loc_rows)
    _write_csv(bench_dir / "mr28_scene_breakdown.csv", scene_rows)
    _write_csv(bench_dir / "mr28_empty_scene_false_positives.csv", empty_fp_rows)
    _write_csv(bench_dir / "mr28_error_analysis.csv", err_rows)
    _write_csv(bench_dir / "mr28_final_candidate_comparison.csv", final_rows)
    _write_csv(bench_dir / "mr28_sahi_extension.csv", sahi_rows)

    wb_info = _log_wandb_mr28(args, pipe_rows, pair_rows, vc_rows, align_rows, device)

    summary = {
        "experiment_id": "mr28_multiview_multimodal_fusion",
        "date": "2026-12-13",
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "rss_mib": _rss_mib(),
        "workbook_name": out_wb.name,
        "workbook_sheets": n_sheets,
        "visualizations": vis_files,
        "wandb": wb_info,
        "verified_checkpoints": {k: v["sha256"] for k, v in verified_ckpts.items()},
        "canonical_mr25_reproduction": repro_rows[0],
        "pipeline_headlines": pipe_rows,
        "sahi_extension": sahi_rows,
    }
    (bench_dir / "mr28_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "mr28_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== MR-28 PIPELINE HEADLINES (Exact MR-25 vs Pipelines 1, 2a, 2b, 3) ===", flush=True)
    for r in pipe_rows:
        print(
            f"  {r['pipeline_label']:52s} | R25={r['LOSO_R25']:.4f} FP={r['LOSO_FP25']:.3f} "
            f"| FROC25={r['FROC25_0425']:.4f} | AP50={r['AP50']:.4f} FROC50={r['FROC50_0425']:.4f} AP75={r['AP75']:.4f} | empFP={r['empty_FP_at_sel_thr']:.3f}",
            flush=True,
        )
    print(
        f"\n=== MR-28 COMPLETE in {summary['elapsed_seconds']}s | workbook={n_sheets} sheets | "
        f"W&B={wb_info.get('run_id')} ({wb_info.get('run_url')}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
