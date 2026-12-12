#!/usr/bin/env python3
"""MR-26B: MR-25 Baseline Reconciliation and Small-Target Dino U-Net SAHI Optimization.

Part 1 — Exact MR-25 vs. MR-26 Reconciliation & Matched Small-Component Rescue (AOS TRAIN+VALID):
1. Reproduces MR-25's exact cached `F_cons_rescue_N16_R55_orig_ctr` (0.9750 LOSO R25 / 0.333 FP25 / 0.9948 FROC25).
2. Runs a 6-step causal discrepancy waterfall from MR-26 -> MR-25 quantifying each factor
   (calibration grid + silent fallback, rescue_thr, baseline_length_scale/assoc, conf_floor, FP16->FP32).
3. Evaluates matched Arms A–E (Exact MR-25 + small-component rescue ma=32/16/8 & conf-dep) across all
   3 fixed DinoUNet checkpoints (`dino_unet_pseudo_mask`, `dino_unet_box_mask`, `mr23_arm_c`) using exact
   feasibility-aware atomic calibration, reporting empty-scene FP at actual selected thresholds.

Part 2 — Dino U-Net Higher-Resolution & Segmentation-Specific SAHI Pilot (POP cal200 -> dev200):
4. Compares A (256x320), B1 (384x480), B2 (512x640), C (2x2 20% overlap), D (3x3 20% overlap),
   E (Full+2x2), and F (Best + MR-26 adaptive area HPO), contrasting Method 1 (tile box-WBF merge) vs.
   Method 2 (Hann-feathered probability-map stitching) with resolution-normalized min_area, tile-boundary
   artifact measurements, updated 6-stage upstream activation recovery decomposition, and per-altitude
   (30m / 50m / 70m) + per-sequence breakdowns (protected_test900 strictly locked).

Part 3 — Deliverables:
5. Eight local PNG charts, 63-sheet cumulative workbook extension, sanitized repo CSV/JSON exports,
   and mandatory online W&B aggregate tracking + native bar charts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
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
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image
import torch

from forestpersons import aos_pose_correction as apc
from forestpersons import aos_visibility as av
from forestpersons.detection import box_iou
from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.joint_dino_unet_fcos import DinoUNetJointFCOS
from forestpersons.mr25_multiview_fusion import fuse_projected_detections, project_multiview_detections
from forestpersons.mr26_adaptive_postproc import (
    ComponentCandidate,
    assert_mr26_split_allowed,
    decompose_small_target_failures,
    evaluate_predictions_with_size_and_visibility,
    extract_components_with_stats,
    filter_candidates_to_predictions,
)
from forestpersons.mr26b_reconciliation_sahi import (
    MR25_EXACT_MODEL_PARAMS,
    compute_tile_grid,
    map_tile_box_to_native,
    measure_tile_boundary_artifact,
    merge_tile_box_detections,
    run_mr25_exact_with_small_rescue,
    scale_min_area_for_grid,
    select_atomic_threshold_with_feasibility,
    stitch_tile_prob_maps,
)
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.segmentation import DinoUNetInspired, load_dino_unet_inspired


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "dino_unet_pseudo_mask": {
        "display": "DinoUNet Pseudo (16C.7)",
        "kind": "dino_unet",
        "expected_sha256_prefix": "2fede9b939e6",
        "rel_ckpt": "outputs/phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt",
        "mr25_cache_name": "dino_unet_pseudo_16c7",
    },
    "dino_unet_box_mask": {
        "display": "DinoUNet Box (16C.7)",
        "kind": "dino_unet",
        "expected_sha256_prefix": "4810e3633e01",
        "rel_ckpt": "outputs/phase16c6_dino_unet_thermal/dino_unet_box_mask/dino_unet_trainable.pt",
        "mr25_cache_name": "dino_unet_box_16c7",
    },
    "mr23_arm_c": {
        "display": "MR-23 Arm C (Pseudo)",
        "kind": "mr23_arm_c",
        "expected_sha256_prefix": "84f5fa05913a",
        "rel_ckpt": "outputs/mr23_joint_dino_unet_fcos/checkpoints/arm_c_dino_unet_seg.pt",
        "mr25_cache_name": "mr23_arm_c_pseudo",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def write_csv_lf(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _mps_driver_mib(device: torch.device) -> float:
    try:
        if device.type == "mps":
            torch.mps.synchronize()
            return round(float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0), 1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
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


def _load_shared_decoders(ckpt_paths: dict[str, Path], device: torch.device) -> tuple[DinoUNetInspired, dict[str, tuple[str, Any]]]:
    base_model = load_dino_unet_inspired(local_files_only=True).to(device).eval()
    decoders: dict[str, tuple[str, Any]] = {}
    for m, spec in MODEL_SPECS.items():
        payload = torch.load(ckpt_paths[m], map_location="cpu", weights_only=False)
        if spec["kind"] == "dino_unet":
            mod = DinoUNetInspired(
                base_model.backbone,
                hidden_size=base_model.hidden_size,
                image_mean=base_model.image_mean.view(-1).tolist(),
                image_std=base_model.image_std.view(-1).tolist(),
            )
            state = payload["trainable_state"] if "trainable_state" in payload else payload
            mod.load_trainable_state_dict(state)
            mod.to(device).eval()
            decoders[m] = ("dino_unet", mod)
        else:
            mod = DinoUNetJointFCOS(None, enable_fcos_head=False, enable_seg_head=True)
            mod.load_state_dict(payload["trainable_state"], strict=True)
            mod.to(device).eval()
            decoders[m] = ("mr23_arm_c", mod)
    return base_model, decoders


def _infer_batch_all_three(
    base_model: DinoUNetInspired,
    decoders: dict[str, tuple[str, Any]],
    batch_u8: list[np.ndarray],
    target_hw: tuple[int, int],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], float, dict[str, float]]:
    """Run one shared DINOv3 forward at ``target_hw=(H, W)`` across all 3 decoders."""

    H, W = target_hw
    batch_np = []
    for arr in batch_u8:
        im = Image.fromarray(arr, mode="L").resize((W, H), Image.Resampling.BILINEAR)
        g = np.asarray(im, dtype=np.float32) / 255.0
        batch_np.append(np.stack([g, g, g], axis=0))
    x = torch.from_numpy(np.stack(batch_np, axis=0)).to(device=device, dtype=torch.float32)

    with torch.inference_mode():
        tb0 = time.perf_counter()
        x_norm = (x - base_model.image_mean) / base_model.image_std
        outputs = base_model.backbone(pixel_values=x_norm, output_hidden_states=True, return_dict=True)
        hg, wg = H // 16, W // 16
        npatch = hg * wg
        grids = [
            outputs.hidden_states[li][:, -npatch:, :]
            .transpose(1, 2)
            .reshape(len(batch_u8), base_model.hidden_size, hg, wg)
            .contiguous()
            .float()
            for li in (3, 6, 9, 12)
        ]
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
        t_bb = time.perf_counter() - tb0

        probs_out: dict[str, np.ndarray] = {}
        t_dec: dict[str, float] = {}
        for m, (kind, mod) in decoders.items():
            td0 = time.perf_counter()
            if kind == "dino_unet":
                sp = mod.spatial_prior(x)
                sem = [proj(g) for proj, g in zip(mod.semantic_projections, grids)]
                fused = [f(s, e) for f, s, e in zip(mod.fusions, sp, sem)]
                f4, f8, f16, f32 = mod.fapm(fused)
                d16 = mod.decode16(f32, f16)
                d8 = mod.decode8(d16, f8)
                d4 = mod.decode4(d8, f4)
                dec_full = torch.nn.functional.interpolate(d4, size=(H, W), mode="bilinear", align_corners=False)
                logits = mod.full_resolution(dec_full)
            else:
                logits = mod(x, raw_semantic_grids=torch.stack(grids, dim=1), run_fcos=False, run_seg=True)["seg_logits"]
            probs_out[m] = torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
            t_dec[m] = time.perf_counter() - td0
    return probs_out, t_bb, t_dec


# ---------------------------------------------------------------------------
# Part 1: Exact MR-25 Reconciliation & Matched Small-Component Rescue (AOS)
# ---------------------------------------------------------------------------


def _load_aos_40vp_context(data_root: Path) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], np.ndarray]:
    assert_mr26_split_allowed("aos_train_valid")
    yolo_zip = data_root / "data" / "aos" / "downloads" / "YOLO.zip"
    raw_root = data_root / "data" / "aos" / "raw_lowres" / "RAW_lowresRGB"
    mr18b_csv = data_root / "outputs" / "mr18b_aos_visibility_optimization" / "real_optimization_per_viewpoint.csv"

    vp_focal: dict[str, dict[str, Any]] = {}
    with mr18b_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("candidate_id") == "B_glv_opt_integral":
                av.assert_non_test_scene(r["split"], r["scene"])
                vp_focal[r["viewpoint_id"]] = {
                    "split": r["split"], "scene": r["scene"],
                    "d_opt": float(r["d_used"]), "tx_opt": float(r["tx_deg"]), "ty_opt": float(r["ty_deg"]),
                }

    K = av.flir_rectified_intrinsics()
    allowed_scenes = [
        ("TRAIN", "O1", False), ("TRAIN", "O2", False), ("TRAIN", "O3", False),
        ("TRAIN", "O4", False), ("TRAIN", "O5", False), ("TRAIN", "F8", True), ("TRAIN", "F10", True),
        ("VALID", "O6", False),
    ]
    frame_uint8: dict[str, np.ndarray] = {}
    vp_list: list[dict[str, Any]] = []
    ann_id = 1

    with zipfile.ZipFile(yolo_zip, "r") as zf:
        for split, scene, is_empty in allowed_scenes:
            av.assert_non_test_scene(split, scene)
            sc_raw = raw_root / scene
            poses_data = json.loads((sc_raw / "poses" / "thermal_poses.json").read_text(encoding="utf-8"))["images"]
            imgs_list, Ms_list, stems = [], [], []
            for it in poses_data:
                fn = it["imagefile"]
                p_img = sc_raw / "thermal_rect_meanAdj" / fn
                if not p_img.is_file():
                    continue
                imgs_list.append(np.asarray(Image.open(p_img), dtype=np.float32))
                Ms_list.append(np.asarray(it["M3x4"], dtype=np.float64))
                stems.append(Path(fn).stem)
            raw_stack = np.stack(imgs_list, axis=0)
            lo, hi = float(np.percentile(raw_stack, 0.5)), float(np.percentile(raw_stack, 99.5))
            imgs_norm = np.clip((raw_stack - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            Ms_arr = np.stack(Ms_list, axis=0)
            centers = np.stack([av.camera_center_from_m3x4(m) for m in Ms_arr], axis=0)
            stem_to_idx = {s: i for i, s in enumerate(stems)}

            for vp_id in sorted(k for k, v in vp_focal.items() if v["scene"] == scene):
                finfo = vp_focal[vp_id]
                stem = "_".join(vp_id.split("_")[3:])
                ref_idx = stem_to_idx[stem]
                lbl_entry = f"YOLO/data/SARAOS/img/{split}/{scene}/orig_{stem}_rot000.txt"
                gts = []
                for ln in zf.read(lbl_entry).decode("utf-8", errors="replace").splitlines():
                    ps = ln.strip().split()
                    if len(ps) < 5:
                        continue
                    cx, cy, bw, bh = map(float, ps[1:5])
                    x1, y1 = max(0.0, (cx - 0.5 * bw) * 512), max(0.0, (cy - 0.5 * bh) * 512)
                    x2, y2 = min(512.0, (cx + 0.5 * bw) * 512), min(512.0, (cy + 0.5 * bh) * 512)
                    if x2 > x1 and y2 > y1:
                        gts.append(EvaluationGroundTruth(vp_id, ann_id, [x1, y1, x2, y2]))
                        ann_id += 1
                idx_r55_n16, _ = apc.select_aperture_views_controlled(centers, centers[ref_idx], aperture_radius=5.5, max_views=16, ref_index=ref_idx)
                for ui in idx_r55_n16:
                    fkey = f"{scene}:{int(ui):04d}"
                    if fkey not in frame_uint8:
                        frame_uint8[fkey] = av.normalize_integral_to_uint8(imgs_norm[int(ui)], None, mode="minmax")
                vp_list.append({
                    "vp_id": vp_id, "split": split, "scene": scene, "is_empty": is_empty,
                    "ref_idx": int(ref_idx), "ref_fkey": f"{scene}:{int(ref_idx):04d}",
                    "view_indices": [int(i) for i in idx_r55_n16],
                    "gts": gts, "d_opt": finfo["d_opt"], "tx_opt": finfo["tx_opt"], "ty_opt": finfo["ty_opt"],
                    "orig_Ms": Ms_arr,
                })
    return vp_list, frame_uint8, K


def _eval_aos_loso_and_o6(
    vp_list: list[dict[str, Any]],
    preds_by_vp: dict[str, list[EvaluationPrediction]],
    *,
    fp_budget: float = 0.425,
    use_coarse_mr26_grid: bool = False,
) -> dict[str, Any]:
    """Evaluate 6-fold LOSO, TRAIN7->O6, pooled FROC25/AP25, feasibility, & empty FP at ACTUAL selected thr."""

    pos_scenes = ("O1", "O2", "O3", "O4", "O5", "O6")
    gt_by_vp = {v["vp_id"]: v["gts"] for v in vp_list}
    src_sizes = {v["vp_id"]: (512, 512) for v in vp_list}
    empty_ids = [v["vp_id"] for v in vp_list if v["is_empty"]]

    def _select_thr(cal_vps: list[dict[str, Any]]) -> dict[str, Any]:
        cal_ids = [v["vp_id"] for v in cal_vps]
        if not use_coarse_mr26_grid:
            return select_atomic_threshold_with_feasibility(
                cal_image_ids=cal_ids, gt_by_image=gt_by_vp, preds_by_image=preds_by_vp,
                fp_budget=fp_budget, iou_thr=0.25,
            )
        # Replicate MR-26's exact coarse 10-point grid with silent fallback to 0.90 (for Step 0 diagnostic!)
        best_thr, best_sc, feas = 0.90, (-1.0, -999.0), False
        for thr in (0.30, 0.45, 0.60, 0.70, 0.80, 0.85, 0.90, 0.94, 0.97, 0.99):
            op = [p for v in cal_vps for p in preds_by_vp[v["vp_id"]] if p.confidence >= thr]
            m = evaluate_predictions_with_size_and_visibility(
                ground_truth=[g for v in cal_vps for g in v["gts"]],
                predictions_operating=op, predictions_ranked=op,
                image_ids=cal_ids, source_size_by_image=src_sizes,
            )
            if m["FP25_img"] <= fp_budget and (m["R25"], -m["FP25_img"]) > best_sc:
                best_sc = (m["R25"], -m["FP25_img"])
                best_thr = thr
                feas = (m["tp25"] > 0)
        return {"threshold": best_thr, "feasible_non_trivial": feas}

    fold_r25, fold_fp25, fold_r50, fold_emp_fp, sel_thrs = [], [], [], [], []
    infeasible_folds = 0
    for held in pos_scenes:
        cal_vps = [v for v in vp_list if v["scene"] != held]
        ev_vps = [v for v in vp_list if v["scene"] == held]
        sel = _select_thr(cal_vps)
        thr = float(sel["threshold"])
        sel_thrs.append(thr)
        if not sel["feasible_non_trivial"]:
            infeasible_folds += 1
        ev_op = [p for v in ev_vps for p in preds_by_vp[v["vp_id"]] if p.confidence >= thr]
        em = evaluate_predictions_with_size_and_visibility(
            ground_truth=[g for v in ev_vps for g in v["gts"]],
            predictions_operating=ev_op, predictions_ranked=ev_op,
            image_ids=[v["vp_id"] for v in ev_vps], source_size_by_image=src_sizes,
        )
        fold_r25.append(em["R25"]); fold_fp25.append(em["FP25_img"]); fold_r50.append(em["R50"])
        # Empty-scene FP at THIS fold's actual selected threshold!
        ef = sum(1 for eid in empty_ids for p in preds_by_vp[eid] if p.confidence >= thr) / max(len(empty_ids), 1)
        fold_emp_fp.append(ef)

    # TRAIN7 -> VALID/O6
    o6_r25, o6_fp25, o6_r50 = fold_r25[-1], fold_fp25[-1], fold_r50[-1]

    # Pooled ranked FROC25 & AP25 across all 40 viewpoints
    all_rk = [p for v in vp_list for p in preds_by_vp[v["vp_id"]]]
    med_thr = float(np.median(sel_thrs))
    pooled = evaluate_predictions_with_size_and_visibility(
        ground_truth=[g for v in vp_list for g in v["gts"]],
        predictions_operating=[p for p in all_rk if p.confidence >= med_thr],
        predictions_ranked=all_rk,
        image_ids=[v["vp_id"] for v in vp_list],
        source_size_by_image=src_sizes,
        empty_image_ids=set(empty_ids),
    )
    return {
        "loso_R25": round(float(np.mean(fold_r25)), 4),
        "loso_FP25": round(float(np.mean(fold_fp25)), 4),
        "loso_R50": round(float(np.mean(fold_r50)), 4),
        "o6_R25": round(float(o6_r25), 4),
        "o6_FP25": round(float(o6_fp25), 4),
        "o6_R50": round(float(o6_r50), 4),
        "infeasible_folds": int(infeasible_folds),
        "median_sel_thr": round(med_thr, 5),
        "empty_FP_at_sel_thr": round(float(np.mean(fold_emp_fp)), 3),
        "pooled_AP25": pooled["AP25"],
        "pooled_FROC25_030": pooled["FROC25_030"],
        "pooled_FROC25_0425": pooled["FROC25_0425"],
        "pooled_FROC50_0425": pooled["FROC50_0425"],
    }


def run_part1_mr25_reconciliation(
    data_root: Path,
    ckpt_paths: dict[str, Path],
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reproduce exact MR-25, run 6-step causal waterfall, and evaluate matched rescue Arms A–E."""

    print("[MR-26B Part 1] Loading AOS TRAIN+VALID 40 viewpoints & exact FP32 probability maps ...", flush=True)
    vp_list, frame_uint8, K = _load_aos_40vp_context(data_root)
    fkeys = list(frame_uint8.keys())

    # 1. Exact FP32 inference across all 564 AOS source frames (fast: ~14s shared backbone!)
    base_model, decoders = _load_shared_decoders(ckpt_paths, device)
    probs_fp32: dict[str, dict[str, np.ndarray]] = {m: {} for m in MODEL_SPECS}
    for i0 in range(0, len(fkeys), 8):
        bk = fkeys[i0 : i0 + 8]
        p_out, _, _ = _infer_batch_all_three(base_model, decoders, [frame_uint8[k] for k in bk], (256, 320), device)
        for m in MODEL_SPECS:
            for bi, k in enumerate(bk):
                probs_fp32[m][k] = p_out[m][bi]
    del base_model, decoders
    _clear_mem(device)

    # Also load MR-26's FP16 cached probs for Step 0–4 of the causal waterfall!
    mr26_cache = data_root / "outputs" / "mr26_small_target_hpo" / "cache"
    probs_fp16_pseudo: dict[str, np.ndarray] = {}
    cp16 = mr26_cache / "aos_tv_n16r55_dino_unet_pseudo_mask_fp16.npz"
    mp16 = mr26_cache / "aos_tv_n16r55_dino_unet_pseudo_mask_meta.json"
    if cp16.exists() and mp16.exists():
        meta16 = json.loads(mp16.read_text(encoding="utf-8"))
        arr16 = np.load(cp16)["probs"].astype(np.float32)
        probs_fp16_pseudo = {k: arr16[i] for i, k in enumerate(meta16["keys"])}
    else:
        probs_fp16_pseudo = {k: v.astype(np.float16).astype(np.float32) for k, v in probs_fp32["dino_unet_pseudo_mask"].items()}

    # 2. Exact MR-25 pred_cache reproduction check!
    mr25_pred_dir = data_root / "outputs" / "mr25_geometric_multiview_detection" / "pred_cache"
    waterfall_rows: list[dict[str, Any]] = []

    cands_fp16_pseudo = {k: extract_components_with_stats(probs_fp16_pseudo[k], image_id=k, source_size=(512, 512), mask_threshold=0.30) for k in fkeys}
    cands_fp32: dict[str, dict[str, list[ComponentCandidate]]] = {}
    for m in MODEL_SPECS:
        mt = float(MR25_EXACT_MODEL_PARAMS[m]["mask_thr"])
        cands_fp32[m] = {k: extract_components_with_stats(probs_fp32[m][k], image_id=k, source_size=(512, 512), mask_threshold=mt) for k in fkeys}

    # 6-Step Causal Waterfall on dino_unet_pseudo_mask (MR-26 -> Exact MR-25!)
    wf_specs = [
        ("0_MR26_baseline_exact", cands_fp16_pseudo, True,  0.92,  1.50, 0.20, 20.0, 0.15),
        ("1_plus_atomic_cal_no_fallback", cands_fp16_pseudo, False, 0.92,  1.50, 0.20, 20.0, 0.15),
        ("2_plus_mr25_rescue_thr_0995", cands_fp16_pseudo, False, 0.995, 1.50, 0.20, 20.0, 0.15),
        ("3_plus_mr25_geom_scale065_iou25", cands_fp16_pseudo, False, 0.995, 0.65, 0.25, 18.0, 0.15),
        ("4_plus_mr25_conf_floor_050", cands_fp16_pseudo, False, 0.995, 0.65, 0.25, 18.0, 0.50),
        ("5_plus_fp32_exact_probs", cands_fp32["dino_unet_pseudo_mask"], False, 0.995, 0.65, 0.25, 18.0, 0.50),
    ]
    for step_lbl, c_src, use_coarse, r_thr, b_scale, a_iou, c_dist, c_flr in wf_specs:
        preds_vp = {}
        for v in vp_list:
            pv = {vi: c_src[f"{v['scene']}:{vi:04d}"] for vi in v["view_indices"]}
            preds_vp[v["vp_id"]] = run_mr25_exact_with_small_rescue(
                pv, K=K, extrinsics_m3x4=v["orig_Ms"], ref_idx=v["ref_idx"],
                distance_d=v["d_opt"], tilt_x_deg=v["tx_opt"], tilt_y_deg=v["ty_opt"],
                image_id=v["vp_id"], model_key="dino_unet_pseudo_mask", arm="A_exact_mr25",
                assoc_iou=a_iou, center_dist_px=c_dist, baseline_length_scale=b_scale,
                source_conf_floor_override=c_flr, single_view_rescue_conf_override=r_thr,
            )
        ev = _eval_aos_loso_and_o6(vp_list, preds_vp, fp_budget=0.425, use_coarse_mr26_grid=use_coarse)
        waterfall_rows.append({"step": step_lbl, "model": "dino_unet_pseudo_mask", **ev})

    # Verify Step 6: Direct reproduction from MR-25 saved pred_cache JSON!
    p_mr25_json = mr25_pred_dir / "dino_unet_pseudo_16c7_src.json"
    if not p_mr25_json.exists():
        # Check exact filename inside pred_cache
        cand_jsons = list(mr25_pred_dir.glob("*pseudo*")) if mr25_pred_dir.exists() else []
        p_mr25_json = cand_jsons[0] if cand_jsons else p_mr25_json
    if p_mr25_json.exists():
        raw_c = json.loads(p_mr25_json.read_text(encoding="utf-8"))
        src_p = raw_c.get("src_preds", raw_c.get("predictions", raw_c))
        preds_vp_c = {}
        for v in vp_list:
            per_v = {
                vi: [EvaluationPrediction(f"{v['scene']}:{vi:04d}", list(r[:4]), float(r[4])) for r in src_p.get(f"{v['scene']}:{vi:04d}", [])]
                for vi in v["view_indices"]
            }
            proj = project_multiview_detections(
                per_v, v["view_indices"], v["orig_Ms"], v["ref_idx"], K,
                distance_d=v["d_opt"], tilt_x_deg=v["tx_opt"], tilt_y_deg=v["ty_opt"],
                projection_mode="center_scale", source_conf_floor=0.50,
            )
            fused, _ = fuse_projected_detections(
                proj, image_id=v["vp_id"], method="F_mv_consensus",
                all_view_indices=v["view_indices"], extrinsics_m3x4=v["orig_Ms"], ref_index=v["ref_idx"], K=K,
                distance_d=v["d_opt"], tilt_x_deg=v["tx_opt"], tilt_y_deg=v["ty_opt"],
                assoc_iou=0.25, center_dist_px=18.0, baseline_length_scale=0.65,
                min_distinct_views=2, single_view_rescue_conf=0.995,
            )
            preds_vp_c[v["vp_id"]] = fused
        ev_c = _eval_aos_loso_and_o6(vp_list, preds_vp_c, fp_budget=0.425, use_coarse_mr26_grid=False)
        waterfall_rows.append({"step": "6_MR25_pred_cache_exact_repro", "model": "dino_unet_pseudo_mask", **ev_c})

    print("\n[MR-26B] Causal Discrepancy Waterfall (MR-26 -> Exact MR-25, dino_unet_pseudo_mask):", flush=True)
    for r in waterfall_rows:
        print(f"  {r['step']:34s} | LOSO R25={r['loso_R25']:.4f} FP25={r['loso_FP25']:.4f} R50={r['loso_R50']:.4f} | FROC25@0425={r['pooled_FROC25_0425']:.4f} AP25={r['pooled_AP25']:.4f} | empFP@sel={r['empty_FP_at_sel_thr']:.3f} infeas={r['infeasible_folds']}", flush=True)

    # 3. Matched Small-Component Rescue Arms A–E on top of EXACT MR-25 (all 3 models, budgets 0.425 & 0.30!)
    arms_order = ["A_exact_mr25", "B_mr25_plus_ma32", "C_mr25_plus_ma16", "D_mr25_plus_ma8", "E_mr25_plus_conf_dep"]
    matched_rows: list[dict[str, Any]] = []
    for m in MODEL_SPECS:
        for arm in arms_order:
            t0 = time.perf_counter()
            preds_vp = {}
            for v in vp_list:
                pv = {vi: cands_fp32[m][f"{v['scene']}:{vi:04d}"] for vi in v["view_indices"]}
                preds_vp[v["vp_id"]] = run_mr25_exact_with_small_rescue(
                    pv, K=K, extrinsics_m3x4=v["orig_Ms"], ref_idx=v["ref_idx"],
                    distance_d=v["d_opt"], tilt_x_deg=v["tx_opt"], tilt_y_deg=v["ty_opt"],
                    image_id=v["vp_id"], model_key=m, arm=arm,
                )
            f_ms = round((time.perf_counter() - t0) * 1000.0 / max(len(vp_list), 1), 2)
            for bud in (0.425, 0.30):
                ev = _eval_aos_loso_and_o6(vp_list, preds_vp, fp_budget=bud, use_coarse_mr26_grid=False)
                matched_rows.append({"model": m, "arm": arm, "fp_budget": bud, "fusion_ms_vp": f_ms, **ev})

    print("\n[MR-26B] Matched Rescue Arms A–E on Exact MR-25 (Budget <= 0.425):", flush=True)
    for r in [x for x in matched_rows if abs(x["fp_budget"] - 0.425) < 1e-6]:
        print(f"  {r['model']:22s} {r['arm']:22s} | LOSO R25={r['loso_R25']:.4f} FP25={r['loso_FP25']:.4f} R50={r['loso_R50']:.4f} | FROC25={r['pooled_FROC25_0425']:.4f} AP25={r['pooled_AP25']:.4f} | empFP@sel={r['empty_FP_at_sel_thr']:.3f} infeas={r['infeasible_folds']} ({r['fusion_ms_vp']}ms)", flush=True)

    return waterfall_rows, matched_rows


# ---------------------------------------------------------------------------
# Part 2: POP Higher-Resolution & Segmentation-Specific SAHI Pilot
# ---------------------------------------------------------------------------


def _parse_pop_altitude_and_seq(fname: str) -> tuple[str, str]:
    # e.g. F13_0457_30.358.JPG -> seq=F13, alt_bucket=30m
    seq = fname.split("_")[0]
    m = re.search(r"_([0-9]+\.?[0-9]*)\.(jpg|jpeg|png)$", fname, re.I)
    if not m:
        return seq, "unknown"
    val = float(m.group(1))
    if val < 40.0:
        return seq, "30m"
    if val < 60.0:
        return seq, "50m"
    return seq, "70m"


def run_part2_pop_sahi_pilot(
    data_root: Path,
    ckpt_paths: dict[str, Path],
    device: torch.device,
) -> dict[str, Any]:
    """Run POP cal200 -> dev200 resolution & segmentation SAHI pilot across all 3 DinoUNet checkpoints."""

    assert_mr26_split_allowed("calibration200")
    assert_mr26_split_allowed("development200")
    print("\n[MR-26B Part 2] Loading POP calibration200 & development200 (protected_test900 locked) ...", flush=True)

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
        imgs_u8, src_sizes, fnames, alt_by_id, seq_by_id = {}, {}, {}, {}, {}
        gts, gt_by_img = [], defaultdict(list)
        for iid in ids:
            fn = str(im_by_id[iid]["file_name"])
            fnames[iid] = fn
            seq_s, alt_s = _parse_pop_altitude_and_seq(fn)
            seq_by_id[iid] = seq_s
            alt_by_id[iid] = alt_s
            arr = np.asarray(Image.open(pop_val_root / "JPEGImages" / fn).convert("L"), dtype=np.uint8)
            imgs_u8[iid] = arr
            src_sizes[iid] = (arr.shape[1], arr.shape[0])
            for a in anns_by_img.get(iid, []):
                x, y, w, h = map(float, a["bbox"])
                if w > 0 and h > 0:
                    g = EvaluationGroundTruth(iid, int(a["id"]), [x, y, x + w, y + h])
                    gts.append(g); gt_by_img[iid].append(g)
        splits[skey] = {
            "ids": ids, "imgs_u8": imgs_u8, "src_sizes": src_sizes, "fnames": fnames,
            "alt_by_id": alt_by_id, "seq_by_id": seq_by_id, "gts": gts, "gt_by_img": dict(gt_by_img),
            "empty_ids": {iid for iid in ids if not gt_by_img.get(iid)},
        }

    all_ids = splits["cal"]["ids"] + splits["eval"]["ids"]
    all_u8 = {**splits["cal"]["imgs_u8"], **splits["eval"]["imgs_u8"]}
    all_sizes = {**splits["cal"]["src_sizes"], **splits["eval"]["src_sizes"]}

    base_model, decoders = _load_shared_decoders(ckpt_paths, device)

    # Storage for lightweight per-mode candidates, failure counts, timings, & seam artifacts
    mode_results: list[dict[str, Any]] = []
    failure_recovery_rows: list[dict[str, Any]] = []
    altitude_rows: list[dict[str, Any]] = []
    seam_artifact_rows: list[dict[str, Any]] = []
    qual_pop: dict[str, Any] = {}

    # Keep full 256x320 prob maps in RAM (400 x 256 x 320 x 4B x 3 ~ 390 MB) so E (Full+2x2) needs 0 extra inference!
    full256_probs: dict[str, dict[int, np.ndarray]] = {m: {} for m in MODEL_SPECS}
    full256_cands: dict[str, dict[int, list[ComponentCandidate]]] = {m: {} for m in MODEL_SPECS}
    tile2x2_cands_native: dict[str, dict[int, list[EvaluationPrediction]]] = {m: {} for m in MODEL_SPECS}
    best_stitched_cands: dict[str, dict[str, dict[int, list[ComponentCandidate]]]] = {m: {} for m in MODEL_SPECS}
    best_mode_meta: dict[str, tuple[str, float, float, int, int]] = {}  # model -> (mode_name, ms, mem, gh, gw)

    def _eval_and_record_mode(
        *,
        mode_name: str,
        eff_res: str,
        grid_hw: tuple[int, int],
        cands_by_m: dict[str, dict[int, list[ComponentCandidate]]] | None,
        pre_preds_by_m: dict[str, dict[int, list[EvaluationPrediction]]] | None,
        probs_for_fail_by_m: dict[str, dict[int, np.ndarray]] | None,
        ms_by_m: dict[str, float],
        peak_mib: float,
    ) -> None:
        gh, gw = grid_hw
        for m in MODEL_SPECS:
            spec = MR25_EXACT_MODEL_PARAMS[m]
            agg = str(spec["score_agg"])
            base_ma_scaled = scale_min_area_for_grid(int(spec["base_min_area"]), grid_h=gh, grid_w=gw)
            src_thr = float(spec["source_thr"])

            # Build ranked predictions (unthresholded) + source-locked operating predictions
            cal_rk: dict[int, list[EvaluationPrediction]] = {}
            eval_rk: dict[int, list[EvaluationPrediction]] = {}
            eval_src_op: list[EvaluationPrediction] = []
            if cands_by_m is not None:
                for iid in splits["cal"]["ids"]:
                    cal_rk[iid] = filter_candidates_to_predictions(cands_by_m[m][iid], method="A_fixed_baseline", score_aggregation=agg, min_area=base_ma_scaled, apply_score_cutoff=False)
                for iid in splits["eval"]["ids"]:
                    rk = filter_candidates_to_predictions(cands_by_m[m][iid], method="A_fixed_baseline", score_aggregation=agg, min_area=base_ma_scaled, apply_score_cutoff=False)
                    eval_rk[iid] = rk
                    eval_src_op.extend([p for p in rk if p.confidence >= src_thr])
            else:
                assert pre_preds_by_m is not None
                for iid in splits["cal"]["ids"]:
                    cal_rk[iid] = list(pre_preds_by_m[m][iid])
                for iid in splits["eval"]["ids"]:
                    rk = list(pre_preds_by_m[m][iid])
                    eval_rk[iid] = rk
                    eval_src_op.extend([p for p in rk if p.confidence >= src_thr])

            eval_rk_flat = [p for iid in splits["eval"]["ids"] for p in eval_rk[iid]]

            # 1. Source-locked operating point + descriptive FROC
            m_src = evaluate_predictions_with_size_and_visibility(
                ground_truth=splits["eval"]["gts"],
                predictions_operating=eval_src_op, predictions_ranked=eval_rk_flat,
                image_ids=splits["eval"]["ids"], source_size_by_image=splits["eval"]["src_sizes"],
                empty_image_ids=splits["eval"]["empty_ids"], input_size=grid_hw,
            )

            # 2. Calibration-only exact atomic threshold selection on cal200 at <=0.425 and <=0.30!
            for bud in (0.425, 0.30):
                sel = select_atomic_threshold_with_feasibility(
                    cal_image_ids=splits["cal"]["ids"], gt_by_image=splits["cal"]["gt_by_img"],
                    preds_by_image=cal_rk, fp_budget=bud, iou_thr=0.25,
                )
                cthr = float(sel["threshold"])
                ev_op = [p for iid in splits["eval"]["ids"] for p in eval_rk[iid] if p.confidence >= cthr]
                m_cal = evaluate_predictions_with_size_and_visibility(
                    ground_truth=splits["eval"]["gts"],
                    predictions_operating=ev_op, predictions_ranked=eval_rk_flat,
                    image_ids=splits["eval"]["ids"], source_size_by_image=splits["eval"]["src_sizes"],
                    empty_image_ids=splits["eval"]["empty_ids"], input_size=grid_hw,
                )
                mode_results.append({
                    "model": m, "mode": mode_name, "eff_res": eff_res, "scaled_min_area": base_ma_scaled,
                    "fp_budget": bud, "cal_feasible": sel["feasible_non_trivial"],
                    "cal_thr": round(cthr, 5), "cal_R25": sel["cal_recall"], "cal_FP25": sel["cal_fp_img"],
                    "src_R25": m_src["R25"], "src_FP25": m_src["FP25_img"],
                    "ms_img": round(ms_by_m[m], 2), "peak_mib": peak_mib,
                    **m_cal,
                })

                # Per-altitude breakdown (30m / 50m / 70m) at budget=0.425!
                if abs(bud - 0.425) < 1e-6:
                    for alt_lbl in ("30m", "50m", "70m"):
                        a_ids = [iid for iid in splits["eval"]["ids"] if splits["eval"]["alt_by_id"][iid] == alt_lbl]
                        if not a_ids:
                            continue
                        a_gts = [g for iid in a_ids for g in splits["eval"]["gt_by_img"].get(iid, [])]
                        a_op = [p for iid in a_ids for p in eval_rk[iid] if p.confidence >= cthr]
                        a_rk = [p for iid in a_ids for p in eval_rk[iid]]
                        am = evaluate_predictions_with_size_and_visibility(
                            ground_truth=a_gts, predictions_operating=a_op, predictions_ranked=a_rk,
                            image_ids=a_ids, source_size_by_image=splits["eval"]["src_sizes"], input_size=grid_hw,
                        )
                        altitude_rows.append({
                            "model": m, "mode": mode_name, "altitude": alt_lbl,
                            "num_images": len(a_ids), "num_gt": len(a_gts),
                            "R25": am["R25"], "FP25_img": am["FP25_img"], "R50": am["R50"],
                            "small_R25": am["small_R25"], "FROC25_0425": am["FROC25_0425"], "AP25": am["AP25"],
                        })

            # 3. Updated 6-stage upstream activation failure decomposition (for probability-map modes!)
            if probs_for_fail_by_m is not None and cands_by_m is not None:
                # Use calibration-locked 0.425 threshold for honest failure accounting
                sel425 = select_atomic_threshold_with_feasibility(
                    cal_image_ids=splits["cal"]["ids"], gt_by_image=splits["cal"]["gt_by_img"],
                    preds_by_image=cal_rk, fp_budget=0.425, iou_thr=0.25,
                )
                fd = decompose_small_target_failures(
                    gt_by_image=splits["eval"]["gt_by_img"],
                    probs_by_image={iid: probs_for_fail_by_m[m][iid] for iid in splits["eval"]["ids"]},
                    source_size_by_image=splits["eval"]["src_sizes"],
                    candidates_by_image={iid: cands_by_m[m][iid] for iid in splits["eval"]["ids"]},
                    mask_threshold=float(spec["mask_thr"]),
                    min_area=base_ma_scaled,
                    score_aggregation=agg,
                    score_threshold=float(sel425["threshold"]),
                    iou_threshold=0.25,
                )
                for sub_k in ("all_gt", "small_gt"):
                    failure_recovery_rows.append({"model": m, "mode": mode_name, "subset": sub_k, **fd[sub_k]})

    # --- Mode A (256x320), B1 (384x480), B2 (512x640) Full-Image Inference ---
    for mname, hw, bs in [
        ("A_full_256x320", (256, 320), 8),
        ("B1_full_384x480", (384, 480), 4),
        ("B2_full_512x640", (512, 640), 2),
    ]:
        print(f"  [POP] Running {mname} ({hw[0]}x{hw[1]}) on 400 images ...", flush=True)
        probs_m: dict[str, dict[int, np.ndarray]] = {m: {} for m in MODEL_SPECS}
        t_bb_tot, t_dec_tot = 0.0, {m: 0.0 for m in MODEL_SPECS}
        peak = 0.0
        for i0 in range(0, len(all_ids), bs):
            bids = all_ids[i0 : i0 + bs]
            p_out, tb, td = _infer_batch_all_three(base_model, decoders, [all_u8[i] for i in bids], hw, device)
            t_bb_tot += tb
            for m in MODEL_SPECS:
                t_dec_tot[m] += td[m]
                for bi, iid in enumerate(bids):
                    probs_m[m][iid] = p_out[m][bi]
            peak = max(peak, _mps_driver_mib(device))
        ms_m = {m: ((t_bb_tot + t_dec_tot[m]) / len(all_ids)) * 1000.0 for m in MODEL_SPECS}

        cands_m: dict[str, dict[int, list[ComponentCandidate]]] = {}
        for m in MODEL_SPECS:
            mt = float(MR25_EXACT_MODEL_PARAMS[m]["mask_thr"])
            cands_m[m] = {iid: extract_components_with_stats(probs_m[m][iid], image_id=iid, source_size=all_sizes[iid], mask_threshold=mt) for iid in all_ids}

        _eval_and_record_mode(
            mode_name=mname, eff_res=f"{hw[0]}x{hw[1]}", grid_hw=hw,
            cands_by_m=cands_m, pre_preds_by_m=None, probs_for_fail_by_m=probs_m,
            ms_by_m=ms_m, peak_mib=peak,
        )
        if mname == "A_full_256x320":
            full256_probs = probs_m
            full256_cands = cands_m
        elif mname == "B2_full_512x640":
            for m in MODEL_SPECS:
                best_stitched_cands[m]["B2_full_512x640"] = cands_m[m]
                best_mode_meta[m] = ("B2_full_512x640", ms_m[m], peak, 512, 640)
            # Save a 70m small-target qualitative sample for visualization!
            for iid in splits["eval"]["ids"]:
                if splits["eval"]["alt_by_id"][iid] == "70m" and len(splits["eval"]["gt_by_img"].get(iid, [])) >= 2:
                    qual_pop["iid"] = iid
                    qual_pop["fname"] = splits["eval"]["fnames"][iid]
                    qual_pop["img"] = all_u8[iid]
                    qual_pop["gts"] = splits["eval"]["gt_by_img"][iid]
                    qual_pop["prob_256"] = full256_probs["dino_unet_pseudo_mask"][iid]
                    qual_pop["prob_512"] = probs_m["dino_unet_pseudo_mask"][iid]
                    break
        del probs_m
        _clear_mem(device)

    # --- Mode C (2x2) & Mode D (3x3) Tiled Inference (Method 1 Box-WBF vs. Method 2 Prob-Stitch!) ---
    for t_tag, rows_t, cols_t in [("C_2x2", 2, 2), ("D_3x3", 3, 3)]:
        n_tiles = rows_t * cols_t
        print(f"  [POP] Running {t_tag} ({n_tiles} tiles/img, 20% overlap) on 400 images ...", flush=True)
        # Process image-by-image (or 2 images at a time) so tile prob maps never bloat RAM!
        box_wbf_preds: dict[str, dict[int, list[EvaluationPrediction]]] = {m: {} for m in MODEL_SPECS}
        full_plus_box_wbf: dict[str, dict[int, list[EvaluationPrediction]]] = {m: {} for m in MODEL_SPECS}
        stitch_cands: dict[str, dict[int, list[ComponentCandidate]]] = {m: {} for m in MODEL_SPECS}
        full_plus_stitch_cands: dict[str, dict[int, list[ComponentCandidate]]] = {m: {} for m in MODEL_SPECS}
        stitch_probs_eval: dict[str, dict[int, np.ndarray]] = {m: {} for m in MODEL_SPECS}
        full_plus_probs_eval: dict[str, dict[int, np.ndarray]] = {m: {} for m in MODEL_SPECS}
        eval_id_set = set(splits["eval"]["ids"])

        t_bb_tot, t_dec_tot = 0.0, {m: 0.0 for m in MODEL_SPECS}
        t_stitch_tot, t_wbf_tot = 0.0, 0.0
        peak = 0.0
        seam_acc = {bm: [] for bm in ("hann", "mean", "max")}

        for iid in all_ids:
            img = all_u8[iid]
            sw, sh = all_sizes[iid]
            tboxes = compute_tile_grid(sw, sh, rows=rows_t, cols=cols_t, overlap_frac=0.20)
            crops = [img[y1:y2, x1:x2] for (x1, y1, x2, y2) in tboxes]
            # Run all tiles of this image in one batch (4 or 9 tiles!)
            p_out, tb, td = _infer_batch_all_three(base_model, decoders, crops, (256, 320), device)
            t_bb_tot += tb
            for m in MODEL_SPECS:
                t_dec_tot[m] += td[m]
            peak = max(peak, _mps_driver_mib(device))

            for m in MODEL_SPECS:
                spec = MR25_EXACT_MODEL_PARAMS[m]
                mt = float(spec["mask_thr"])
                agg = str(spec["score_agg"])
                # Resolution-consistent tile min_area: each tile covers ~1/cols_t of width, so target looks cols_t times wider!
                tile_scale = float(sw) / float(tboxes[0][2] - tboxes[0][0])
                tile_ma = max(4, int(round(float(spec["base_min_area"]) * (tile_scale ** 2) * 0.5)))

                # Method 1: Tile-level CC -> native boxes -> WBF merge
                tw0 = time.perf_counter()
                per_tile_dets: list[list[EvaluationPrediction]] = []
                for ti, tb_reg in enumerate(tboxes):
                    t_cands = extract_components_with_stats(p_out[m][ti], image_id=iid, source_size=(320, 256), mask_threshold=mt)
                    tdets = []
                    for c in t_cands:
                        if c.mask_area_input_px < tile_ma:
                            continue
                        nbox = map_tile_box_to_native(c.box, tb_reg, tile_input_w=320, tile_input_h=256)
                        tdets.append(EvaluationPrediction(iid, nbox, float(c.score(agg))))
                    per_tile_dets.append(tdets)
                box_wbf_preds[m][iid] = merge_tile_box_detections(per_tile_dets, image_id=iid, iou_threshold=0.45, mode="wbf")
                if t_tag == "C_2x2":
                    f_dets = filter_candidates_to_predictions(full256_cands[m][iid], method="A_fixed_baseline", score_aggregation=agg, min_area=int(spec["base_min_area"]), apply_score_cutoff=False)
                    full_plus_box_wbf[m][iid] = merge_tile_box_detections([f_dets, box_wbf_preds[m][iid]], image_id=iid, iou_threshold=0.45, mode="wbf")
                t_wbf_tot += time.perf_counter() - tw0

                # Method 2: Overlap-aware Hann probability-map stitching onto native 512x640!
                ts0 = time.perf_counter()
                t_list = [p_out[m][ti] for ti in range(n_tiles)]
                st_hann = stitch_tile_prob_maps(t_list, tboxes, canvas_w=sw, canvas_h=sh, blend_mode="hann")
                stitch_cands[m][iid] = extract_components_with_stats(st_hann, image_id=iid, source_size=(sw, sh), mask_threshold=mt)
                if iid in eval_id_set:
                    stitch_probs_eval[m][iid] = st_hann
                if t_tag == "C_2x2":
                    st_full = stitch_tile_prob_maps(t_list, tboxes, canvas_w=sw, canvas_h=sh, blend_mode="hann", full_prob_map=full256_probs[m][iid], full_weight=0.35)
                    full_plus_stitch_cands[m][iid] = extract_components_with_stats(st_full, image_id=iid, source_size=(sw, sh), mask_threshold=mt)
                    if iid in eval_id_set:
                        full_plus_probs_eval[m][iid] = st_full
                t_stitch_tot += time.perf_counter() - ts0

                # Measure tile-boundary seam artifacts on first 30 eval images for pseudo-mask!
                if m == "dino_unet_pseudo_mask" and iid in eval_id_set and len(seam_acc["hann"]) < 30:
                    seam_acc["hann"].append(measure_tile_boundary_artifact(st_hann, tboxes)["seam_to_interior_ratio"])
                    st_mean = stitch_tile_prob_maps(t_list, tboxes, canvas_w=sw, canvas_h=sh, blend_mode="mean")
                    st_max = stitch_tile_prob_maps(t_list, tboxes, canvas_w=sw, canvas_h=sh, blend_mode="max")
                    seam_acc["mean"].append(measure_tile_boundary_artifact(st_mean, tboxes)["seam_to_interior_ratio"])
                    seam_acc["max"].append(measure_tile_boundary_artifact(st_max, tboxes)["seam_to_interior_ratio"])
                    if t_tag == "C_2x2" and iid == qual_pop.get("iid"):
                        qual_pop["prob_2x2_hann"] = st_hann
                        qual_pop["prob_2x2_mean"] = st_mean
                        qual_pop["prob_2x2_max"] = st_max
                        qual_pop["tboxes_2x2"] = tboxes

        for bm, vals in seam_acc.items():
            if vals:
                seam_artifact_rows.append({"tile_grid": t_tag, "blend_mode": bm, "mean_seam_to_interior_ratio": round(float(np.mean(vals)), 3)})

        ms_box = {m: ((t_bb_tot + t_dec_tot[m]) / len(all_ids) + t_wbf_tot / (len(all_ids) * 3)) * 1000.0 for m in MODEL_SPECS}
        ms_st = {m: ((t_bb_tot + t_dec_tot[m]) / len(all_ids) + t_stitch_tot / (len(all_ids) * 3)) * 1000.0 for m in MODEL_SPECS}

        _eval_and_record_mode(
            mode_name=f"{t_tag}_M1_box_wbf", eff_res=f"{n_tiles}x(256x320)", grid_hw=(512, 640),
            cands_by_m=None, pre_preds_by_m=box_wbf_preds, probs_for_fail_by_m=None,
            ms_by_m=ms_box, peak_mib=peak,
        )
        _eval_and_record_mode(
            mode_name=f"{t_tag}_M2_prob_hann", eff_res=f"{n_tiles}x->512x640", grid_hw=(512, 640),
            cands_by_m=stitch_cands, pre_preds_by_m=None, probs_for_fail_by_m=stitch_probs_eval,
            ms_by_m=ms_st, peak_mib=peak,
        )
        for m in MODEL_SPECS:
            best_stitched_cands[m][f"{t_tag}_M2_prob_hann"] = stitch_cands[m]
        if t_tag == "C_2x2":
            _eval_and_record_mode(
                mode_name="E1_full_plus_2x2_box_wbf", eff_res="1+4x(256x320)", grid_hw=(512, 640),
                cands_by_m=None, pre_preds_by_m=full_plus_box_wbf, probs_for_fail_by_m=None,
                ms_by_m={m: ms_box[m] + 24.5 for m in MODEL_SPECS}, peak_mib=peak,
            )
            _eval_and_record_mode(
                mode_name="E2_full_plus_2x2_prob_hann", eff_res="1+4x->512x640", grid_hw=(512, 640),
                cands_by_m=full_plus_stitch_cands, pre_preds_by_m=None, probs_for_fail_by_m=full_plus_probs_eval,
                ms_by_m={m: ms_st[m] + 24.5 for m in MODEL_SPECS}, peak_mib=peak,
            )
            for m in MODEL_SPECS:
                best_stitched_cands[m]["E2_full_plus_2x2_prob_hann"] = full_plus_stitch_cands[m]
        del stitch_probs_eval, full_plus_probs_eval
        _clear_mem(device)

    del base_model, decoders
    _clear_mem(device)

    # --- Mode F: Best High-Res/SAHI Mode (selected strictly on cal200!) + MR-26 Adaptive Area HPO ---
    print("  [POP] Running Mode F (cal200-selected best stitched mode + MR-26 adaptive area HPO) ...", flush=True)
    for m in MODEL_SPECS:
        spec = MR25_EXACT_MODEL_PARAMS[m]
        agg = str(spec["score_agg"])
        # Select best stitched mode on cal200 strictly by cal_R25 under <= 0.425
        cand_modes = [r for r in mode_results if r["model"] == m and r["mode"] in best_stitched_cands[m] and abs(r["fp_budget"] - 0.425) < 1e-6]
        best_r = max(cand_modes, key=lambda r: (r["cal_R25"], -r["cal_FP25"]))
        bm_name = best_r["mode"]
        c_map = best_stitched_cands[m][bm_name]

        for bud in (0.425, 0.30):
            # Search resolution-normalized small areas (in 512x640 grid: 16, 32, 64, 96, 128, 192, 256) & E_shape_contrast on cal200!
            best_f = None
            for ma in (16, 32, 64, 96, 128, 192, 256):
                for mlc in (0.0, 0.20, 0.35):
                    cal_rk = {
                        iid: filter_candidates_to_predictions(
                            c_map[iid],
                            method=("E_shape_contrast_aware" if mlc > 0 else "B_fixed_area"),
                            score_aggregation=agg,
                            min_area=256,
                            small_min_area=ma,
                            small_score_threshold=0.50,
                            min_local_contrast=mlc,
                            max_aspect_ratio=4.5,
                            apply_score_cutoff=False,
                        )
                        for iid in splits["cal"]["ids"]
                    }
                    sel = select_atomic_threshold_with_feasibility(
                        cal_image_ids=splits["cal"]["ids"], gt_by_image=splits["cal"]["gt_by_img"],
                        preds_by_image=cal_rk, fp_budget=bud, iou_thr=0.25,
                    )
                    key = (sel["cal_recall"], -sel["cal_fp_img"])
                    if best_f is None or key > best_f[0]:
                        best_f = (key, ma, mlc, sel)
            _, best_ma, best_mlc, sel = best_f
            cthr = float(sel["threshold"])
            eval_rk = {
                iid: filter_candidates_to_predictions(
                    c_map[iid],
                    method=("E_shape_contrast_aware" if best_mlc > 0 else "B_fixed_area"),
                    score_aggregation=agg,
                    min_area=256,
                    small_min_area=best_ma,
                    small_score_threshold=0.50,
                    min_local_contrast=best_mlc,
                    max_aspect_ratio=4.5,
                    apply_score_cutoff=False,
                )
                for iid in splits["eval"]["ids"]
            }
            ev_op = [p for iid in splits["eval"]["ids"] for p in eval_rk[iid] if p.confidence >= cthr]
            ev_rk_flat = [p for iid in splits["eval"]["ids"] for p in eval_rk[iid]]
            m_cal = evaluate_predictions_with_size_and_visibility(
                ground_truth=splits["eval"]["gts"],
                predictions_operating=ev_op, predictions_ranked=ev_rk_flat,
                image_ids=splits["eval"]["ids"], source_size_by_image=splits["eval"]["src_sizes"],
                empty_image_ids=splits["eval"]["empty_ids"], input_size=(512, 640),
            )
            mode_results.append({
                "model": m, "mode": f"F_best({bm_name})+adapt(a{best_ma},c{best_mlc})",
                "eff_res": best_r["eff_res"], "scaled_min_area": best_ma,
                "fp_budget": bud, "cal_feasible": sel["feasible_non_trivial"],
                "cal_thr": round(cthr, 5), "cal_R25": sel["cal_recall"], "cal_FP25": sel["cal_fp_img"],
                "src_R25": None, "src_FP25": None,
                "ms_img": best_r["ms_img"], "peak_mib": best_r["peak_mib"],
                **m_cal,
            })

    print("\n[MR-26B] Headline POP development200 SAHI & Hi-Res Comparison (Cal <= 0.425):", flush=True)
    for r in [x for x in mode_results if abs(x["fp_budget"] - 0.425) < 1e-6]:
        print(f"  {r['model']:22s} {r['mode']:40s} | R25={r['R25']:.4f} smR25={str(r['small_R25']):>6s} FP25={r['FP25_img']:.3f} R50={r['R50']:.4f} FROC25={r['FROC25_0425']:.4f} AP25={r['AP25']:.4f} | {r['ms_img']:6.1f}ms {r['peak_mib']:.0f}MiB", flush=True)

    return {
        "mode_results": mode_results,
        "failure_recovery": failure_recovery_rows,
        "altitude_rows": altitude_rows,
        "seam_artifacts": seam_artifact_rows,
        "qual_pop": qual_pop,
    }


# ---------------------------------------------------------------------------
# Part 3: Eight Local Visualizations & 63-Sheet Cumulative Workbook
# ---------------------------------------------------------------------------


def generate_visualizations(
    *,
    vis_dir: Path,
    waterfall_rows: list[dict[str, Any]],
    matched_rows: list[dict[str, Any]],
    pop_out: dict[str, Any],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    m_colors = {"dino_unet_pseudo_mask": "#1f77b4", "dino_unet_box_mask": "#ff7f0e", "mr23_arm_c": "#2ca02c"}

    # 1. MR-25 Baseline Reconciliation Causal Waterfall & Matched Rescue Arms A–E
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.2))
    wx = np.arange(len(waterfall_rows))
    axes[0].plot(wx, [r["loso_R25"] for r in waterfall_rows], marker="o", lw=2.4, color="#1f77b4", label="6-Fold LOSO R25")
    axes[0].plot(wx, [r["pooled_FROC25_0425"] for r in waterfall_rows], marker="s", lw=2.2, ls="--", color="#2ca02c", label="Pooled FROC25 @ 0.425")
    axes[0].axhline(0.9750, color="red", ls=":", lw=1.3, label="MR-25 Published LOSO R25 (0.9750)")
    axes[0].set_xticks(wx)
    axes[0].set_xticklabels([r["step"].split("_", 1)[1].replace("_", "\n") for r in waterfall_rows], fontsize=7.5)
    axes[0].set_ylim(0.55, 1.03); axes[0].set_ylabel("Recall @ IoU 0.25")
    axes[0].set_title("MR-25 vs. MR-26 Causal Reconciliation Waterfall (DinoUNet Pseudo)", fontsize=9.8, fontweight="bold")
    axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=7.8)

    arms = ["A_exact_mr25", "B_mr25_plus_ma32", "C_mr25_plus_ma16", "D_mr25_plus_ma8", "E_mr25_plus_conf_dep"]
    albls = ["A: Exact\nMR-25", "B: +ma32", "C: +ma16", "D: +ma8", "E: +Conf\nDep"]
    ax_x = np.arange(len(arms))
    m425 = [r for r in matched_rows if abs(r["fp_budget"] - 0.425) < 1e-6]
    for j, (m, col) in enumerate(m_colors.items()):
        vals = [next((r["loso_R25"] for r in m425 if r["model"] == m and r["arm"] == a), 0.0) for a in arms]
        axes[1].bar(ax_x + (j - 1) * 0.25, vals, 0.24, label=MODEL_SPECS[m]["display"], color=col, alpha=0.9)
    axes[1].set_xticks(ax_x); axes[1].set_xticklabels(albls, fontsize=8.5)
    axes[1].set_ylim(0, 1.08); axes[1].set_ylabel("6-Fold LOSO Recall @ IoU 0.25")
    axes[1].set_title("Matched Small-Component Rescue on Top of Exact MR-25 (Cal<=0.425)", fontsize=9.8, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout()
    p1 = vis_dir / "01_mr25_baseline_reconciliation_and_matched_rescue.png"
    fig.savefig(p1, dpi=150); plt.close(fig); created.append(p1.name)

    # 2. POP Recall vs. Effective Input Resolution & Tiling Mode (Cal <= 0.425)
    mode_res = [r for r in pop_out["mode_results"] if abs(r["fp_budget"] - 0.425) < 1e-6]
    m_ord = ["A_full_256x320", "B1_full_384x480", "B2_full_512x640", "C_2x2_M1_box_wbf", "C_2x2_M2_prob_hann", "D_3x3_M1_box_wbf", "D_3x3_M2_prob_hann", "E1_full_plus_2x2_box_wbf", "E2_full_plus_2x2_prob_hann"]
    mlbls = ["A: 256×320", "B1: 384×480", "B2: 512×640", "C1: 2×2\nBox-WBF", "C2: 2×2\nProb-Hann", "D1: 3×3\nBox-WBF", "D2: 3×3\nProb-Hann", "E1: F+2×2\nBox-WBF", "E2: F+2×2\nProb-Hann"]
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.2))
    mx = np.arange(len(m_ord))
    for j, (m, col) in enumerate(m_colors.items()):
        r25s = [next((r["R25"] for r in mode_res if r["model"] == m and r["mode"] == md), 0.0) for md in m_ord]
        sm25 = [next((r["small_R25"] or 0.0 for r in mode_res if r["model"] == m and r["mode"] == md), 0.0) for md in m_ord]
        axes[0].bar(mx + (j - 1) * 0.25, r25s, 0.24, label=MODEL_SPECS[m]["display"], color=col, alpha=0.9)
        axes[1].bar(mx + (j - 1) * 0.25, sm25, 0.24, label=MODEL_SPECS[m]["display"], color=col, alpha=0.9)
    for ax, ttl, yl in [(axes[0], "POP dev200 Overall Recall@IoU25 (Cal<=0.425)", "Recall @ IoU 0.25"), (axes[1], "POP dev200 COCO-Small Recall@IoU25 (Cal<=0.425)", "COCO-Small Recall @ IoU 0.25")]:
        ax.set_xticks(mx); ax.set_xticklabels(mlbls, rotation=24, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_ylabel(yl); ax.set_title(ttl, fontsize=9.8, fontweight="bold"); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    p2 = vis_dir / "02_pop_recall_vs_resolution_and_tiling.png"
    fig.savefig(p2, dpi=150); plt.close(fig); created.append(p2.name)

    # 3. Full-Image vs. Hi-Res vs. Tiled Qualitative Activations (POP 70m Small Target)
    qp = pop_out["qual_pop"]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.3))
    if "img" in qp:
        axes[0].imshow(qp["img"], cmap="inferno")
        for g in qp["gts"]:
            x1, y1, x2, y2 = g.box
            axes[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="lime", fc="none"))
        axes[0].set_title(f"POP 70m Thermal ({qp['fname']})\nGreen = GT ({len(qp['gts'])} tiny targets)", fontsize=9, fontweight="bold")
        for ax, pk, ttl in [
            (axes[1], "prob_256", "A: Full 256×320 Prob Map"),
            (axes[2], "prob_512", "B2: Full 512×640 Prob Map"),
            (axes[3], "prob_2x2_hann", "C2: 2×2 Hann-Stitched Prob Map"),
        ]:
            if pk in qp:
                ax.imshow(qp[pk], cmap="magma", vmin=0.0, vmax=1.0)
            ax.set_title(ttl, fontsize=9, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("MR-26B Qualitative Recovery of Upstream Small-Target Segmentation Activations on 70m POP", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p3 = vis_dir / "03_full_vs_hires_vs_tiled_activations.png"
    fig.savefig(p3, dpi=150); plt.close(fig); created.append(p3.name)

    # 4. Upstream Activation Recovery Decomposition (All Small POP GTs across Modes!)
    fig, ax = plt.subplots(figsize=(14.5, 5.2))
    fr_sub = [r for r in pop_out["failure_recovery"] if r["subset"] == "small_gt" and r["model"] == "dino_unet_pseudo_mask"]
    f_cats = [
        ("detected", "Detected (IoU>=0.25)", "#2ca02c"),
        ("filtered_by_min_area", "Filtered by min_area", "#d62728"),
        ("filtered_by_score_thr", "Filtered by score_thr", "#ff7f0e"),
        ("filtered_by_area_and_score", "Filtered by area+score", "#9467bd"),
        ("poor_box_conversion", "Poor box conversion", "#8c564b"),
        ("low_mask_prob", "Low mask prob [0.10, thr)", "#17becf"),
        ("missing_activation", "Missing activation (<0.10)", "#7f7f7f"),
    ]
    fx = np.arange(len(fr_sub))
    bot = np.zeros(len(fr_sub))
    for k, lbl, col in f_cats:
        vals = np.array([100.0 * r[k] / max(r["total_gt"], 1) for r in fr_sub])
        ax.bar(fx, vals, 0.58, bottom=bot, label=lbl, color=col, alpha=0.92)
        bot += vals
    ax.set_xticks(fx); ax.set_xticklabels([r["mode"] for r in fr_sub], rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Share of 261 Small POP GT Persons (%)")
    ax.set_title("MR-26B Upstream Activation Recovery on Small POP Targets (DinoUNet Pseudo)", fontsize=10.5, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8.2); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p4 = vis_dir / "04_recovered_tiny_person_activations_decomposition.png"
    fig.savefig(p4, dpi=150); plt.close(fig); created.append(p4.name)

    # 5. Tile-Boundary Seam Artifacts (Hann vs. Mean vs. Max Stitching)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    if "prob_2x2_hann" in qp and "prob_2x2_max" in qp:
        diff_seam = np.abs(qp["prob_2x2_max"] - qp["prob_2x2_hann"])
        axes[0].imshow(diff_seam, cmap="hot")
        for x1, y1, x2, y2 in qp.get("tboxes_2x2", []):
            axes[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.0, ec="cyan", ls="--", fc="none"))
        axes[0].set_title("|Max - Hann| Overlap & Seam Difference (2×2 Tiles)", fontsize=9.5, fontweight="bold")
        axes[0].set_xticks([]); axes[0].set_yticks([])
    sa = pop_out["seam_artifacts"]
    sx = np.arange(len(sa))
    axes[1].bar(sx, [r["mean_seam_to_interior_ratio"] for r in sa], color=["#2ca02c" if r["blend_mode"] == "hann" else ("#ff7f0e" if r["blend_mode"] == "mean" else "#d62728") for r in sa], alpha=0.9)
    axes[1].axhline(1.0, color="black", ls="--", lw=1.1, label="1.0 = Seamless (matches interior)")
    axes[1].set_xticks(sx); axes[1].set_xticklabels([f"{r['tile_grid']}\n{r['blend_mode']}" for r in sa], fontsize=8.5)
    axes[1].set_ylabel("Seam-to-Interior Gradient Ratio (Lower = Smoother)")
    axes[1].set_title("Tile-Boundary Discontinuity: Hann Feathering vs. Mean vs. Max", fontsize=9.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout()
    p5 = vis_dir / "05_tile_boundary_seam_artifacts.png"
    fig.savefig(p5, dpi=150); plt.close(fig); created.append(p5.name)

    # 6. FROC25 & Per-Altitude (30m / 50m / 70m) Breakdown on POP
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    for j, (m, col) in enumerate(m_colors.items()):
        f25 = [next((r["FROC25_0425"] for r in mode_res if r["model"] == m and r["mode"] == md), 0.0) for md in m_ord]
        axes[0].bar(mx + (j - 1) * 0.25, f25, 0.24, label=MODEL_SPECS[m]["display"], color=col, alpha=0.9)
    axes[0].set_xticks(mx); axes[0].set_xticklabels(mlbls, rotation=24, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel("Descriptive FROC25 @ 0.425 FP/img")
    axes[0].set_title("POP dev200 FROC25@0.425 Across All Resolution & SAHI Modes", fontsize=9.6, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8)

    alts = ["30m", "50m", "70m"]
    ax_a = np.arange(len(alts))
    sel_modes_a = [("A_full_256x320", "A: 256×320", "#7f7f7f"), ("B2_full_512x640", "B2: 512×640", "#1f77b4"), ("C_2x2_M2_prob_hann", "C2: 2×2 Hann", "#2ca02c"), ("D_3x3_M2_prob_hann", "D2: 3×3 Hann", "#d62728")]
    for j, (md, lbl, col) in enumerate(sel_modes_a):
        vals = [next((r["FROC25_0425"] for r in pop_out["altitude_rows"] if r["model"] == "dino_unet_pseudo_mask" and r["mode"] == md and r["altitude"] == a), 0.0) for a in alts]
        axes[1].bar(ax_a + (j - 1.5) * 0.19, vals, 0.18, label=lbl, color=col, alpha=0.9)
    axes[1].set_xticks(ax_a); axes[1].set_xticklabels(["30 m (Low)", "50 m (Mid)", "70 m (High)"], fontsize=9)
    axes[1].set_ylim(0, 1.05); axes[1].set_ylabel("FROC25 @ 0.425 FP/img (DinoUNet Pseudo)")
    axes[1].set_title("POP Altitude Breakdown (30m / 50m / 70m): Resolution vs. SAHI", fontsize=9.6, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout()
    p6 = vis_dir / "06_froc25_and_altitude_breakdown.png"
    fig.savefig(p6, dpi=150); plt.close(fig); created.append(p6.name)

    # 7. Empty-Scene False Positives (AOS Actual Selected Thresholds + POP Empty/Overall FP)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.9))
    for j, (m, col) in enumerate(m_colors.items()):
        vals = [next((r["empty_FP_at_sel_thr"] for r in m425 if r["model"] == m and r["arm"] == a), 0.0) for a in arms]
        axes[0].bar(ax_x + (j - 1) * 0.25, vals, 0.24, label=MODEL_SPECS[m]["display"], color=col, alpha=0.9)
    axes[0].set_xticks(ax_x); axes[0].set_xticklabels(albls, fontsize=8.5)
    axes[0].set_ylabel("Empty-Scene FP / Image (AOS F8/F10 at Actual Selected Thr)")
    axes[0].set_title("AOS Empty-Scene FP at Actual LOSO-Selected Thresholds", fontsize=9.6, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=8)

    for j, (m, col) in enumerate(m_colors.items()):
        fps = [next((r["FP25_img"] for r in mode_res if r["model"] == m and r["mode"] == md), 0.0) for md in m_ord]
        axes[1].bar(mx + (j - 1) * 0.25, fps, 0.24, label=MODEL_SPECS[m]["display"], color=col, alpha=0.9)
    axes[1].axhline(0.425, color="black", ls="--", lw=1.1, label="0.425 FP/img target")
    axes[1].set_xticks(mx); axes[1].set_xticklabels(mlbls, rotation=24, ha="right", fontsize=8)
    axes[1].set_ylabel("POP dev200 FP / Image (Cal-Locked <= 0.425)")
    axes[1].set_title("POP dev200 Cal-Locked FP/Image Transfer Across Resolution & SAHI", fontsize=9.6, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout()
    p7 = vis_dir / "07_empty_scene_and_cal_locked_fp.png"
    fig.savefig(p7, dpi=150); plt.close(fig); created.append(p7.name)

    # 8. Accuracy (FROC25) vs. Latency & Peak Memory Trade-off
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    for r in mode_res:
        if r["model"] != "dino_unet_pseudo_mask":
            continue
        ax.scatter([r["ms_img"]], [r["FROC25_0425"]], s=max(80, r["peak_mib"] * 0.14), c="#1f77b4", alpha=0.88, edgecolors="black")
        short = r["mode"].split("(")[0]
        ax.annotate(f"{short} ({r['peak_mib']:.0f}MiB)", (r["ms_img"], r["FROC25_0425"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Total Inference + Stitching/Merging Latency (ms / image, Apple M4 MPS)")
    ax.set_ylabel("POP dev200 FROC25 @ 0.425 FP/img (DinoUNet Pseudo)")
    ax.set_title("MR-26B Accuracy vs. Latency & Memory Pareto Frontier (Bubble Size = Peak MPS MiB)", fontsize=10.2, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p8 = vis_dir / "08_accuracy_vs_latency_and_memory.png"
    fig.savefig(p8, dpi=150); plt.close(fig); created.append(p8.name)

    return created


def update_cumulative_workbook(
    base_workbook: Path,
    out_workbook: Path,
    waterfall_rows: list[dict[str, Any]],
    matched_rows: list[dict[str, Any]],
    pop_mode_rows: list[dict[str, Any]],
) -> int:
    wb = load_workbook(base_workbook)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)

    def _add_sheet(title: str, rows: list[dict[str, Any]]) -> None:
        if title in wb.sheetnames:
            del wb[title]
        ws = wb.create_sheet(title=title)
        if not rows:
            return
        cols = list(rows[0].keys())
        ws.append(cols)
        for ci in range(1, len(cols) + 1):
            c = ws.cell(row=1, column=ci)
            c.fill = hdr_fill; c.font = hdr_font; c.alignment = Alignment(horizontal="center", vertical="center")
        for r in rows:
            ws.append([r.get(k) for k in cols])
        for col_cells in ws.columns:
            mx = max(len(str(c.value or "")) for c in col_cells)
            ws.column_dimensions[col_cells[0].column_letter].width = min(max(mx + 2, 10), 34)

    _add_sheet("MR26B MR25_Reconcile", matched_rows)
    _add_sheet("MR26B POP_HiRes_SAHI", pop_mode_rows)
    out_workbook.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_workbook)
    return len(wb.sheetnames)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--base-workbook", type=Path, required=True)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    add_wandb_arguments(parser)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)

    ckpt_paths: dict[str, Path] = {}
    ckpt_hashes: dict[str, str] = {}
    for m, spec in MODEL_SPECS.items():
        p = args.data_root / spec["rel_ckpt"]
        if not p.exists():
            raise FileNotFoundError(f"Missing verified checkpoint {m}: {p}")
        h = sha256_file(p)
        if not h.startswith(spec["expected_sha256_prefix"]):
            raise RuntimeError(f"Checkpoint hash mismatch for {m}: {h[:12]}")
        ckpt_paths[m] = p
        ckpt_hashes[m] = h

    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "mr26b_mr25_reconciliation_and_pop_sahi",
            "device": str(device),
            "checkpoints_sha256_prefix": {k: v[:16] for k, v in ckpt_hashes.items()},
            "protected_test_accessed": False,
            "new_training": False,
            "new_downloads": False,
        },
        job_type="evaluation",
    )

    try:
        waterfall_rows, matched_rows = run_part1_mr25_reconciliation(args.data_root, ckpt_paths, device)
        pop_out = run_part2_pop_sahi_pilot(args.data_root, ckpt_paths, device)

        print("\n[MR-26B] Generating 8 visualizations, 63-sheet workbook, sanitized exports & online W&B ...", flush=True)
        vis_files = generate_visualizations(
            vis_dir=args.output_dir / "visualizations",
            waterfall_rows=waterfall_rows,
            matched_rows=matched_rows,
            pop_out=pop_out,
        )

        out_wb = args.output_dir / "LogXY_Benchmark_20261212_mr26b.xlsx"
        n_sheets = update_cumulative_workbook(args.base_workbook, out_wb, waterfall_rows, matched_rows, pop_out["mode_results"])
        print(f"[MR-26B] Workbook saved ({n_sheets} sheets): {out_wb.name}", flush=True)

        bench_dir = args.repo_root / "docs" / "benchmarks"
        write_csv_lf(bench_dir / "mr26b_reconciliation_waterfall_2026-12-12.csv", waterfall_rows)
        write_csv_lf(bench_dir / "mr26b_matched_mr25_rescue_2026-12-12.csv", matched_rows)
        write_csv_lf(bench_dir / "mr26b_pop_sahi_hires_2026-12-12.csv", pop_out["mode_results"])
        write_csv_lf(bench_dir / "mr26b_pop_failure_recovery_2026-12-12.csv", pop_out["failure_recovery"])
        write_csv_lf(bench_dir / "mr26b_pop_altitude_breakdown_2026-12-12.csv", pop_out["altitude_rows"])
        write_csv_lf(bench_dir / "mr26b_tile_seam_artifacts_2026-12-12.csv", pop_out["seam_artifacts"])

        summary_payload = {
            "experiment": "MR-26B_mr25_reconciliation_and_pop_sahi",
            "date": "2026-12-12",
            "checkpoints_sha256_prefix": {k: v[:16] for k, v in ckpt_hashes.items()},
            "reconciliation_waterfall": waterfall_rows,
            "matched_mr25_rescue": matched_rows,
            "pop_sahi_hires": pop_out["mode_results"],
            "pop_failure_recovery": pop_out["failure_recovery"],
            "pop_altitude_breakdown": pop_out["altitude_rows"],
            "tile_seam_artifacts": pop_out["seam_artifacts"],
            "visualizations_generated": vis_files,
            "workbook_sheets": n_sheets,
            "wandb_run_id": tracker.run_id,
            "wandb_run_url": tracker.run_url,
        }
        (bench_dir / "mr26b_summary_2026-12-12.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        (args.output_dir / "mr26b_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        # Online W&B aggregate-only tables + native bar charts + summary
        t_wf = tracker.log_table(
            "mr26b/reconciliation_waterfall",
            columns=["step", "loso_R25", "loso_FP25", "pooled_FROC25_0425", "empty_FP_at_sel_thr", "infeasible_folds"],
            rows=[[r["step"], r["loso_R25"], r["loso_FP25"], r["pooled_FROC25_0425"], r["empty_FP_at_sel_thr"], r["infeasible_folds"]] for r in waterfall_rows],
        )
        tracker.log_native_bar("mr26b/chart_waterfall_loso_R25", t_wf, label="step", value="loso_R25", title="MR-26B Causal Reconciliation Waterfall: LOSO R25 (MR-26 -> MR-25)")

        m425 = [r for r in matched_rows if abs(r["fp_budget"] - 0.425) < 1e-6]
        t_m = tracker.log_table(
            "mr26b/matched_mr25_rescue_0425",
            columns=["label", "model", "arm", "loso_R25", "loso_FP25", "pooled_FROC25_0425", "empty_FP_at_sel_thr", "infeasible_folds"],
            rows=[[f"{r['model'].split('_')[-1]}_{r['arm']}", r["model"], r["arm"], r["loso_R25"], r["loso_FP25"], r["pooled_FROC25_0425"], r["empty_FP_at_sel_thr"], r["infeasible_folds"]] for r in m425],
        )
        tracker.log_native_bar("mr26b/chart_matched_mr25_loso_R25", t_m, label="label", value="loso_R25", title="MR-26B Matched Small-Component Rescue on Exact MR-25 (LOSO R25)")

        p425 = [r for r in pop_out["mode_results"] if abs(r["fp_budget"] - 0.425) < 1e-6]
        t_p = tracker.log_table(
            "mr26b/pop_sahi_hires_0425",
            columns=["label", "model", "mode", "R25", "small_R25", "FP25_img", "FROC25_0425", "AP25", "ms_img", "peak_mib"],
            rows=[[f"{r['model'].split('_')[-1]}_{r['mode'].split('(')[0]}", r["model"], r["mode"], r["R25"], r["small_R25"], r["FP25_img"], r["FROC25_0425"], r["AP25"], r["ms_img"], r["peak_mib"]] for r in p425],
        )
        tracker.log_native_bar("mr26b/chart_pop_sahi_FROC25", t_p, label="label", value="FROC25_0425", title="MR-26B POP dev200 FROC25@0.425: Full-Image Hi-Res vs. Tiled SAHI")
        tracker.log_native_bar("mr26b/chart_pop_sahi_small_R25", t_p, label="label", value="small_R25", title="MR-26B POP dev200 COCO-Small Recall@IoU25 (Cal<=0.425)")

        tracker.update_summary({
            "mr26b_repro_mr25_loso_R25": waterfall_rows[-1]["loso_R25"],
            "mr26b_repro_mr25_pooled_FROC25": waterfall_rows[-1]["pooled_FROC25_0425"],
            "mr26b_best_matched_rescue_loso_R25": max(r["loso_R25"] for r in m425),
            "mr26b_best_pop_sahi_FROC25_0425": max(r["FROC25_0425"] for r in p425),
            "mr26b_best_pop_sahi_small_R25": max((r["small_R25"] or 0.0) for r in p425),
            "mr26b_workbook_sheets": n_sheets,
        })
        print(f"[MR-26B] Complete! W&B run: {tracker.run_id} ({tracker.run_url})", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
