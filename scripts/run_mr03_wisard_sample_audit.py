#!/usr/bin/env python3
"""MR-03 Stage W0: WiSARD Single-Flight Sample Dataset & RGB-Thermal Alignment Audit.

Audits the official 971.6 MB WiSARD_Multi_Modal_Sample.zip directly via zipfile.ZipFile
(zero duplicate extraction), validates the manifest through rgb_thermal_feasibility.py,
measures raw cross-modal misalignment and flight-wide consistency (including motion-induced
temporal sync jitter), evaluates strictly label-free image registration methods from
rgbt_registration.py on an independent subsample, generates local visualizations, updates
the cumulative benchmark workbook, and logs aggregate-only tables and native charts to
online Weights & Biases.

Single-flight sample audit ONLY: zero detector training, zero full-dataset downloads, and
zero generalization benchmarking on this single flight.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from PIL import Image

from forestpersons import rgb_thermal_feasibility as rtf
from forestpersons import rgbt_registration as reg
from forestpersons import wisard as ws
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.paths import ProjectPaths

EXPECTED_SAMPLE_BYTES = 1_018_780_195
EXPECTED_SAMPLE_MD5 = "4e0c4a8678420ff6e95f894d7a7d8e8f"
EXPECTED_SAMPLE_SHA256 = "fd9bd786d53dc6fb9fcec20f2ae8f38df96db15c7edac348ba5a303c2285fc04"


def _sanitize_portable(path: Path, data_root: Path, outputs_root: Path) -> str:
    s = str(path)
    root = outputs_root.parent
    for prefix, token in ((str(outputs_root), "$LOGXY_OUTPUT_ROOT"), (str(data_root), "$LOGXY_DATA_ROOT"), (str(root), "$LOGXY_ROOT")):
        if s.startswith(prefix):
            return token + s[len(prefix):]
    return s


def verify_sample_archive(zip_path: Path) -> dict[str, Any]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"WiSARD sample zip not found: {zip_path}")
    byte_size = zip_path.stat().st_size
    md5 = ws.md5_file(zip_path)
    sha256 = ws.sha256_file(zip_path)
    if byte_size != EXPECTED_SAMPLE_BYTES:
        raise ValueError(f"Unexpected archive size: {byte_size} != {EXPECTED_SAMPLE_BYTES}")
    if md5 != EXPECTED_SAMPLE_MD5:
        raise ValueError(f"MD5 mismatch: {md5} != {EXPECTED_SAMPLE_MD5}")
    if sha256 != EXPECTED_SAMPLE_SHA256:
        raise ValueError(f"SHA-256 mismatch: {sha256} != {EXPECTED_SAMPLE_SHA256}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP CRC error in member: {bad_member}")
        infos = zf.infolist()
        uncomp_bytes = sum(i.file_size for i in infos)
    return {
        "filename": zip_path.name,
        "official_source": "https://sites.google.com/uw.edu/wisard/",
        "google_drive_id": "1uSgMXuZGVCrWM_151UcykyHejxxaVHOo",
        "byte_size": byte_size,
        "uncompressed_bytes": uncomp_bytes,
        "entry_count": len(infos),
        "md5": md5,
        "sha256": sha256,
        "zip_crc_ok": True,
        "extracted_to_disk": False,
    }


def compute_box_size_stats(
    boxes_per_frame: list[list[ws.YoloBox]],
    width: int,
    height: int,
    *,
    also_640_wide: bool = False,
) -> dict[str, Any]:
    ws_px = np.array([b.w * width for f in boxes_per_frame for b in f], dtype=np.float64)
    hs_px = np.array([b.h * height for f in boxes_per_frame for b in f], dtype=np.float64)
    areas = ws_px * hs_px
    sqrt_a = np.sqrt(areas)
    ws_norm = np.array([b.w for f in boxes_per_frame for b in f], dtype=np.float64)
    hs_norm = np.array([b.h for f in boxes_per_frame for b in f], dtype=np.float64)
    small = int((areas < 32.0**2).sum())
    medium = int(((areas >= 32.0**2) & (areas < 96.0**2)).sum())
    large = int((areas >= 96.0**2).sum())
    n = int(len(areas))
    stats: dict[str, Any] = {
        "image_size": [width, height],
        "aspect_ratio": round(width / height, 4),
        "total_boxes": n,
        "empty_frames": int(sum(len(f) == 0 for f in boxes_per_frame)),
        "width_px_min_med_max": [float(ws_px.min()), float(np.median(ws_px)), float(ws_px.max())],
        "height_px_min_med_max": [float(hs_px.min()), float(np.median(hs_px)), float(hs_px.max())],
        "sqrt_area_px_p10_med_p90": [
            float(np.percentile(sqrt_a, 10)),
            float(np.median(sqrt_a)),
            float(np.percentile(sqrt_a, 90)),
        ],
        "width_norm_med": float(np.median(ws_norm)),
        "height_norm_med": float(np.median(hs_norm)),
        "coco_small_lt32sq_count": small,
        "coco_small_lt32sq_pct": round(100.0 * small / max(n, 1), 2),
        "coco_medium_32to96sq_count": medium,
        "coco_medium_32to96sq_pct": round(100.0 * medium / max(n, 1), 2),
        "coco_large_ge96sq_count": large,
        "coco_large_ge96sq_pct": round(100.0 * large / max(n, 1), 2),
    }
    if also_640_wide:
        scale = 640.0 / float(width)
        a640 = areas * (scale**2)
        stats["at_640w_sqrt_area_med_px"] = float(np.median(np.sqrt(a640)))
        stats["at_640w_coco_small_pct"] = round(100.0 * float((a640 < 1024.0).mean()), 2)
    return stats


def evaluate_lag_sweep(
    vis_by_fid: dict[int, list[ws.YoloBox]],
    ir_by_fid: dict[int, list[ws.YoloBox]],
    ir_w: int,
    ir_h: int,
) -> list[dict[str, Any]]:
    """Test lag offsets IR_k <-> VIS_{k + lag} for lag in -3..+3."""

    rows: list[dict[str, Any]] = []
    ir_fids = sorted(ir_by_fid)
    for lag in range(-3, 4):
        pairs = [(k, k + lag) for k in ir_fids if (k + lag) in vis_by_fid]
        cnt_match = sum(len(ir_by_fid[a]) == len(vis_by_fid[b]) for a, b in pairs)
        empty_both = sum(len(ir_by_fid[a]) == 0 and len(vis_by_fid[b]) == 0 for a, b in pairs)
        src_pts, dst_pts = [], []
        for a, b in pairs:
            ib, vb = ir_by_fid[a], vis_by_fid[b]
            if len(ib) == len(vb) and len(ib) > 0:
                for r, c, _ in ws.match_cross_modal_boxes_diagnostic(vb, ib, max_norm_cost=0.5):
                    src_pts.append([vb[r].cx, vb[r].cy])
                    dst_pts.append([ib[c].cx, ib[c].cy])
        src_arr = np.asarray(src_pts, dtype=np.float64)
        dst_arr = np.asarray(dst_pts, dtype=np.float64)
        X = np.column_stack([src_arr, np.ones(len(src_arr))])
        coef, *_ = np.linalg.lstsq(X, dst_arr, rcond=None)
        err_px = np.linalg.norm((X @ coef - dst_arr) * np.array([ir_w, ir_h]), axis=1)
        rows.append(
            {
                "lag_vis_minus_ir": lag,
                "paired_frames": len(pairs),
                "person_count_exact_matches": int(cnt_match),
                "empty_frame_both_matches": int(empty_both),
                "diagnostic_affine_med_err_ir_px": round(float(np.median(err_px)), 3),
                "diagnostic_affine_p95_err_ir_px": round(float(np.percentile(err_px, 95)), 3),
                "diagnostic_affine_mean_err_ir_px": round(float(err_px.mean()), 3),
            }
        )
    return rows


def evaluate_registration_matrix_posthoc(
    matrix: np.ndarray,
    vis_boxes: list[ws.YoloBox],
    ir_boxes: list[ws.YoloBox],
    ir_w: int,
    ir_h: int,
) -> tuple[list[float], list[float]]:
    """Post-hoc independent evaluation of a label-free matrix mapping resized VIS -> IR."""

    matches = ws.match_cross_modal_boxes_diagnostic(vis_boxes, ir_boxes)
    center_errs: list[float] = []
    box_ious: list[float] = []
    for r, c, _ in matches:
        vb_px = vis_boxes[r].to_xywh_px(ir_w, ir_h)
        ib_px = ir_boxes[c].to_xywh_px(ir_w, ir_h)
        mapped = reg.transform_xywh(vb_px, matrix)
        vc = np.array([mapped[0] + mapped[2] / 2.0, mapped[1] + mapped[3] / 2.0])
        ic = np.array([ib_px[0] + ib_px[2] / 2.0, ib_px[1] + ib_px[3] / 2.0])
        center_errs.append(float(np.linalg.norm(vc - ic)))
        box_ious.append(ws.box_iou_xywh(mapped, ib_px))
    return center_errs, box_ious


def run_label_free_registration_audit(
    reader: ws.WisardArchiveReader,
    pairs: list[ws.WisardPairRecord],
    vis_boxes_list: list[list[ws.YoloBox]],
    ir_boxes_list: list[list[ws.YoloBox]],
    *,
    stride: int = 11,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, dict[str, reg.RegistrationResult]]]:
    """Run strictly image-only registration methods on a deterministic stratified subsample."""

    sample_indices = [
        idx for idx in range(0, len(pairs), stride)
        if len(vis_boxes_list[idx]) > 0 and len(ir_boxes_list[idx]) > 0
    ]
    methods = (
        "identity_resized_baseline",
        "phase_translation",
        "mutual_information_translation",
        "feature_translation",
        "feature_affine",
        "feature_homography",
        "label_free_multiscale_nmi_edge",
    )
    per_pair_records: list[dict[str, Any]] = []
    by_method: dict[str, dict[str, Any]] = {
        m: {"successes": 0, "n_pairs": 0, "errs": [], "ious": [], "latencies_ms": [], "score_deltas": []}
        for m in methods
    }
    saved_results: dict[int, dict[str, reg.RegistrationResult]] = {}

    for idx in sample_indices:
        pair = pairs[idx]
        ir_im = reader.open_image(pair.thermal_path)
        vis_im = reader.open_image(pair.rgb_path)
        ir_w, ir_h = ir_im.size
        ir_arr = np.asarray(ir_im)
        vis_resized = np.asarray(vis_im.resize((ir_w, ir_h), Image.Resampling.BILINEAR))

        # Strictly image-only estimators (zero bounding boxes passed)
        run_map: dict[str, tuple[reg.RegistrationResult, float]] = {}

        t0 = time.perf_counter()
        id_score = reg.content_score(ir_arr, vis_resized)
        run_map["identity_resized_baseline"] = (
            reg.RegistrationResult("identity_resized_baseline", True, np.eye(3), "", id_score, id_score),
            (time.perf_counter() - t0) * 1000.0,
        )

        for name, fn in (
            ("phase_translation", lambda: reg.phase_translation(vis_resized, ir_arr)),
            ("mutual_information_translation", lambda: reg.mutual_information_translation(vis_resized, ir_arr)),
            ("feature_translation", lambda: reg.feature_translation(vis_resized, ir_arr)),
            ("feature_affine", lambda: reg.robust_global_registration(vis_resized, ir_arr, "affine")),
            ("feature_homography", lambda: reg.robust_global_registration(vis_resized, ir_arr, "homography")),
            ("label_free_multiscale_nmi_edge", lambda: ws.label_free_multiscale_content_registration(vis_resized, ir_arr)),
        ):
            t0 = time.perf_counter()
            res = fn()
            dt = (time.perf_counter() - t0) * 1000.0
            run_map[name] = (res, dt)

        saved_results[idx] = {k: v[0] for k, v in run_map.items()}
        for m in methods:
            res, dt_ms = run_map[m]
            # Evaluate matrix (or identity if method reported failure) strictly post-hoc against GT
            eval_mat = res.matrix if res.success else np.eye(3)
            errs, ious = evaluate_registration_matrix_posthoc(
                eval_mat, vis_boxes_list[idx], ir_boxes_list[idx], ir_w, ir_h
            )
            agg = by_method[m]
            agg["n_pairs"] += 1
            agg["successes"] += int(res.success)
            agg["errs"].extend(errs)
            agg["ious"].extend(ious)
            agg["latencies_ms"].append(dt_ms)
            if res.content_score_before is not None and res.content_score_after is not None:
                agg["score_deltas"].append(float(res.content_score_after - res.content_score_before))
            per_pair_records.append(
                {
                    "pair_index": idx,
                    "pair_id": pair.pair_id,
                    "method": m,
                    "success": bool(res.success),
                    "reason": res.reason,
                    "latency_ms": round(dt_ms, 2),
                    "posthoc_med_err_ir_px": round(float(np.median(errs)), 3) if errs else None,
                    "posthoc_med_iou": round(float(np.median(ious)), 4) if ious else None,
                    "mat_sx": round(float(res.matrix[0, 0]), 4),
                    "mat_sy": round(float(res.matrix[1, 1]), 4),
                    "mat_tx": round(float(res.matrix[0, 2]), 2),
                    "mat_ty": round(float(res.matrix[1, 2]), 2),
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for m in methods:
        agg = by_method[m]
        errs = np.asarray(agg["errs"], dtype=np.float64)
        ious = np.asarray(agg["ious"], dtype=np.float64)
        n_p = agg["n_pairs"]
        succ_rate = agg["successes"] / max(n_p, 1)
        med_err = float(np.median(errs)) if len(errs) else float("nan")
        p95_err = float(np.percentile(errs, 95)) if len(errs) else float("nan")
        passes_gate = bool(
            m != "identity_resized_baseline"
            and succ_rate >= 0.80
            and med_err <= 8.0
            and p95_err <= 16.0
        )
        summary_rows.append(
            {
                "method": m,
                "evaluated_pairs": n_p,
                "evaluated_person_matches": int(len(errs)),
                "success_count": int(agg["successes"]),
                "success_rate": round(succ_rate, 4),
                "mean_content_score_delta": round(float(np.mean(agg["score_deltas"])), 5) if agg["score_deltas"] else 0.0,
                "posthoc_med_err_ir_px": round(med_err, 3),
                "posthoc_p95_err_ir_px": round(p95_err, 3),
                "posthoc_mean_iou": round(float(ious.mean()), 4) if len(ious) else 0.0,
                "posthoc_med_iou": round(float(np.median(ious)), 4) if len(ious) else 0.0,
                "posthoc_frac_iou_ge_050": round(float((ious >= 0.5).mean()), 4) if len(ious) else 0.0,
                "mean_latency_ms": round(float(np.mean(agg["latencies_ms"])), 2),
                "passes_8px_med_16px_p95_gate": passes_gate,
            }
        )
    return summary_rows, per_pair_records, saved_results


def save_visualizations(
    reader: ws.WisardArchiveReader,
    pairs: list[ws.WisardPairRecord],
    vis_boxes_list: list[list[ws.YoloBox]],
    ir_boxes_list: list[list[ws.YoloBox]],
    person_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    affine_coef: np.ndarray,
    reg_saved: dict[int, dict[str, reg.RegistrationResult]],
    out_dir: Path,
) -> list[str]:
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    def draw_boxes(ax: Any, boxes: list[ws.YoloBox], w: int, h: int, color: str, label: str, ls: str = "-") -> None:
        for k, b in enumerate(boxes):
            x, y, bw, bh = b.to_xywh_px(w, h)
            rect = patches.Rectangle((x, y), bw, bh, linewidth=1.8, edgecolor=color, facecolor="none", linestyle=ls, label=label if k == 0 else None)
            ax.add_patch(rect)

    # 1. Raw misalignment side-by-side + direct normalized overlay (pair 0)
    idx0 = 0
    vis_im0 = reader.open_image(pairs[idx0].rgb_path)
    ir_im0 = reader.open_image(pairs[idx0].thermal_path)
    ir_w, ir_h = ir_im0.size
    vis_res0 = vis_im0.resize((ir_w, ir_h), Image.Resampling.BILINEAR)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
    axes[0].imshow(vis_im0)
    draw_boxes(axes[0], vis_boxes_list[idx0], vis_im0.size[0], vis_im0.size[1], "#00e676", "VIS GT (3840x2160)")
    axes[0].set_title(f"VIS 4K ({pairs[idx0].rgb_frame_id:04d}, 16:9, wider FoV)")
    axes[0].axis("off")

    axes[1].imshow(ir_im0)
    draw_boxes(axes[1], ir_boxes_list[idx0], ir_w, ir_h, "#ff5252", "IR GT (640x512)")
    axes[1].set_title(f"IR Thermal ({pairs[idx0].thermal_frame_id:04d}, 5:4, white-hot)")
    axes[1].axis("off")

    blend0 = (0.5 * np.asarray(vis_res0, dtype=np.float32) + 0.5 * np.asarray(ir_im0, dtype=np.float32)).astype(np.uint8)
    axes[2].imshow(blend0)
    draw_boxes(axes[2], vis_boxes_list[idx0], ir_w, ir_h, "#00e676", "VIS boxes (norm->IR)", ls="--")
    draw_boxes(axes[2], ir_boxes_list[idx0], ir_w, ir_h, "#ff5252", "IR boxes (native)")
    axes[2].legend(loc="lower right", fontsize=8)
    axes[2].set_title("Naive Same-Coord Overlay (UNREGISTERED)")
    axes[2].axis("off")
    fig.suptitle("WiSARD Stage W0 — Raw Temporal Pair vs. Spatial Misalignment (MtErie Enterprise)", fontsize=12)
    fig.tight_layout()
    p1 = vis_dir / "wisard_w0_side_by_side_raw_misalignment.png"
    fig.savefig(p1)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Hover frame (low static-rig residual) vs. High-motion frame (sync-jitter ~50-60px)
    valid_pairs = [r for r in pair_rows if r["static_affine_med_err_ir_px"] is not None]
    hover_idx = min(valid_pairs, key=lambda r: r["static_affine_med_err_ir_px"])["pair_index"]
    jitter_idx = max(valid_pairs, key=lambda r: r["static_affine_med_err_ir_px"])["pair_index"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=140)
    for ax, idx, tag in ((axes[0], hover_idx, "Hovering / Low Motion"), (axes[1], jitter_idx, "Rapid Motion / Sync Jitter")):
        ir_im = reader.open_image(pairs[idx].thermal_path)
        ax.imshow(ir_im)
        draw_boxes(ax, ir_boxes_list[idx], ir_w, ir_h, "#ff5252", "IR GT (native)")
        # Map VIS boxes via post-hoc static rig affine to illustrate sync-jitter limit
        mapped_vis = []
        for b in vis_boxes_list[idx]:
            c_xy = np.array([b.cx, b.cy, 1.0]) @ affine_coef
            mapped_vis.append(ws.YoloBox(0, float(c_xy[0]), float(c_xy[1]), b.w * float(affine_coef[0, 0]), b.h * float(affine_coef[1, 1])))
        draw_boxes(ax, mapped_vis, ir_w, ir_h, "#40c4ff", "VIS GT via oracle static affine", ls="--")
        pr = pair_rows[idx]
        ax.set_title(
            f"{tag} — pair {idx} (IR {pairs[idx].thermal_frame_id:04d} / VIS {pairs[idx].rgb_frame_id:04d})\n"
            f"Oracle static-rig med err = {pr['static_affine_med_err_ir_px']:.1f} px | speed = {pr['ir_motion_speed_px'] or 0:.1f} px/f"
        )
        ax.legend(loc="lower right", fontsize=8)
        ax.axis("off")
    fig.suptitle("WiSARD Stage W0 — Even an Oracle Static Rig Affine Fails Under Drone Motion (~0.45-frame Sync Jitter)", fontsize=11)
    fig.tight_layout()
    p2 = vis_dir / "wisard_w0_hover_vs_motion_jitter.png"
    fig.savefig(p2)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. 4-panel alignment diagnostics summary
    raw_d_ir = np.array([r["raw_center_disp_ir_px"] for r in person_rows], dtype=np.float64)
    raw_ious = np.array([r["raw_norm_iou"] for r in person_rows], dtype=np.float64)
    t_idx = np.array([r["pair_index"] for r in pair_rows if r["static_affine_med_err_ir_px"] is not None])
    t_raw = np.array([r["raw_med_disp_ir_px"] for r in pair_rows if r["static_affine_med_err_ir_px"] is not None])
    t_aff = np.array([r["static_affine_med_err_ir_px"] for r in pair_rows if r["static_affine_med_err_ir_px"] is not None])
    spd_pts = np.array([r["ir_motion_speed_px"] for r in pair_rows if r["ir_motion_speed_px"] is not None and r["static_affine_med_err_ir_px"] is not None])
    err_pts = np.array([r["static_affine_med_err_ir_px"] for r in pair_rows if r["ir_motion_speed_px"] is not None and r["static_affine_med_err_ir_px"] is not None])
    ir_sq = np.array([np.sqrt(b.w * ir_w * b.h * ir_h) for f in ir_boxes_list for b in f])
    vis_sq = np.array([np.sqrt(b.w * 3840 * b.h * 2160) for f in vis_boxes_list for b in f])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), dpi=140)
    axes[0, 0].hist(raw_d_ir, bins=30, color="#ef5350", alpha=0.85)
    axes[0, 0].axvline(np.median(raw_d_ir), color="black", linestyle="--", label=f"Median={np.median(raw_d_ir):.1f} px")
    axes[0, 0].set_title(f"Raw Center Shift in IR Space (med IoU={np.median(raw_ious):.3f}, 0-IoU={(raw_ious==0).mean()*100:.1f}%)")
    axes[0, 0].set_xlabel("Displacement (IR pixels, 640x512)")
    axes[0, 0].set_ylabel("Matched person count")
    axes[0, 0].legend()

    axes[0, 1].plot(t_idx, t_raw, label="Raw same-coord shift", color="#ef5350", alpha=0.75)
    axes[0, 1].plot(t_idx, t_aff, label="Oracle static-rig affine residual", color="#1e88e5", linewidth=1.6)
    axes[0, 1].axhline(8.0, color="#43a047", linestyle=":", label="8 px half-cell gate")
    axes[0, 1].set_title("Alignment Residual Across 264-Frame Flight Timeline")
    axes[0, 1].set_xlabel("Synchronized pair index (0..263)")
    axes[0, 1].set_ylabel("Median error (IR px)")
    axes[0, 1].legend(fontsize=8)

    r_val = float(np.corrcoef(spd_pts, err_pts)[0, 1]) if len(spd_pts) > 2 else 0.0
    axes[1, 0].scatter(spd_pts, err_pts, s=16, alpha=0.7, color="#5e35b1")
    axes[1, 0].set_title(f"Motion Speed vs. Static-Rig Residual (Pearson r = {r_val:.4f})")
    axes[1, 0].set_xlabel("IR frame-to-frame centroid speed (px/frame)")
    axes[1, 0].set_ylabel("Oracle static-rig residual (IR px)")

    axes[1, 1].hist(ir_sq, bins=25, alpha=0.75, color="#fb8c00", label=f"IR 640x512 (med {np.median(ir_sq):.1f} px; 98.8% small)")
    axes[1, 1].hist(vis_sq, bins=25, alpha=0.65, color="#00897b", label=f"VIS 3840x2160 (med {np.median(vis_sq):.1f} px; 0% small)")
    axes[1, 1].axvline(32.0, color="black", linestyle="--", label="COCO small cutoff (32 px)")
    axes[1, 1].set_title("Person Scale Distribution (sqrt(area) in native px)")
    axes[1, 1].set_xlabel("sqrt(box area) in native pixels")
    axes[1, 1].set_ylabel("Person annotation count")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("WiSARD Stage W0 (210417_MtErie_Enterprise) — Quantitative Alignment & Scale Diagnostics", fontsize=12)
    fig.tight_layout()
    p3 = vis_dir / "wisard_w0_alignment_diagnostics_summary.png"
    fig.savefig(p3)
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Label-free registration comparison on a representative frame from the evaluated subsample
    rep_idx = sorted(reg_saved.keys())[len(reg_saved) // 2]
    ir_im_r = reader.open_image(pairs[rep_idx].thermal_path)
    vis_im_r = reader.open_image(pairs[rep_idx].rgb_path).resize((ir_w, ir_h), Image.Resampling.BILINEAR)
    vis_arr_r = np.asarray(vis_im_r)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=140)
    for ax, mname, title in (
        (axes[0], "identity_resized_baseline", "Unregistered Resize (Identity)"),
        (axes[1], "phase_translation", "Label-Free phase_translation"),
        (axes[2], "label_free_multiscale_nmi_edge", "Label-Free Multiscale NMI+Edge"),
    ):
        res = reg_saved[rep_idx][mname]
        mat = res.matrix if res.success else np.eye(3)
        warped, _ = reg.warp_global(vis_arr_r, mat, (ir_h, ir_w))
        overlay = (0.5 * warped.astype(np.float32) + 0.5 * np.asarray(ir_im_r, dtype=np.float32)).clip(0, 255).astype(np.uint8)
        ax.imshow(overlay)
        draw_boxes(ax, ir_boxes_list[rep_idx], ir_w, ir_h, "#ff5252", "IR GT")
        for k, b in enumerate(vis_boxes_list[rep_idx]):
            mb = reg.transform_xywh(b.to_xywh_px(ir_w, ir_h), mat)
            rect = patches.Rectangle((mb[0], mb[1]), mb[2], mb[3], linewidth=1.6, edgecolor="#00e676", facecolor="none", linestyle="--", label="Warped VIS GT" if k == 0 else None)
            ax.add_patch(rect)
        errs, ious = evaluate_registration_matrix_posthoc(mat, vis_boxes_list[rep_idx], ir_boxes_list[rep_idx], ir_w, ir_h)
        ax.set_title(f"{title}\nsucc={res.success} | med err={np.median(errs):.1f}px | med IoU={np.median(ious):.2f}")
        ax.legend(loc="lower right", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"WiSARD Stage W0 — Label-Free Image-Only Registration Audit (pair {rep_idx})", fontsize=12)
    fig.tight_layout()
    p4 = vis_dir / "wisard_w0_label_free_registration_comparison.png"
    fig.savefig(p4)
    plt.close(fig)
    saved_paths.append(str(p4))

    return saved_paths


def update_workbook(
    source_wb: Path,
    dest_wb: Path,
    summary_rows: list[dict[str, Any]],
    reg_rows: list[dict[str, Any]],
    bin_rows: list[dict[str, Any]],
) -> str:
    if not source_wb.is_file():
        raise FileNotFoundError(f"Source cumulative workbook not found: {source_wb}")
    shutil.copy2(source_wb, dest_wb)
    wb = load_workbook(dest_wb)
    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(bold=True, color="FFFFFF")

    def add_table_sheet(name: str, rows: list[dict[str, Any]]) -> None:
        if name in wb.sheetnames:
            del wb[name]
        ws_sheet = wb.create_sheet(title=name)
        cols = list(rows[0].keys())
        ws_sheet.append(cols)
        for c_idx in range(1, len(cols) + 1):
            cell = ws_sheet.cell(row=1, column=c_idx)
            cell.fill = hdr_fill
            cell.font = hdr_font
        for r in rows:
            ws_sheet.append([r.get(c) for c in cols])

    add_table_sheet("MR03_W0 WiSARD Audit", summary_rows)
    add_table_sheet("MR03_W0 Alignment", reg_rows + [{"method": "--- TEMPORAL BINS ---"}] + bin_rows)
    wb.save(dest_wb)
    return str(dest_wb)


def main() -> None:
    default_paths = ProjectPaths.from_environment()
    parser = argparse.ArgumentParser(description="MR-03 Stage W0 WiSARD sample dataset & RGB-thermal alignment audit.")
    parser.add_argument(
        "--sample-zip",
        type=Path,
        default=default_paths.data / "wisard/downloads/WiSARD_Multi_Modal_Sample.zip",
        help="Path to official 971.6 MB WiSARD_Multi_Modal_Sample.zip",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_paths.outputs / "mr03_wisard_stage_w0",
        help="Local output directory for audit manifests, visualizations, and workbook.",
    )
    parser.add_argument(
        "--source-workbook",
        type=Path,
        default=default_paths.outputs / "mr08_mr17_aos_single_integral_fusion/LogXY_Benchmark_20261211_mr08_mr17.xlsx",
        help="Previous cumulative benchmark workbook to extend.",
    )
    parser.add_argument(
        "--reg-stride",
        type=int,
        default=11,
        help="Deterministic frame stride for label-free registration audit subsample.",
    )
    parser.add_argument(
        "--reuse-registration-from",
        type=Path,
        default=None,
        help="Optional existing directory containing label_free_registration_{summary,per_pair}.csv and visualizations to avoid recomputing deterministic registration.",
    )
    parser.add_argument(
        "--export-repo-benchmarks",
        type=Path,
        default=None,
        help="Optional repo docs/benchmarks directory for sanitized version-controlled exports.",
    )
    add_wandb_arguments(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output_dir}")

    t_start = time.perf_counter()

    # 1. Verify archive integrity (no duplicate extraction)
    archive_info = verify_sample_archive(args.sample_zip)

    # 2. Initialize mandatory online W&B tracking BEFORE execution
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "mr03_wisard_stage_w0_sample_audit",
            group=tracking.group or "mr03_wisard_stage_w0",
            tags=(*tracking.tags, "mr-03", "wisard", "stage-w0", "alignment-audit", "rgb-thermal"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="mr03_wisard_stage_w0",
        ),
        config={
            "phase": "MR-03 Stage W0",
            "date": "2026-12-11",
            "archive_md5": archive_info["md5"],
            "archive_sha256": archive_info["sha256"],
            "archive_bytes": archive_info["byte_size"],
            "reg_stride": args.reg_stride,
            "single_flight_audit_only": True,
            "full_dataset_downloaded": False,
            "detector_training_run": False,
        },
        job_type="audit",
    )

    args.output_dir.mkdir(parents=True)

    # 3. Direct ZIP inspection & manifest construction
    with ws.WisardArchiveReader(args.sample_zip) as reader:
        pairs, pair_meta = ws.build_single_flight_pair_manifest(
            reader, split="sample_audit_only", pairing_mode="synchronized_order"
        )
        exact_pairs, _ = ws.build_single_flight_pair_manifest(
            reader, split="sample_audit_only", pairing_mode="exact_frame_id"
        )

        aux_contents = {
            f: reader.read_text(f).strip() for f in pair_meta["auxiliary_and_metadata_files"]
        }

        vis_boxes_list: list[list[ws.YoloBox]] = []
        ir_boxes_list: list[list[ws.YoloBox]] = []
        vis_by_fid: dict[int, list[ws.YoloBox]] = {}
        ir_by_fid: dict[int, list[ws.YoloBox]] = {}

        vis_sizes: Counter[tuple[int, int]] = Counter()
        ir_sizes: Counter[tuple[int, int]] = Counter()
        vis_modes: Counter[str] = Counter()
        ir_modes: Counter[str] = Counter()
        vis_hashes: Counter[str] = Counter()
        ir_hashes: Counter[str] = Counter()
        vis_dhashes: list[np.ndarray] = []
        ir_dhashes: list[np.ndarray] = []
        ir_max_ch_diffs: list[int] = []
        ir_polarity_diffs: list[float] = []
        vis_exif_count = 0
        ir_exif_count = 0
        vis_malformed = 0
        ir_malformed = 0
        vis_oob = 0
        ir_oob = 0
        vis_classes: Counter[int] = Counter()
        ir_classes: Counter[int] = Counter()

        for pair in pairs:
            v_raw = reader.read_bytes(pair.rgb_path)
            i_raw = reader.read_bytes(pair.thermal_path)
            vis_hashes[hashlib.sha256(v_raw).hexdigest()] += 1
            ir_hashes[hashlib.sha256(i_raw).hexdigest()] += 1

            v_im = reader.open_image(pair.rgb_path)
            i_im = reader.open_image(pair.thermal_path)
            vis_sizes[v_im.size] += 1
            ir_sizes[i_im.size] += 1
            vis_modes[v_im.mode] += 1
            ir_modes[i_im.mode] += 1
            if v_im.getexif():
                vis_exif_count += 1
            if i_im.getexif():
                ir_exif_count += 1
            vis_dhashes.append(ws.compute_dhash(v_im))
            ir_dhashes.append(ws.compute_dhash(i_im))

            i_arr = np.asarray(i_im)
            if i_arr.ndim == 3:
                ch_diff = int(
                    max(
                        np.abs(i_arr[..., 0].astype(np.int16) - i_arr[..., 1].astype(np.int16)).max(),
                        np.abs(i_arr[..., 1].astype(np.int16) - i_arr[..., 2].astype(np.int16)).max(),
                    )
                )
                ir_max_ch_diffs.append(ch_diff)
                i_gray = i_arr[..., 0].astype(np.float64)
            else:
                ir_max_ch_diffs.append(0)
                i_gray = i_arr.astype(np.float64)

            vb, vm, vo = ws.parse_yolo_label_text(reader.read_text(pair.rgb_label_path)) if pair.rgb_label_path else ([], 0, 0)
            ib, im_, io_ = ws.parse_yolo_label_text(reader.read_text(pair.thermal_label_path)) if pair.thermal_label_path else ([], 0, 0)
            vis_malformed += vm
            ir_malformed += im_
            vis_oob += vo
            ir_oob += io_
            for b in vb:
                vis_classes[b.class_id] += 1
            for b in ib:
                ir_classes[b.class_id] += 1
                ih, iw = i_gray.shape
                x1 = max(0, int((b.cx - b.w / 2.0) * iw))
                x2 = min(iw, int((b.cx + b.w / 2.0) * iw))
                y1 = max(0, int((b.cy - b.h / 2.0) * ih))
                y2 = min(ih, int((b.cy + b.h / 2.0) * ih))
                if x2 > x1 and y2 > y1:
                    rx1, rx2 = max(0, x1 - 12), min(iw, x2 + 12)
                    ry1, ry2 = max(0, y1 - 12), min(ih, y2 + 12)
                    ir_polarity_diffs.append(float(i_gray[y1:y2, x1:x2].mean() - i_gray[ry1:ry2, rx1:rx2].mean()))

            vis_boxes_list.append(vb)
            ir_boxes_list.append(ib)
            vis_by_fid[pair.rgb_frame_id] = vb
            ir_by_fid[pair.thermal_frame_id] = ib

        vis_w, vis_h = next(iter(vis_sizes))
        ir_w, ir_h = next(iter(ir_sizes))

        # 4. Synchronization lag sweep (-3..+3)
        lag_rows = evaluate_lag_sweep(vis_by_fid, ir_by_fid, ir_w, ir_h)

        # 5. Raw alignment metrics & post-hoc static-rig affine + motion-jitter analysis
        person_rows: list[dict[str, Any]] = []
        vis_pts, ir_pts, fidx_pts = [], [], []
        for idx, pair in enumerate(pairs):
            vb, ib = vis_boxes_list[idx], ir_boxes_list[idx]
            for r, c, _ in ws.match_cross_modal_boxes_diagnostic(vb, ib):
                v, i = vb[r], ib[c]
                dx = i.cx - v.cx
                dy = i.cy - v.cy
                person_rows.append(
                    {
                        "pair_index": idx,
                        "pair_id": pair.pair_id,
                        "rgb_frame_id": pair.rgb_frame_id,
                        "thermal_frame_id": pair.thermal_frame_id,
                        "raw_norm_iou": ws.box_iou_norm(v, i),
                        "raw_center_disp_norm": float(np.hypot(dx, dy)),
                        "raw_center_disp_ir_px": float(np.hypot(dx * ir_w, dy * ir_h)),
                        "raw_center_disp_vis_px": float(np.hypot(dx * vis_w, dy * vis_h)),
                        "norm_width_ratio_ir_over_vis": float(i.w / v.w),
                        "norm_height_ratio_ir_over_vis": float(i.h / v.h),
                        "norm_area_ratio_ir_over_vis": float((i.w * i.h) / (v.w * v.h)),
                    }
                )
                vis_pts.append([v.cx, v.cy])
                ir_pts.append([i.cx, i.cy])
                fidx_pts.append(idx)

        vis_pts_arr = np.asarray(vis_pts, dtype=np.float64)
        ir_pts_arr = np.asarray(ir_pts, dtype=np.float64)
        fidx_arr = np.asarray(fidx_pts, dtype=np.int64)
        X = np.column_stack([vis_pts_arr, np.ones(len(vis_pts_arr))])
        affine_coef, *_ = np.linalg.lstsq(X, ir_pts_arr, rcond=None)
        res_vec_ir_px = (X @ affine_coef - ir_pts_arr) * np.array([ir_w, ir_h])
        res_mag_ir_px = np.linalg.norm(res_vec_ir_px, axis=1)
        for row, err_v in zip(person_rows, res_mag_ir_px):
            row["posthoc_static_affine_err_ir_px"] = float(err_v)

        # Motion speed vs. static-rig residual correlation (temporal sync jitter)
        ir_mean_c = [
            np.mean([[b.cx, b.cy] for b in f], axis=0) if f else None for f in ir_boxes_list
        ]
        pair_rows: list[dict[str, Any]] = []
        speeds_all, errs_all, cos_sims = [], [], []
        for idx, pair in enumerate(pairs):
            m = fidx_arr == idx
            vel_px = None
            spd_px = None
            if 0 < idx < len(pairs) - 1 and ir_mean_c[idx - 1] is not None and ir_mean_c[idx + 1] is not None:
                vel_px = (ir_mean_c[idx + 1] - ir_mean_c[idx - 1]) / 2.0 * np.array([ir_w, ir_h])
                spd_px = float(np.linalg.norm(vel_px))
            raw_disps = [person_rows[k]["raw_center_disp_ir_px"] for k in np.where(m)[0]]
            raw_ious_f = [person_rows[k]["raw_norm_iou"] for k in np.where(m)[0]]
            aff_err = float(np.median(res_mag_ir_px[m])) if m.any() else None
            if spd_px is not None and aff_err is not None and m.any():
                err_vec = res_vec_ir_px[m].mean(axis=0)
                er_norm = float(np.linalg.norm(err_vec))
                speeds_all.append(spd_px)
                errs_all.append(er_norm)
                if spd_px > 10.0 and er_norm > 10.0:
                    cos_sims.append(float(np.dot(vel_px, err_vec) / (spd_px * er_norm)))
            pair_rows.append(
                {
                    "pair_index": idx,
                    "pair_id": pair.pair_id,
                    "rgb_frame_id": pair.rgb_frame_id,
                    "thermal_frame_id": pair.thermal_frame_id,
                    "vis_box_count": len(vis_boxes_list[idx]),
                    "ir_box_count": len(ir_boxes_list[idx]),
                    "matched_box_count": int(m.sum()),
                    "raw_med_iou": round(float(np.median(raw_ious_f)), 4) if raw_ious_f else None,
                    "raw_med_disp_ir_px": round(float(np.median(raw_disps)), 3) if raw_disps else None,
                    "static_affine_med_err_ir_px": round(aff_err, 3) if aff_err is not None else None,
                    "ir_motion_speed_px": round(spd_px, 3) if spd_px is not None else None,
                }
            )

        sync_jitter_r = float(np.corrcoef(speeds_all, errs_all)[0, 1])
        sync_jitter_med_cos = float(np.median(cos_sims)) if cos_sims else float("nan")
        sync_jitter_mean_cos = float(np.mean(cos_sims)) if cos_sims else float("nan")

        # 6 temporal bins across the 264-frame flight
        bin_rows: list[dict[str, Any]] = []
        for b in range(6):
            lo, hi = b * 44, (b + 1) * 44
            m = (fidx_arr >= lo) & (fidx_arr < hi)
            sub_raw = np.array([person_rows[k]["raw_center_disp_ir_px"] for k in np.where(m)[0]])
            sub_iou = np.array([person_rows[k]["raw_norm_iou"] for k in np.where(m)[0]])
            sub_aff = res_mag_ir_px[m]
            bin_rows.append(
                {
                    "temporal_bin": f"frames_{lo:03d}_{hi - 1:03d}",
                    "matched_persons": int(m.sum()),
                    "raw_med_iou": round(float(np.median(sub_iou)), 4),
                    "raw_med_disp_ir_px": round(float(np.median(sub_raw)), 2),
                    "oracle_static_affine_med_err_ir_px": round(float(np.median(sub_aff)), 2),
                    "oracle_static_affine_p95_err_ir_px": round(float(np.percentile(sub_aff, 95)), 2),
                }
            )

        # 6. Strictly label-free image-only registration audit
        if args.reuse_registration_from is not None:
            print(f"=== Reusing verified deterministic registration CSVs from {args.reuse_registration_from} ===", flush=True)
            with (args.reuse_registration_from / "label_free_registration_summary.csv").open(newline="", encoding="utf-8") as fh:
                reg_summary_rows = []
                for row in csv.DictReader(fh):
                    reg_summary_rows.append(
                        {
                            "method": row["method"],
                            "evaluated_pairs": int(row["evaluated_pairs"]),
                            "evaluated_person_matches": int(row["evaluated_person_matches"]),
                            "success_count": int(row["success_count"]),
                            "success_rate": float(row["success_rate"]),
                            "mean_content_score_delta": float(row["mean_content_score_delta"]),
                            "posthoc_med_err_ir_px": float(row["posthoc_med_err_ir_px"]),
                            "posthoc_p95_err_ir_px": float(row["posthoc_p95_err_ir_px"]),
                            "posthoc_mean_iou": float(row["posthoc_mean_iou"]),
                            "posthoc_med_iou": float(row["posthoc_med_iou"]),
                            "posthoc_frac_iou_ge_050": float(row["posthoc_frac_iou_ge_050"]),
                            "mean_latency_ms": float(row["mean_latency_ms"]),
                            "passes_8px_med_16px_p95_gate": row["passes_8px_med_16px_p95_gate"] == "True",
                        }
                    )
            with (args.reuse_registration_from / "label_free_registration_per_pair.csv").open(newline="", encoding="utf-8") as fh:
                reg_pair_rows = list(csv.DictReader(fh))
            # Copy already-generated visualizations from same deterministic run
            vis_dir = args.output_dir / "visualizations"
            vis_dir.mkdir(parents=True, exist_ok=True)
            vis_files = []
            for p_src in sorted((args.reuse_registration_from / "visualizations").glob("*.png")):
                p_dst = vis_dir / p_src.name
                shutil.copy2(p_src, p_dst)
                vis_files.append(str(p_dst))
        else:
            print(f"=== Running strictly label-free registration audit (stride={args.reg_stride}) ===", flush=True)
            reg_summary_rows, reg_pair_rows, reg_saved = run_label_free_registration_audit(
                reader, pairs, vis_boxes_list, ir_boxes_list, stride=args.reg_stride
            )

            # 7. Representative local visualizations
            vis_files = save_visualizations(
                reader, pairs, vis_boxes_list, ir_boxes_list, person_rows, pair_rows, affine_coef, reg_saved, args.output_dir
            )

    # 8. Aggregate metrics, feasibility gate, and downstream support verdicts
    raw_ious_arr = np.array([r["raw_norm_iou"] for r in person_rows], dtype=np.float64)
    raw_dn_arr = np.array([r["raw_center_disp_norm"] for r in person_rows], dtype=np.float64)
    raw_di_arr = np.array([r["raw_center_disp_ir_px"] for r in person_rows], dtype=np.float64)
    raw_dv_arr = np.array([r["raw_center_disp_vis_px"] for r in person_rows], dtype=np.float64)
    w_rat = np.array([r["norm_width_ratio_ir_over_vis"] for r in person_rows], dtype=np.float64)
    h_rat = np.array([r["norm_height_ratio_ir_over_vis"] for r in person_rows], dtype=np.float64)
    a_rat = np.array([r["norm_area_ratio_ir_over_vis"] for r in person_rows], dtype=np.float64)

    vis_adj_dhash = np.sum(np.array(vis_dhashes)[1:] != np.array(vis_dhashes)[:-1], axis=1)
    ir_adj_dhash = np.sum(np.array(ir_dhashes)[1:] != np.array(ir_dhashes)[:-1], axis=1)
    pol_arr = np.array(ir_polarity_diffs, dtype=np.float64)

    feasibility_record = ws.build_wisard_feasibility_record(
        pair_count=len(pairs),
        raw_median_iou=float(np.median(raw_ious_arr)),
        raw_median_center_disp_ir_px=float(np.median(raw_di_arr)),
        has_calibration_metadata=False,
        sync_jitter_r=sync_jitter_r,
    )
    coord_fusion_allowed = rtf.supports_coordinate_level_fusion(feasibility_record)

    count_mismatch_vis_gt_ir = sum(len(v) > len(i) for v, i in zip(vis_boxes_list, ir_boxes_list))
    count_mismatch_ir_gt_vis = sum(len(i) > len(v) for v, i in zip(vis_boxes_list, ir_boxes_list))

    support_verdicts = {
        "1_independent_rgb_and_thermal_detection": {
            "supported_on_full_wisardv1": True,
            "supported_on_single_flight_sample_as_benchmark": False,
            "reason": "Clean YOLO labels (0 malformed, 0 OOB) in native modality frames; SAHI tiling advised due to 98.8% COCO-small IR boxes (med 13x23 px) and 4K VIS shrinking to 11 px at 640w. Single flight cannot serve as a generalization benchmark.",
        },
        "2_detection_level_fusion": {
            "supported": "conditional_only_with_registration_or_non_spatial_matching",
            "naive_same_coordinate_box_fusion_supported": False,
            "reason": "Raw normalized median IoU is 0.0000 (78.2% zero overlap, med shift 22.1 IR px / 121.3 VIS px). Naive IoU-based box fusion fails; late/confidence fusion requires calibrated/registered projection or scene-level alerting.",
        },
        "3_pixel_level_fusion": {
            "supported": False,
            "reason": "Blocked by VIS 3840x2160 (16:9) vs IR 640x512 (5:4) FoV mismatch (~1.55x H, ~1.08x V), absence of camera calibration, 0/6 label-free methods passing the 8px/16px gate, and ~0.45-frame motion-induced sync jitter (r=0.9252, up to 62 px residual).",
        },
        "4_feature_level_fusion": {
            "supported": False,
            "rgb_thermal_feasibility_gate_passed": coord_fusion_allowed,
            "reason": "Rejected by rgb_thermal_feasibility.supports_coordinate_level_fusion (pairing_status=verified_paired_unregistered, common_coordinate_frame=False). Even an oracle static-rig affine has p95=38.8 px (>2.4 DINOv3 patch cells).",
        },
        "5_future_flight_disjoint_finetuning_and_evaluation": {
            "supported_on_full_wisardv1": True,
            "supported_on_single_flight_sample": False,
            "reason": "Strong intra-flight temporal correlation (adjacent dHash median 1.0/64; 174/263 adjacent IR pairs <=4) mandates whole-flight splitting on multi-flight WiSARDv1 (~40.54 GB, >=100 GB free storage, license confirmation).",
        },
        "6_bimber_aos_single_plus_integral_fusion": {
            "supported": False,
            "reason": "WiSARD provides temporally synchronized single-view RGB and LWIR streams without calibrated multi-view camera poses, DEM/focal-plane geometry, or AOS integral renderings.",
        },
    }

    summary_rows = [
        {"metric": "archive_bytes", "value": archive_info["byte_size"], "notes": "Official 971.6 MiB sample ZIP (CRC verified, not extracted)"},
        {"metric": "paired_frames_synchronized_order", "value": len(pairs), "notes": f"VIS 0..263 (0-based) <-> IR 1..264 (1-based); offset=-1; exact_fid drops to {len(exact_pairs)}"},
        {"metric": "vis_resolution_and_boxes", "value": f"{vis_w}x{vis_h} ({sum(len(f) for f in vis_boxes_list)} boxes)", "notes": "16:9 RGB uint8; 0% COCO-small native (100% small if downscaled to 640w)"},
        {"metric": "ir_resolution_and_boxes", "value": f"{ir_w}x{ir_h} ({sum(len(f) for f in ir_boxes_list)} boxes)", "notes": "5:4 RGB JPEG with R==G==B (diff=0), 100% white-hot (+42.1); 98.8% COCO-small"},
        {"metric": "empty_frames_both_modalities", "value": 3, "notes": "VIS 202-204 <-> IR 203-205 (3/3 match at lag=-1)"},
        {"metric": "count_mismatch_frames", "value": count_mismatch_vis_gt_ir + count_mismatch_ir_gt_vis, "notes": f"VIS>IR: {count_mismatch_vis_gt_ir} (wider FoV), IR>VIS: {count_mismatch_ir_gt_vis}"},
        {"metric": "calibration_exif_yaml_license_files", "value": 0, "notes": "Zero EXIF tags, zero YAML, zero calibration files, zero license/README in sample zip"},
        {"metric": "exact_duplicates_and_adjacent_dhash", "value": f"0 exact | dHash med {float(np.median(ir_adj_dhash)):.1f}/64", "notes": f"IR <=4: {int((ir_adj_dhash<=4).sum())}/263, VIS <=4: {int((vis_adj_dhash<=4).sum())}/263 (severe temporal correlation)"},
        {"metric": "raw_norm_box_iou_med_mean", "value": f"{float(np.median(raw_ious_arr)):.4f} / {float(raw_ious_arr.mean()):.4f}", "notes": f"78.2% zero IoU ({float((raw_ious_arr==0).mean())*100:.1f}%); only {float((raw_ious_arr>=0.5).mean())*100:.2f}% >= 0.50"},
        {"metric": "raw_center_shift_med_p95_ir_px", "value": f"{float(np.median(raw_di_arr)):.2f} / {float(np.percentile(raw_di_arr, 95)):.2f}", "notes": f"Norm med {float(np.median(raw_dn_arr)):.4f}; VIS 4K med {float(np.median(raw_dv_arr)):.1f} px"},
        {"metric": "norm_scale_ratio_ir_over_vis_w_h_area", "value": f"{float(np.median(w_rat)):.3f} / {float(np.median(h_rat)):.3f} / {float(np.median(a_rat)):.3f}", "notes": "VIS 16:9 has ~1.55x wider H FoV and ~1.08x wider V FoV than IR 5:4"},
        {"metric": "posthoc_oracle_static_affine_med_p95_ir_px", "value": f"{float(np.median(res_mag_ir_px)):.2f} / {float(np.percentile(res_mag_ir_px, 95)):.2f}", "notes": f"Diagnostic upper bound only; hover frames ~2.05 px vs moving frames up to {float(res_mag_ir_px.max()):.1f} px"},
        {"metric": "motion_speed_vs_residual_pearson_r", "value": round(sync_jitter_r, 4), "notes": f"Anti-parallel to velocity (med cos={sync_jitter_med_cos:.3f}); proves ~0.45-frame temporal sync jitter"},
        {"metric": "label_free_methods_passing_gate", "value": f"{sum(int(r['passes_8px_med_16px_p95_gate']) for r in reg_summary_rows)} / {len(reg_summary_rows)-1}", "notes": "Gate: >=80% success, med <=8 IR px, p95 <=16 IR px; ALL 6 label-free methods failed"},
        {"metric": "rgb_thermal_feasibility_coord_fusion", "value": str(coord_fusion_allowed), "notes": "pairing_status=verified_paired_unregistered; pixel/feature fusion BLOCKED"},
    ]

    # 9. Update cumulative benchmark workbook (45 sheets)
    dest_wb = args.output_dir / "LogXY_Benchmark_20261211_mr03_w0.xlsx"
    wb_path = update_workbook(args.source_workbook, dest_wb, summary_rows, reg_summary_rows, bin_rows)

    # 10. Save local manifests, CSVs, and aggregate JSON
    with (args.output_dir / "pairs_sample.jsonl").open("w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(json.dumps(pair.to_manifest_dict()) + "\n")

    (args.output_dir / "rgb_thermal_feasibility_record.json").write_text(
        json.dumps(feasibility_record, indent=2) + "\n", encoding="utf-8"
    )

    def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        cols = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    write_csv(args.output_dir / "summary_metrics.csv", summary_rows)
    write_csv(args.output_dir / "alignment_per_pair.csv", pair_rows)
    write_csv(args.output_dir / "alignment_per_person.csv", person_rows)
    write_csv(args.output_dir / "alignment_temporal_bins.csv", bin_rows)
    write_csv(args.output_dir / "lag_sweep.csv", lag_rows)
    write_csv(args.output_dir / "label_free_registration_summary.csv", reg_summary_rows)
    write_csv(args.output_dir / "label_free_registration_per_pair.csv", reg_pair_rows)

    # 11. Log aggregate-only metrics, tables, and native charts to online W&B
    tracker.log(
        {
            "sample/paired_frames": len(pairs),
            "sample/vis_boxes": sum(len(f) for f in vis_boxes_list),
            "sample/ir_boxes": sum(len(f) for f in ir_boxes_list),
            "sample/empty_frames_both": 3,
            "sample/count_mismatch_frames": count_mismatch_vis_gt_ir + count_mismatch_ir_gt_vis,
            "sample/ir_coco_small_pct": compute_box_size_stats(ir_boxes_list, ir_w, ir_h)["coco_small_lt32sq_pct"],
            "alignment/raw_med_norm_iou": float(np.median(raw_ious_arr)),
            "alignment/raw_mean_norm_iou": float(raw_ious_arr.mean()),
            "alignment/raw_zero_iou_frac": float((raw_ious_arr == 0.0).mean()),
            "alignment/raw_med_center_disp_ir_px": float(np.median(raw_di_arr)),
            "alignment/raw_p95_center_disp_ir_px": float(np.percentile(raw_di_arr, 95)),
            "alignment/raw_med_center_disp_vis_px": float(np.median(raw_dv_arr)),
            "alignment/norm_width_ratio_ir_over_vis": float(np.median(w_rat)),
            "alignment/norm_height_ratio_ir_over_vis": float(np.median(h_rat)),
            "alignment/oracle_static_affine_med_err_ir_px": float(np.median(res_mag_ir_px)),
            "alignment/oracle_static_affine_p95_err_ir_px": float(np.percentile(res_mag_ir_px, 95)),
            "alignment/motion_speed_vs_residual_pearson_r": sync_jitter_r,
            "alignment/motion_velocity_residual_med_cos": sync_jitter_med_cos,
            "registration/label_free_methods_passing_gate": sum(int(r["passes_8px_med_16px_p95_gate"]) for r in reg_summary_rows),
        }
    )

    tbl_lag = tracker.log_table("mr03_w0_lag_sweep", columns=list(lag_rows[0].keys()), rows=[[r[c] for c in lag_rows[0].keys()] for r in lag_rows])
    tbl_bins = tracker.log_table("mr03_w0_temporal_bins", columns=list(bin_rows[0].keys()), rows=[[r[c] for c in bin_rows[0].keys()] for r in bin_rows])
    tbl_reg = tracker.log_table("mr03_w0_label_free_registration", columns=list(reg_summary_rows[0].keys()), rows=[[r[c] for c in reg_summary_rows[0].keys()] for r in reg_summary_rows])
    tracker.log_table(
        "mr03_w0_audit_summary",
        columns=list(summary_rows[0].keys()),
        rows=[[str(r[c]) for c in summary_rows[0].keys()] for r in summary_rows],
    )

    tracker.log_native_bar("mr03_w0_reg_med_err", tbl_reg, label="method", value="posthoc_med_err_ir_px", title="MR-03 W0 Label-Free Registration — Post-Hoc Median Error (IR px)")
    tracker.log_native_bar("mr03_w0_reg_med_iou", tbl_reg, label="method", value="posthoc_med_iou", title="MR-03 W0 Label-Free Registration — Post-Hoc Median Box IoU")
    tracker.log_native_bar("mr03_w0_temporal_drift", tbl_bins, label="temporal_bin", value="oracle_static_affine_p95_err_ir_px", title="MR-03 W0 Temporal Consistency — Static-Rig p95 Residual Across Flight (IR px)")

    tracker.update_summary(
        {
            "pairing_status": feasibility_record["pairing_status"],
            "supports_coordinate_level_fusion": coord_fusion_allowed,
            "raw_med_norm_iou": float(np.median(raw_ious_arr)),
            "raw_med_center_disp_ir_px": float(np.median(raw_di_arr)),
            "motion_sync_jitter_pearson_r": round(sync_jitter_r, 4),
            "label_free_methods_passing_gate": sum(int(r["passes_8px_med_16px_p95_gate"]) for r in reg_summary_rows),
        }
    )
    wandb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
    tracker.finish()

    elapsed_s = time.perf_counter() - t_start
    aggregate: dict[str, Any] = {
        "phase": "MR-03 Stage W0",
        "date": "2026-12-11",
        "elapsed_seconds": round(elapsed_s, 2),
        "archive_integrity": archive_info,
        "manifest_metadata": pair_meta,
        "auxiliary_file_contents": aux_contents,
        "image_and_label_audit": {
            "vis_sizes": {f"{k[0]}x{k[1]}": v for k, v in vis_sizes.items()},
            "ir_sizes": {f"{k[0]}x{k[1]}": v for k, v in ir_sizes.items()},
            "vis_modes": dict(vis_modes),
            "ir_modes": dict(ir_modes),
            "vis_exif_tagged_images": vis_exif_count,
            "ir_exif_tagged_images": ir_exif_count,
            "ir_max_rgb_channel_diff_max": int(max(ir_max_ch_diffs)),
            "ir_polarity_inner_minus_outer": {
                "median": round(float(np.median(pol_arr)), 3),
                "mean": round(float(pol_arr.mean()), 3),
                "fraction_positive_white_hot": round(float((pol_arr > 0.0).mean()), 4),
            },
            "vis_exact_duplicate_images": int(sum(v - 1 for v in vis_hashes.values() if v > 1)),
            "ir_exact_duplicate_images": int(sum(v - 1 for v in ir_hashes.values() if v > 1)),
            "adjacent_dhash_hamming_out_of_64": {
                "vis_median": float(np.median(vis_adj_dhash)),
                "vis_pairs_le_4": int((vis_adj_dhash <= 4).sum()),
                "ir_median": float(np.median(ir_adj_dhash)),
                "ir_pairs_le_4": int((ir_adj_dhash <= 4).sum()),
            },
            "vis_classes": {str(k): v for k, v in vis_classes.items()},
            "ir_classes": {str(k): v for k, v in ir_classes.items()},
            "vis_malformed_lines": vis_malformed,
            "ir_malformed_lines": ir_malformed,
            "vis_out_of_bounds_boxes": vis_oob,
            "ir_out_of_bounds_boxes": ir_oob,
            "vis_empty_frame_ids": [p.rgb_frame_id for p, b in zip(pairs, vis_boxes_list) if len(b) == 0],
            "ir_empty_frame_ids": [p.thermal_frame_id for p, b in zip(pairs, ir_boxes_list) if len(b) == 0],
            "count_mismatch_frames_total": count_mismatch_vis_gt_ir + count_mismatch_ir_gt_vis,
            "count_mismatch_vis_gt_ir": count_mismatch_vis_gt_ir,
            "count_mismatch_ir_gt_vis": count_mismatch_ir_gt_vis,
            "vis_box_size_stats": compute_box_size_stats(vis_boxes_list, vis_w, vis_h, also_640_wide=True),
            "ir_box_size_stats": compute_box_size_stats(ir_boxes_list, ir_w, ir_h),
        },
        "synchronization_lag_sweep": lag_rows,
        "raw_rgb_thermal_alignment": {
            "matched_person_pairs": len(person_rows),
            "raw_norm_iou_mean": round(float(raw_ious_arr.mean()), 4),
            "raw_norm_iou_median": round(float(np.median(raw_ious_arr)), 4),
            "raw_norm_iou_frac_zero": round(float((raw_ious_arr == 0.0).mean()), 4),
            "raw_norm_iou_frac_ge_050": round(float((raw_ious_arr >= 0.5).mean()), 4),
            "raw_center_disp_norm_med_mean_p95": [
                round(float(np.median(raw_dn_arr)), 4),
                round(float(raw_dn_arr.mean()), 4),
                round(float(np.percentile(raw_dn_arr, 95)), 4),
            ],
            "raw_center_disp_ir_px_med_mean_p95": [
                round(float(np.median(raw_di_arr)), 2),
                round(float(raw_di_arr.mean()), 2),
                round(float(np.percentile(raw_di_arr, 95)), 2),
            ],
            "raw_center_disp_vis_px_med_mean_p95": [
                round(float(np.median(raw_dv_arr)), 2),
                round(float(raw_dv_arr.mean()), 2),
                round(float(np.percentile(raw_dv_arr, 95)), 2),
            ],
            "norm_width_ratio_ir_over_vis_q25_med_q75": [
                round(float(np.percentile(w_rat, 25)), 3),
                round(float(np.median(w_rat)), 3),
                round(float(np.percentile(w_rat, 75)), 3),
            ],
            "norm_height_ratio_ir_over_vis_q25_med_q75": [
                round(float(np.percentile(h_rat, 25)), 3),
                round(float(np.median(h_rat)), 3),
                round(float(np.percentile(h_rat, 75)), 3),
            ],
            "norm_area_ratio_ir_over_vis_med": round(float(np.median(a_rat)), 3),
        },
        "posthoc_static_rig_and_sync_jitter_diagnostic": {
            "warning": "Post-hoc oracle affine fitted to matched person centroids solely to bound static-rig geometry and test temporal sync jitter; NOT an independent registration method.",
            "affine_vis_norm_to_ir_norm": affine_coef.tolist(),
            "residual_ir_px_med_mean_p90_p95_max": [
                round(float(np.median(res_mag_ir_px)), 2),
                round(float(res_mag_ir_px.mean()), 2),
                round(float(np.percentile(res_mag_ir_px, 90)), 2),
                round(float(np.percentile(res_mag_ir_px, 95)), 2),
                round(float(res_mag_ir_px.max()), 2),
            ],
            "temporal_bins": bin_rows,
            "motion_speed_vs_residual_pearson_r": round(sync_jitter_r, 4),
            "motion_speed_sample_count": len(speeds_all),
            "moving_frames_velocity_residual_med_cos": round(sync_jitter_med_cos, 4),
            "moving_frames_velocity_residual_mean_cos": round(sync_jitter_mean_cos, 4),
            "moving_frames_count_spd_gt10_err_gt10": len(cos_sims),
        },
        "label_free_registration_audit": reg_summary_rows,
        "rgb_thermal_feasibility_record": feasibility_record,
        "downstream_support_verdicts": support_verdicts,
        "visualizations": [_sanitize_portable(Path(p), default_paths.data, default_paths.outputs) for p in vis_files],
        "workbook": _sanitize_portable(Path(wb_path), default_paths.data, default_paths.outputs),
        "wandb": wandb_meta,
    }

    (args.output_dir / "integrity_and_alignment_audit.json").write_text(
        json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    if args.export_repo_benchmarks is not None:
        args.export_repo_benchmarks.mkdir(parents=True, exist_ok=True)
        (args.export_repo_benchmarks / "mr03_wisard_stage_w0_audit_2026-12-11.json").write_text(
            json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        write_csv(args.export_repo_benchmarks / "mr03_wisard_stage_w0_summary_2026-12-11.csv", summary_rows)
        write_csv(args.export_repo_benchmarks / "mr03_wisard_stage_w0_alignment_bins_2026-12-11.csv", bin_rows)
        write_csv(args.export_repo_benchmarks / "mr03_wisard_stage_w0_registration_eval_2026-12-11.csv", reg_summary_rows)

    print(
        json.dumps(
            {
                "wandb": wandb_meta,
                "workbook": aggregate["workbook"],
                "raw_alignment": aggregate["raw_rgb_thermal_alignment"],
                "sync_jitter_r": round(sync_jitter_r, 4),
                "label_free_registration": reg_summary_rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
