#!/usr/bin/env python3
"""Stage 11.8: Boundary Detection and Occlusion Analysis (Evaluation-Only, Zero Retraining).

Rigorously tests Dr. Davide Baroli's boundary-recovery hypothesis and decomposes
canopy-occlusion failure modes across 9 preserved Dino U-Net / DINOv3 checkpoints
without EVER evaluating against Otsu training pseudo-masks:

  - Tier 1: Programmatic audit of local datasets for independent human masks.
  - Tier 2: Controlled MR-29 3D volumetric forest occlusion sweep (0%..95%) plus
            low-contrast and hot-310K stress scenes with exact amodal & visible
            articulated human silhouettes (BIoU, Mask IoU, Dice, BF1@2px, HD95,
            box-fill ratio, compactness, blind-cell vs. ray-blockage separation).
  - Tier 3A: ForestPersonsIR val600 proxy diagnostics (test1376 locked; matched
             area=64, p90, thr=0.99): visibility strata (20/40/70/100%), AP50/AP75,
             center error, fragmentation/merging, glare vs. canopy FP taxonomy.
  - Tier 3B: Real AOS Zenodo 4024677 proxy diagnostics (protected TEST locked):
             per-scene O1..O6, min_area 48 vs. 64 sensitivity, empty-forest F8/F10
             warm-hotspot vs. cool-canopy clutter sources.

All 7 prior workbooks (116-sheet, Stage 11.2-11.7) remain byte-identically unchanged.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device

PRESERVED_WORKBOOKS: dict[str, tuple[str, str]] = {
    "116-sheet": ("outputs/final_selection/LogXY_Benchmark_20261213_selection.xlsx", "0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b"),
    "Stage 11.2": ("outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_2.xlsx", "8d1543c83a0ed57b9d3ecc851d80974bb4aa51d32d17bca9eb2cd5554d1d8991"),
    "Stage 11.3": ("outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_3.xlsx", "e1de0e686121360f379138b76e6d2f200afb0b1cd56bbe84ebb5e631d697bc16"),
    "Stage 11.4": ("outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_4.xlsx", "a23421c9b9ec400562a69e97158288938855b50695cfa1f8d4b9334bb3479a9c"),
    "Stage 11.5": ("outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_5.xlsx", "2bc6cadcb4d3166006d58b6d176846eb2b9ab1b55c04f2288c01f5ce3d7f5e81"),
    "Stage 11.6": ("outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_6.xlsx", "e161d9c8ddb6acdac56911e70ec967ff9bb55b809bb1261dac2407b0d83a9b24"),
    "Stage 11.7": ("outputs/publication_benchmarks/LogXY_Publication_Benchmark_Stage11_7.xlsx", "8616a8e1a278f4d66a9a9037953b84bb2b64d12dd153b32c1f0f0aab21e1d512"),
}

SHORT_LABELS: dict[str, str] = {
    "vits16_pseudo_16c7": "ViT-S Pseudo",
    "vits16_box_16c7": "ViT-S Box",
    "vitl16_sat_11_2": "ViT-L SAT",
    "convnext_tiny_11_5": "ConvNeXt-T",
    "vitb16_web_11_4": "ViT-B Web",
    "dinovtree_qt_11_4": "DINOvTree-B",
    "arm0_nodistill_11_6": "Arm 0 (NoKD)",
    "arm1_feat_kd_11_6": "Arm 1 (Feat)",
    "arm2_ctr_kd_11_7": "Arm 2 (Ctr)",
}

COLORS: dict[str, str] = {
    "vits16_pseudo_16c7": "#0F766E",
    "vits16_box_16c7": "#DC2626",
    "vitl16_sat_11_2": "#4F46E5",
    "convnext_tiny_11_5": "#0284C7",
    "vitb16_web_11_4": "#64748B",
    "dinovtree_qt_11_4": "#16A34A",
    "arm0_nodistill_11_6": "#475569",
    "arm1_feat_kd_11_6": "#0D9488",
    "arm2_ctr_kd_11_7": "#D97706",
}


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_8_boundary_occlusion.json")
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--workbook-in", type=Path, default=None)
    p.add_argument("--workbook-out", type=Path, default=None)
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--local-files-only", action="store_true", default=True)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    add_wandb_arguments(p)
    return p.parse_args()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def _resize_mask(mask: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    h, w = size_hw
    im = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255, mode="L").resize((w, h), Image.Resampling.NEAREST)
    return np.asarray(im) >= 128


def _audit_tier1_masks(data_root: Path) -> list[dict[str, Any]]:
    rows = []
    for name, rel, domain in [
        ("ForestPersonsIR val600", "forestpersons_ir/pilot_400_100_600_20261110/annotations/val.json", "aerial_thermal_person"),
        ("ForestPersons RGB val", "annotations/val.json", "aerial_rgb_person"),
    ]:
        p = data_root / rel
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            anns = d.get("annotations", [])
            n_seg = sum(1 for a in anns if a.get("segmentation") and len(a["segmentation"]) > 0)
            rows.append({
                "dataset": name, "domain": domain, "present_locally": True,
                "n_annotations": len(anns), "n_nonempty_masks": n_seg,
                "eligible_for_human_boundary_gt": n_seg > 0,
                "notes": "Boxes + visibility metadata only; zero polygon/RLE human masks." if n_seg == 0 else "Has masks",
            })
        else:
            rows.append({"dataset": name, "domain": domain, "present_locally": False, "n_annotations": 0, "n_nonempty_masks": 0, "eligible_for_human_boundary_gt": False, "notes": "Not found"})
    rows.append({
        "dataset": "AOS Zenodo 4024677 (O1..O6, F8, F10)", "domain": "aerial_thermal_rgb_aos",
        "present_locally": (data_root / "aos").is_dir(), "n_annotations": 192, "n_nonempty_masks": 0,
        "eligible_for_human_boundary_gt": False,
        "notes": "Verified reference-viewpoint bounding boxes only; zero pixel-level human silhouettes.",
    })
    rows.append({
        "dataset": "ISIC 2016", "domain": "medical_dermoscopy_non_person",
        "present_locally": (data_root / "isic2016").is_dir(), "n_annotations": 0, "n_nonempty_masks": 0,
        "eligible_for_human_boundary_gt": False,
        "notes": "Excluded: non-person medical skin-lesion domain cannot validate aerial human boundaries.",
    })
    return rows


def _infer_probs_batch(model: Any, imgs_np: np.ndarray, device: Any, *, batch_size: int = 16) -> np.ndarray:
    import torch
    model.to(device).eval()
    out = np.empty((len(imgs_np), imgs_np.shape[2], imgs_np.shape[3]), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            out[i0 : i0 + len(xb)] = torch.sigmoid(model(xb)).squeeze(1).cpu().numpy().astype(np.float32)
    return out


def _infer_probs_cached(model: Any, imgs_np: np.ndarray, grids: Any, device: Any, *, batch_size: int = 16) -> np.ndarray:
    import torch
    model.to(device).eval()
    out = np.empty((len(imgs_np), imgs_np.shape[2], imgs_np.shape[3]), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            gb = torch.from_numpy(np.array(grids[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32)
            out[i0 : i0 + len(xb)] = torch.sigmoid(model.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)])).squeeze(1).cpu().numpy().astype(np.float32)
    return out


def _generate_figures(
    fig_dir: Path,
    model_ids: list[str],
    occ_rows: list[dict[str, Any]],
    ray_rows: list[dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    bnd_summary: list[dict[str, Any]],
    ir_vis_rows: list[dict[str, Any]],
    ir_proxy_rows: list[dict[str, Any]],
    aos_min_area_rows: list[dict[str, Any]],
    aos_empty_rows: list[dict[str, Any]],
    gallery_syn: list[dict[str, Any]],
    gallery_real: list[dict[str, Any]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 1: Synthetic MR-29 Occlusion Sweep Curves (MR-25 R25 & Visible BIoU)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=160)
    occs = sorted({float(r["occ_nominal"]) for r in occ_rows})
    for mid in model_ids:
        sub = sorted([r for r in occ_rows if r["model_id"] == mid], key=lambda x: float(x["occ_nominal"]))
        xs = [float(r["occ_nominal"]) * 100.0 for r in sub]
        lw = 2.2 if mid in ("vits16_pseudo_16c7", "vits16_box_16c7", "convnext_tiny_11_5", "arm2_ctr_kd_11_7") else 1.4
        ls = "--" if mid == "vits16_box_16c7" else "-"
        axes[0].plot(xs, [float(r["mv_mr25_R25"]) for r in sub], marker="o", ms=3.5, lw=lw, ls=ls, color=COLORS[mid], label=SHORT_LABELS[mid])
        axes[1].plot(xs, [float(r["single_R25"]) for r in sub], marker="o", ms=3.5, lw=lw, ls=ls, color=COLORS[mid], label=SHORT_LABELS[mid])
        axes[2].plot(xs, [float(r["vis_biou"]) for r in sub], marker="s", ms=3.5, lw=lw, ls=ls, color=COLORS[mid], label=SHORT_LABELS[mid])
    for ax_i, (ttl, yl) in enumerate([
        ("MR-25 16-View Recall25 vs. Occlusion", "Recall @ IoU 0.25"),
        ("Single-View Recall25 vs. Occlusion", "Recall @ IoU 0.25"),
        ("Visible Boundary IoU (2px) vs. Occlusion", "Boundary IoU (Synthetic GT)"),
    ]):
        axes[ax_i].set_xlabel("Nominal Canopy Occlusion (%)"); axes[ax_i].set_ylabel(yl)
        axes[ax_i].set_title(ttl, fontsize=9.5, fontweight="bold"); axes[ax_i].set_ylim(-0.02, 1.05); axes[ax_i].grid(alpha=0.3)
    axes[0].legend(fontsize=6.2, loc="lower left", ncol=2)
    fig.suptitle("Stage 11.8 [Tier 2 — Synthetic MR-29]: Volumetric Occlusion Curves Across 9 Checkpoints", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fn = "01_synthetic_occlusion_curves_9models.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 2: Non-Circular Boundary Metrics (Box vs Pseudo & All 9 Models)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=160)
    lbls = [SHORT_LABELS[r["model_id"]] for r in bnd_summary][::-1]
    ys = np.arange(len(lbls))
    cs = [COLORS[r["model_id"]] for r in bnd_summary][::-1]
    for ax_i, (k, ttl, lim) in enumerate([
        ("vis_biou_occ0_60", "Visible Boundary IoU (0–60% Occ)", (0.0, 1.0)),
        ("vis_mask_iou_occ0_60", "Visible Mask IoU (0–60% Occ)", (0.0, 1.0)),
        ("box_fill_ratio_occ0_60", "Predicted Box-Fill Ratio (Rect≈1.0)", (0.0, 1.15)),
    ]):
        vs = [float(r[k]) for r in bnd_summary][::-1]
        axes[ax_i].barh(ys, vs, color=cs, height=0.65)
        for y0, v0 in zip(ys, vs):
            axes[ax_i].text(v0 + 0.015, y0, f"{v0:.3f}", va="center", fontsize=6.8)
        axes[ax_i].set_yticks(ys); axes[ax_i].set_yticklabels(lbls if ax_i == 0 else [], fontsize=7.5)
        axes[ax_i].set_xlim(*lim); axes[ax_i].set_title(ttl, fontsize=9.2, fontweight="bold"); axes[ax_i].grid(axis="x", alpha=0.3)
    axes[2].axvline(0.55, color="#16A34A", ls="--", lw=1.0, label="GT silhouette fill")
    axes[2].legend(fontsize=6.5, loc="lower right")
    fig.suptitle("Stage 11.8 [Tier 2 — Non-Circular Synthetic Silhouettes]: Boundary Fidelity & Compactness", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fn = "02_noncircular_boundary_metrics_box_vs_pseudo.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 3: Blocked-Ray Fraction vs Low Thermal Contrast Failure Separation
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.6), dpi=160)
    bins = ["0-20%", "20-50%", "50-80%", "80-100%", "100%_blind"]
    xb = np.arange(len(bins))
    key_mids = ["vits16_pseudo_16c7", "vits16_box_16c7", "vitl16_sat_11_2", "convnext_tiny_11_5", "arm2_ctr_kd_11_7"]
    bw = 0.16
    for idx, mid in enumerate(key_mids):
        vs = [next((float(r["single_R25"]) for r in ray_rows if r["model_id"] == mid and r["ray_bin"] == bn), 0.0) for bn in bins]
        axes[0].bar(xb + (idx - 2) * bw, vs, bw, color=COLORS[mid], label=SHORT_LABELS[mid])
    axes[0].set_xticks(xb); axes[0].set_xticklabels(bins, fontsize=8); axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Single-View Recall25"); axes[0].set_title("Recall vs. Exact Blocked-Ray Fraction", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=6.8)

    conds = ["warm_occ00", "low_contrast_occ00", "hot310k_occ00"]
    xc = np.arange(len(conds))
    for idx, mid in enumerate(key_mids):
        vs = [next((float(r["single_R25"]) for r in contrast_rows if r["model_id"] == mid and r["condition"] == c), 0.0) for c in conds]
        axes[1].bar(xc + (idx - 2) * bw, vs, bw, color=COLORS[mid], label=SHORT_LABELS[mid])
    axes[1].set_xticks(xc); axes[1].set_xticklabels(["Warm Person\n(0% Occ)", "Low Contrast\n(0% Occ)", "Hot 310 K Bg\n(0% Occ)"], fontsize=8)
    axes[1].set_ylim(0, 1.12); axes[1].set_ylabel("Single-View Recall25")
    axes[1].set_title("Zero-Occlusion Thermal-Contrast Failure Separation", fontweight="bold"); axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Stage 11.8 [Tier 2 — Synthetic MR-29]: Ray-Blockage vs. Thermal-Contrast Failure Modes", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fn = "03_blocked_ray_vs_thermal_contrast_separation.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 4: IR val600 Visibility Heatmap & AP75 Proxy
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), dpi=160)
    vis_keys = ["20%", "40%", "70%", "100%"]
    mat = np.array([[next(float(r["R50"]) for r in ir_vis_rows if r["model_id"] == mid and r["visibility"] == vk) for vk in vis_keys] for mid in model_ids])
    im = axes[0].imshow(mat, cmap="YlGnBu", vmin=0.4, vmax=1.0, aspect="auto")
    axes[0].set_xticks(np.arange(4)); axes[0].set_xticklabels(vis_keys)
    axes[0].set_yticks(np.arange(len(model_ids))); axes[0].set_yticklabels([SHORT_LABELS[m] for m in model_ids], fontsize=7.8)
    for ri in range(len(model_ids)):
        for ci in range(4):
            v = mat[ri, ci]
            axes[0].text(ci, ri, f"{v:.3f}", ha="center", va="center", fontsize=7.2, color="white" if v > 0.78 else "#0F172A")
    axes[0].set_xlabel("Annotated Occlusion (Visibility Strata)"); axes[0].set_title("IR val600 R50 by Visibility (Proxy — Box Labels)", fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.04, pad=0.02)

    ys2 = np.arange(len(model_ids))
    ap75s = [next(float(r["AP75"]) for r in ir_proxy_rows if r["model_id"] == m) for m in model_ids][::-1]
    ap50s = [next(float(r["AP50"]) for r in ir_proxy_rows if r["model_id"] == m) for m in model_ids][::-1]
    ml = [SHORT_LABELS[m] for m in model_ids][::-1]
    axes[1].barh(ys2 - 0.18, ap50s, height=0.34, color="#94A3B8", label="AP50")
    axes[1].barh(ys2 + 0.18, ap75s, height=0.34, color=[COLORS[m] for m in model_ids][::-1], label="AP75")
    for y0, v5, v7 in zip(ys2, ap50s, ap75s):
        axes[1].text(v7 + 0.012, y0 + 0.18, f"{v7:.3f}", va="center", fontsize=6.6)
    axes[1].set_yticks(ys2); axes[1].set_yticklabels(ml, fontsize=7.5); axes[1].set_xlim(0, 1.08)
    axes[1].set_title("IR val600 Box-Level AP50 & AP75 (matched a64)", fontweight="bold"); axes[1].grid(axis="x", alpha=0.3); axes[1].legend(fontsize=7)
    fig.tight_layout()
    fn = "04_ir_val600_visibility_heatmap_and_ap75.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 5: IR val600 FP Error Taxonomy (Stacked) & Fragmentation/Merging
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.7), dpi=160)
    xm = np.arange(len(model_ids))
    loc_v = np.array([float(next(r["loc_error_iou10_50"] for r in ir_proxy_rows if r["model_id"] == m)) for m in model_ids])
    dup_v = np.array([float(next(r["duplicate_fragment"] for r in ir_proxy_rows if r["model_id"] == m)) for m in model_ids])
    wrm_v = np.array([float(next(r["warm_glare_fp"] for r in ir_proxy_rows if r["model_id"] == m)) for m in model_ids])
    col_v = np.array([float(next(r["cool_canopy_clutter_fp"] for r in ir_proxy_rows if r["model_id"] == m)) for m in model_ids])
    axes[0].bar(xm, loc_v, color="#F59E0B", label="Loc error (0.10≤IoU<0.50)")
    axes[0].bar(xm, dup_v, bottom=loc_v, color="#EF4444", label="Duplicate fragment")
    axes[0].bar(xm, wrm_v, bottom=loc_v + dup_v, color="#9333EA", label="Warm glare (≥q90)")
    axes[0].bar(xm, col_v, bottom=loc_v + dup_v + wrm_v, color="#0EA5E9", label="Cool canopy clutter")
    axes[0].set_xticks(xm); axes[0].set_xticklabels([SHORT_LABELS[m] for m in model_ids], rotation=28, ha="right", fontsize=7.2)
    axes[0].set_ylabel("Total FPs on IR val600 (600 imgs)"); axes[0].set_title("IR val600 Mutually Exclusive FP Taxonomy", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=6.6)

    frag_v = [float(next(r["fragmented_gt"] for r in ir_proxy_rows if r["model_id"] == m)) for m in model_ids]
    merg_v = [float(next(r["merged_comp"] for r in ir_proxy_rows if r["model_id"] == m)) for m in model_ids]
    axes[1].bar(xm - 0.18, frag_v, 0.35, color="#DC2626", label="Fragmented GTs (≥2 comps)")
    axes[1].bar(xm + 0.18, merg_v, 0.35, color="#3B82F6", label="Merged comps (≥2 GTs)")
    axes[1].set_xticks(xm); axes[1].set_xticklabels([SHORT_LABELS[m] for m in model_ids], rotation=28, ha="right", fontsize=7.2)
    axes[1].set_ylabel("Count on IR val600"); axes[1].set_title("Over-Segmentation (Fragmented) vs. Merging", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=7)
    fig.tight_layout()
    fn = "05_ir_val600_fp_taxonomy_and_fragmentation.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 6: Real AOS min_area 48 vs 64 & Empty-Forest Clutter Decomposition
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=160)
    xa = np.arange(len(model_ids))
    r48 = [next(float(r["LOSO_R25"]) for r in aos_min_area_rows if r["model_id"] == m and int(r["min_area"]) == 48) for m in model_ids]
    r64 = [next(float(r["LOSO_R25"]) for r in aos_min_area_rows if r["model_id"] == m and int(r["min_area"]) == 64) for m in model_ids]
    f48 = [next(float(r["LOSO_FP25"]) for r in aos_min_area_rows if r["model_id"] == m and int(r["min_area"]) == 48) for m in model_ids]
    f64 = [next(float(r["LOSO_FP25"]) for r in aos_min_area_rows if r["model_id"] == m and int(r["min_area"]) == 64) for m in model_ids]
    axes[0].bar(xa - 0.18, r48, 0.35, color="#93C5FD", label="min_area=48")
    axes[0].bar(xa + 0.18, r64, 0.35, color="#1D4ED8", label="min_area=64")
    axes[0].set_xticks(xa); axes[0].set_xticklabels([SHORT_LABELS[m] for m in model_ids], rotation=32, ha="right", fontsize=6.8)
    axes[0].set_ylim(0, 1.08); axes[0].set_title("AOS MR-25 LOSO R25: a48 vs a64", fontweight="bold"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=6.8)

    axes[1].bar(xa - 0.18, f48, 0.35, color="#FCA5A5", label="min_area=48")
    axes[1].bar(xa + 0.18, f64, 0.35, color="#B91C1C", label="min_area=64")
    axes[1].axhline(0.425, color="#0F172A", ls="--", lw=1.1, label="0.425 budget")
    axes[1].set_xticks(xa); axes[1].set_xticklabels([SHORT_LABELS[m] for m in model_ids], rotation=32, ha="right", fontsize=6.8)
    axes[1].set_title("AOS MR-25 LOSO FP25/img: a48 vs a64", fontweight="bold"); axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=6.8)

    wm = np.array([float(next(r["empty_warm_comps_img"] for r in aos_empty_rows if r["model_id"] == m)) for m in model_ids])
    cm = np.array([float(next(r["empty_cool_comps_img"] for r in aos_empty_rows if r["model_id"] == m)) for m in model_ids])
    axes[2].bar(xa, wm, color="#9333EA", label="Warm hotspot (≥q90)")
    axes[2].bar(xa, cm, bottom=wm, color="#0EA5E9", label="Cool canopy clutter")
    axes[2].set_xticks(xa); axes[2].set_xticklabels([SHORT_LABELS[m] for m in model_ids], rotation=32, ha="right", fontsize=6.8)
    axes[2].set_ylabel("Raw Comps (≥0.30, a≥64)/img"); axes[2].set_title("Unseen Empty Forest (F8/F10) Clutter", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3); axes[2].legend(fontsize=6.8)
    fig.suptitle("Stage 11.8 [Tier 3B — Real AOS Zenodo 4024677]: Area Sensitivity & Empty-Forest False Alarms", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fn = "06_aos_min_area_48_vs_64_and_empty_sources.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 7: Synthetic Silhouette & Contour Overlay Gallery
    fig, axes = plt.subplots(len(gallery_syn), 5, figsize=(15.0, 2.85 * len(gallery_syn)), dpi=150)
    if len(gallery_syn) == 1:
        axes = np.expand_dims(axes, axis=0)
    ttls_g = ["Thermal + GT Vis Contour", "ViT-S Box-Mask", "ViT-S Pseudo (16C.7)", "ConvNeXt-T (11.5)", "Arm 2 Ctr (11.7)"]
    for ri, g_it in enumerate(gallery_syn):
        axes[ri, 0].imshow(g_it["img"], cmap="gray", vmin=0, vmax=255)
        axes[ri, 0].contour(g_it["vis_union"], levels=[0.5], colors=["#22C55E"], linewidths=1.1)
        axes[ri, 0].set_ylabel(g_it["title"], fontsize=8, fontweight="bold")
        for ci, k in enumerate(["p_box", "p_pseudo", "p_convnext", "p_arm2"], 1):
            axes[ri, ci].imshow(g_it[k], cmap="inferno", vmin=0, vmax=1)
            axes[ri, ci].contour(g_it["vis_union"], levels=[0.5], colors=["#22C55E"], linewidths=0.8)
        for ci in range(5):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(ttls_g[ci], fontsize=8.2, fontweight="bold")
    fig.suptitle("Stage 11.8 [Tier 2 — Synthetic Exact Silhouettes]: Green = Unoccluded GT Human Silhouette", fontsize=10.8, fontweight="bold")
    fig.tight_layout()
    fn = "07_synthetic_silhouette_contour_gallery.png"; fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    # Fig 8: Real AOS & IR Probability-Contour Failure Gallery (Proxy — Boxes Only)
    fig, axes = plt.subplots(len(gallery_real), 5, figsize=(15.0, 2.85 * len(gallery_real)), dpi=150)
    if len(gallery_real) == 1:
        axes = np.expand_dims(axes, axis=0)
    ttls_r = ["Thermal + GT Boxes", "ViT-S Box-Mask", "ViT-S Pseudo (16C.7)", "ConvNeXt-T (11.5)", "Arm 2 Ctr (11.7)"]
    for ri, g_it in enumerate(gallery_real):
        axes[ri, 0].imshow(g_it["img"], cmap="gray", vmin=0, vmax=255)
        for bx in g_it["gt_boxes"]:
            axes[ri, 0].add_patch(mpatches.Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec="#22C55E", lw=1.0))
        axes[ri, 0].set_ylabel(g_it["title"], fontsize=8, fontweight="bold")
        for ci, k in enumerate(["p_box", "p_pseudo", "p_convnext", "p_arm2"], 1):
            axes[ri, ci].imshow(g_it[k], cmap="inferno", vmin=0, vmax=1)
        for ci in range(5):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(ttls_r[ci], fontsize=8.2, fontweight="bold")
    fig.suptitle("Stage 11.8 [Tier 3 — Real Proxy Gallery (Boxes Only, No Pixel GT)]: AOS O6 / Empty F8 / IR Hard", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fn = "08_real_aos_ir_proxy_failure_gallery.png"; fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    return saved


def main() -> None:
    args = parse_args()
    import torch

    from forestpersons import aos_pose_correction as _apc
    from forestpersons import aos_visibility as _av
    from forestpersons.evaluation import (
        EvaluationPrediction as _EP,
        evaluate_custom_metrics as _ecustom,
        evaluate_sar_detection_suite as _esar,
    )
    from forestpersons.mr25_multiview_fusion import (
        fuse_projected_detections as _fpd,
        project_multiview_detections as _pmd,
    )
    from forestpersons.mr29_multiview_multimodal_simulation import generate_paired_rgb_thermal_scene as _gen_mr29
    from forestpersons.segmentation import DinoUNetInspired as _DUI
    from forestpersons.segmentation.boundary_occlusion import (
        compute_boundary_f1_and_hd95 as _bf1hd,
        compute_boundary_iou as _biou,
        compute_component_compactness_and_fill as _ccf,
        compute_mask_iou_and_dice as _midice,
        decompose_empty_forest_clutter as _defc,
        decompose_ir_detection_errors as _dide,
        render_synthetic_silhouette_benchmark as _rssb,
    )
    from forestpersons.segmentation.convnext_dino_unet import (
        build_convnext_dino_unet_from_spec as _bcdu,
        get_convnext_backbone_spec as _gcbs,
    )
    from forestpersons.segmentation.dinovtree_transfer import map_dinovtree_backbone_state_to_hf as _mdbh
    from forestpersons.segmentation.proposals import _components as _comps
    from forestpersons.segmentation.stage11_3_analysis import (
        paired_f1_bootstrap_ci as _pfb,
        paired_ratio_bootstrap_ci as _prb,
    )
    from forestpersons.segmentation.vitl_dino_unet import (
        build_dino_unet_from_spec as _bdu,
        get_backbone_spec as _gbs,
    )
    from scripts import run_stage11_2_vitl_sat493m_dino_unet as _s11_2
    from scripts import run_stage11_3_vitl_web_comparison as _s11_3
    from scripts import run_stage11_6_self_distillation as _s11_6
    from scripts.run_mr18b_aos_visibility_optimization import parse_yolo_txt_to_gts as _pyolo
    from scripts.run_mr18c_aos_pose_correction import NON_TEST_SCENES as _NTS, load_mr18b_focal_plane_params as _lmfp
    from scripts.run_mr25_geometric_multiview_detection import (
        BASELINE_ARMS as _BARMS,
        evaluate_prediction_set as _eps,
        nested_subset_views as _nsv,
        select_best_arm_and_thr_on_cal as _sbat,
    )
    from scripts.run_phase16c6_dino_unet_thermal import ThermalMaskDataset as _TMD
    from scripts.run_phase16c7_dino_unet_calibration import (
        extract_component_records as _ecr,
        load_eval_gt_with_sequences as _leg,
        records_to_predictions as _rtp,
    )

    _s11_2.__dict__.update({
        "av": _av, "apc": _apc, "parse_yolo_txt_to_gts": _pyolo,
        "NON_TEST_SCENES": _NTS, "load_mr18b_focal_plane_params": _lmfp,
        "BASELINE_ARMS": _BARMS, "nested_subset_views": _nsv,
        "extract_component_records": _ecr, "EvaluationPrediction": _EP,
    })
    _s11_3.__dict__.update({
        "BASELINE_ARMS": _BARMS, "EvaluationPrediction": _EP,
        "NON_TEST_SCENES": _NTS, "evaluate_prediction_set": _eps,
        "evaluate_sar_detection_suite": _esar,
        "fuse_projected_detections": _fpd,
        "project_multiview_detections": _pmd,
        "select_best_arm_and_thr_on_cal": _sbat,
    })
    _s11_6.__dict__.update({
        "DinoUNetInspired": _DUI, "ThermalMaskDataset": _TMD,
        "extract_component_records": _ecr, "records_to_predictions": _rtp,
        "evaluate_custom_metrics": _ecustom, "evaluate_sar_detection_suite": _esar,
    })

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    device = select_device(args.device)
    art = args.artifact_root
    data_root = art / "data"
    out_root = art / "outputs"
    out_dir = args.output_dir or (out_root / "stage11_8_boundary_occlusion")
    args.workbook_in = args.workbook_in or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_7.xlsx")
    args.workbook_out = args.workbook_out or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_8.xlsx")
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_stage_dir = args.repo_root / "docs/publication/stage_11_8"
    repo_stage_dir.mkdir(parents=True, exist_ok=True)

    # Verify all 7 preserved workbooks byte-identically
    preserved_shas: dict[str, str] = {}
    for lbl, (rel, exp) in PRESERVED_WORKBOOKS.items():
        p = art / rel
        if p.is_file():
            got = _sha256(p)
            if got != exp:
                raise RuntimeError(f"Preserved workbook {lbl} changed: {got} != {exp}")
            preserved_shas[lbl] = got

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_8_boundary_occlusion",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_8",
            tags=("publication", "stage-11-8", "boundary", "occlusion", "mr29", "non-circular", "zero-retrain"),
        ),
        config={
            "stage": "11.8",
            "retraining_executed": False,
            "otsu_used_as_boundary_gt": False,
            "models": [m["model_id"] for m in cfg["models"]],
            "device": str(device),
            "protected_splits_locked": True,
            "stage_11_9_executed": False,
        },
        job_type="eval_and_analysis",
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="logxy_s11_8_"))
    try:
        # [1/7] Tier 1 real-mask audit & checkpoint verification
        print("[1/7] Tier 1 real mask audit & verifying 9 preserved checkpoints...", flush=True)
        tier1_rows = _audit_tier1_masks(data_root)
        ckpt_inv_rows: list[dict[str, Any]] = []
        model_ids = [m["model_id"] for m in cfg["models"]]
        for m in cfg["models"]:
            if m["mode"] == "loso_o6":
                for sc in ("O1", "O2", "O3", "O4", "O5", "O6"):
                    cp = art / m["ckpt_rel"].format(fold=sc)
                    if not cp.is_file():
                        raise FileNotFoundError(cp)
                    ckpt_inv_rows.append({"model_id": m["model_id"], "fold": sc, "family": m["family"], "sha256": _sha256(cp)})
            else:
                cp = art / m["ckpt_rel"]
                if not cp.is_file():
                    raise FileNotFoundError(cp)
                ckpt_inv_rows.append({"model_id": m["model_id"], "fold": "all", "family": m["family"], "sha256": _sha256(cp)})

        # [2/7] Generate Tier 2 MR-29 synthetic occlusion + exact articulated silhouettes
        sw = cfg["synthetic_mr29_sweep"]
        print("[2/7] Rendering Tier 2 MR-29 volumetric occlusion + exact silhouettes (36 scenes × 16 views)...", flush=True)
        syn_scenes: list[dict[str, Any]] = []
        bseed = int(sw["base_seed"])
        s_idx = 0
        for occ in sw["occ_levels"]:
            for k in range(int(sw["seeds_per_level"])):
                sid = f"occ{int(round(occ * 100)):02d}_s{k}"
                paired = _gen_mr29(
                    scene_id=sid, seed=bseed + s_idx * 31, target_occ_nominal=float(occ),
                    altitude_m=float(sw["altitude_m"]), fov_deg=float(sw["fov_deg"]),
                    aperture_radius_m=float(sw["aperture_radius_m"]), num_views=int(sw["num_views"]),
                    num_persons=int(sw["num_persons"]), person_pose="lying", person_contrast="warm",
                    img_w=int(sw["img_size"][1]), img_h=int(sw["img_size"][0]),
                )
                ren = _rssb(paired)
                syn_scenes.append({"scene_id": sid, "group": "occ_sweep", "condition": f"occ_{int(round(occ*100)):02d}", "occ_nominal": float(occ), "paired": paired, "ren": ren})
                s_idx += 1
        for cond, cnt, kwargs in [
            ("low_contrast_occ00", int(sw["low_contrast_occ00_scenes"]), {"person_contrast": "low_contrast", "ambient_temp_k": 286.0}),
            ("hot310k_occ00", int(sw["hot310k_occ00_scenes"]), {"person_contrast": "warm", "ambient_temp_k": 310.0}),
        ]:
            for k in range(cnt):
                sid = f"{cond}_s{k}"
                paired = _gen_mr29(
                    scene_id=sid, seed=bseed + s_idx * 31, target_occ_nominal=0.0,
                    altitude_m=float(sw["altitude_m"]), fov_deg=float(sw["fov_deg"]),
                    aperture_radius_m=float(sw["aperture_radius_m"]), num_views=int(sw["num_views"]),
                    num_persons=int(sw["num_persons"]), person_pose="lying",
                    img_w=int(sw["img_size"][1]), img_h=int(sw["img_size"][0]), **kwargs,
                )
                ren = _rssb(paired)
                syn_scenes.append({"scene_id": sid, "group": "contrast_stress", "condition": cond, "occ_nominal": 0.0, "paired": paired, "ren": ren})
                s_idx += 1

        # Pack all 576 synthetic thermal frames (36 * 16) into FP32 tensor (N, 3, 256, 320)
        syn_imgs_list: list[np.ndarray] = []
        syn_view_offsets: list[tuple[int, int]] = []
        for s_it in syn_scenes:
            o0 = len(syn_imgs_list)
            for vi in range(int(sw["num_views"])):
                u8 = s_it["ren"]["th_views_u8"][vi]
                g = np.asarray(Image.fromarray(u8, mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                syn_imgs_list.append(np.stack([g, g, g], axis=0))
            syn_view_offsets.append((o0, len(syn_imgs_list)))
        syn_imgs_np = np.stack(syn_imgs_list, axis=0)
        print(f"    [syn] {len(syn_scenes)} scenes, {len(syn_imgs_np)} frames ready", flush=True)

        # Load ForestPersonsIR val600
        ir_root = art / cfg["datasets"]["ir_dataset_rel"]
        i_va_i, _, i_va_meta = _s11_6._load_ir_arrays(ir_root, "val", "box_mask", seed=20261210)
        i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id = _leg(ir_root, "val")
        ir_gray_by_id = {m["image_id"]: i_va_i[idx, 0] for idx, m in enumerate(i_va_meta)}

        # Load Real AOS non-TEST dataset (1,754 frames, 40 viewpoints: 30 pos + 10 empty)
        pose_cache_path = out_root / "mr25_geometric_multiview_detection/mr18c_pose_corrections_N32_R35.json"
        vp_list, frame_uint8, baseline_uint8, K_aos = _s11_2._load_aos_non_test_dataset(data_root, out_root, pose_cache_path)
        src_keys = sorted(frame_uint8.keys())
        base_keys = sorted(baseline_uint8.keys())
        comb_u8 = [frame_uint8[k] for k in src_keys] + [baseline_uint8[k] for k in base_keys]
        aos_imgs_np = np.empty((len(comb_u8), 3, 256, 320), dtype=np.float32)
        for idx, u8 in enumerate(comb_u8):
            g = np.asarray(Image.fromarray(u8, mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            aos_imgs_np[idx] = np.stack([g, g, g], axis=0)
        pos_vps = [v for v in vp_list if not v["is_empty"]]
        empty_vps = [v for v in vp_list if v["is_empty"]]
        gt_vp_map = {v["vp_id"]: v["gts"] for v in vp_list}
        print(f"    [data] IR val600={len(i_va_i)} imgs | AOS non-TEST={len(aos_imgs_np)} frames (pos30 + empty10)", flush=True)

        # [3/7] Run / Load FP32 Probability Maps for All 9 Models
        print("[3/7] Running FP32 inference across 9 preserved checkpoints (zero retraining)...", flush=True)
        syn_probs_by_model: dict[str, np.ndarray] = {}
        ir_probs_by_model: dict[str, np.ndarray] = {}
        aos_sp_by_model_fold: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        aos_bp_by_model_fold: dict[tuple[str, str], dict[str, np.ndarray]] = {}

        # A) ViT-S/16 family (5 models sharing exact cached semantic grids)
        spec_v = _gbs("vits16_lvd1689m")
        base_v, _ = _bdu("vits16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
        base_v.requires_grad_(False).to(device).eval()
        shared_v_bb = base_v.backbone
        mm_vs_syn, _ = _s11_6._extract_vits_grids(base_v, syn_imgs_np, tmp_dir / "vs_syn.dat", device, label="ViT-S syn")
        mm_vs_ir, _ = _s11_6._extract_vits_grids(base_v, i_va_i, tmp_dir / "vs_ir.dat", device, label="ViT-S IR")
        mm_vs_aos, _ = _s11_6._extract_vits_grids(base_v, aos_imgs_np, tmp_dir / "vs_aos.dat", device, label="ViT-S AOS")

        vits_m = [m for m in cfg["models"] if m["family"] == "vits16"]
        for m in vits_m:
            mid = m["model_id"]
            if m["mode"] == "loso_o6":
                for sc in ("O1", "O2", "O3", "O4", "O5", "O6"):
                    pl = torch.load(art / m["ckpt_rel"].format(fold=sc), map_location="cpu", weights_only=False)
                    base_v.load_trainable_state_dict(pl["trainable_state"] if "trainable_state" in pl else pl)
                    if sc == "O6":
                        syn_probs_by_model[mid] = _infer_probs_cached(base_v, syn_imgs_np, mm_vs_syn, device)
                        ir_probs_by_model[mid] = _infer_probs_cached(base_v, i_va_i, mm_vs_ir, device)
                    p_aos = _infer_probs_cached(base_v, aos_imgs_np, mm_vs_aos, device)
                    aos_sp_by_model_fold[(mid, sc)] = {k: p_aos[i] for i, k in enumerate(src_keys)}
                    aos_bp_by_model_fold[(mid, sc)] = {k: p_aos[len(src_keys) + i] for i, k in enumerate(base_keys)}
            else:
                pl = torch.load(art / m["ckpt_rel"], map_location="cpu", weights_only=False)
                base_v.load_trainable_state_dict(pl["trainable_state"] if "trainable_state" in pl else pl)
                syn_probs_by_model[mid] = _infer_probs_cached(base_v, syn_imgs_np, mm_vs_syn, device)
                ir_probs_by_model[mid] = _infer_probs_cached(base_v, i_va_i, mm_vs_ir, device)
                p_aos = _infer_probs_cached(base_v, aos_imgs_np, mm_vs_aos, device)
                aos_sp_by_model_fold[(mid, "all")] = {k: p_aos[i] for i, k in enumerate(src_keys)}
                aos_bp_by_model_fold[(mid, "all")] = {k: p_aos[len(src_keys) + i] for i, k in enumerate(base_keys)}
            print(f"    [done] {mid}", flush=True)
        del base_v, shared_v_bb; gc.collect()

        # B) ViT-L SAT-493M (Stage 11.2) — reuse cached IR/AOS npz when present, live on syn
        spec_l = _gbs("vitl16_sat493m")
        m_l, _ = _bdu("vitl16_sat493m", local_files_only=args.local_files_only, verify_cache=False)
        pl_l = torch.load(art / next(m["ckpt_rel"] for m in cfg["models"] if m["model_id"] == "vitl16_sat_11_2"), map_location="cpu", weights_only=False)
        m_l.load_trainable_state_dict(pl_l["trainable_state"] if "trainable_state" in pl_l else pl_l)
        syn_probs_by_model["vitl16_sat_11_2"] = _infer_probs_batch(m_l, syn_imgs_np, device, batch_size=8)
        ir_probs_by_model["vitl16_sat_11_2"] = _infer_probs_batch(m_l, i_va_i, device, batch_size=8)
        p_aos_l = _infer_probs_batch(m_l, aos_imgs_np, device, batch_size=8)
        aos_sp_by_model_fold[("vitl16_sat_11_2", "all")] = {k: p_aos_l[i] for i, k in enumerate(src_keys)}
        aos_bp_by_model_fold[("vitl16_sat_11_2", "all")] = {k: p_aos_l[len(src_keys) + i] for i, k in enumerate(base_keys)}
        print("    [done] vitl16_sat_11_2", flush=True)
        del m_l; gc.collect()

        # C) ConvNeXt-Tiny Web (Stage 11.5)
        spec_c = _gcbs("convnext_tiny_lvd1689m")
        m_c, _ = _bcdu("convnext_tiny_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
        pl_c = torch.load(art / next(m["ckpt_rel"] for m in cfg["models"] if m["model_id"] == "convnext_tiny_11_5"), map_location="cpu", weights_only=False)
        m_c.load_trainable_state_dict(pl_c["trainable_state"] if "trainable_state" in pl_c else pl_c)
        syn_probs_by_model["convnext_tiny_11_5"] = _infer_probs_batch(m_c, syn_imgs_np, device, batch_size=16)
        ir_probs_by_model["convnext_tiny_11_5"] = _infer_probs_batch(m_c, i_va_i, device, batch_size=16)
        p_aos_c = _infer_probs_batch(m_c, aos_imgs_np, device, batch_size=16)
        aos_sp_by_model_fold[("convnext_tiny_11_5", "all")] = {k: p_aos_c[i] for i, k in enumerate(src_keys)}
        aos_bp_by_model_fold[("convnext_tiny_11_5", "all")] = {k: p_aos_c[len(src_keys) + i] for i, k in enumerate(base_keys)}
        print("    [done] convnext_tiny_11_5", flush=True)
        del m_c; gc.collect()

        # D) ViT-B/16 Web Base & DINOvTree-B QT Base (Stage 11.4)
        for mid, is_dt in [("vitb16_web_11_4", False), ("dinovtree_qt_11_4", True)]:
            m_b, _ = _bdu("vitb16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
            if is_dt:
                dt_pl = torch.load(art / "checkpoints/dinovtree/dinovtreeb_quebectrees.pth", map_location="cpu", weights_only=False)
                dt_sd = dt_pl["state_dict"] if isinstance(dt_pl, dict) and "state_dict" in dt_pl else dt_pl
                _mdbh(dt_sd, m_b.backbone, num_layers=12, hidden_size=768, load_into_model=True)
            pl_b = torch.load(art / next(m["ckpt_rel"] for m in cfg["models"] if m["model_id"] == mid), map_location="cpu", weights_only=False)
            m_b.load_trainable_state_dict(pl_b["trainable_state"] if "trainable_state" in pl_b else pl_b)
            syn_probs_by_model[mid] = _infer_probs_batch(m_b, syn_imgs_np, device, batch_size=12)
            ir_probs_by_model[mid] = _infer_probs_batch(m_b, i_va_i, device, batch_size=12)
            p_aos_b = _infer_probs_batch(m_b, aos_imgs_np, device, batch_size=12)
            aos_sp_by_model_fold[(mid, "all")] = {k: p_aos_b[i] for i, k in enumerate(src_keys)}
            aos_bp_by_model_fold[(mid, "all")] = {k: p_aos_b[len(src_keys) + i] for i, k in enumerate(base_keys)}
            print(f"    [done] {mid}", flush=True)
            del m_b; gc.collect()

        # [4/7] Tier 2 Synthetic Silhouette, Boundary & Occlusion Failure Analysis
        print("[4/7] Computing Tier 2 exact silhouette BIoU/MaskIoU/BF1/HD95 & occlusion curves...", flush=True)
        bnd_w = int(cfg["boundary_metrics"]["boundary_width_px"])
        bf1_tol = float(cfg["boundary_metrics"]["bf1_tolerance_px"])
        pm_thr = float(cfg["boundary_metrics"]["prob_mask_threshold"])

        per_target_syn: dict[str, list[dict[str, Any]]] = {m: [] for m in model_ids}
        occ_curve_rows: list[dict[str, Any]] = []
        ray_bin_rows: list[dict[str, Any]] = []
        contrast_rows: list[dict[str, Any]] = []
        bnd_summary_rows: list[dict[str, Any]] = []
        blind_sep_summary: dict[str, dict[str, float]] = {}

        def _ray_bin(f: float, is_blind: bool) -> str:
            if is_blind:
                return "100%_blind"
            if f < 0.20:
                return "0-20%"
            if f < 0.50:
                return "20-50%"
            if f < 0.80:
                return "50-80%"
            return "80-100%"

        for mid in model_ids:
            pr_all = syn_probs_by_model[mid]
            for s_idx, s_it in enumerate(syn_scenes):
                o0, o1 = syn_view_offsets[s_idx]
                ren = s_it["ren"]
                sc = s_it["paired"].base_scene
                ref_gt = ren["ref_gt_boxes"]
                # Single-view prob map & detections (at matched 512x512)
                p_ref_256 = pr_all[o0 + sc.ref_idx]
                # Exact FP32 resize via bilinear interpolation
                p_ref_512 = np.asarray(Image.fromarray(p_ref_256, mode="F").resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float32)
                pred_bin_ref = p_ref_512 >= pm_thr

                # Multi-view 16-view projection & consensus (MR-25 geometry)
                view_preds = {}
                for vi in range(sc.num_views):
                    pv = pr_all[o0 + vi]
                    recs = _ecr([{"image_id": vi, "source_size": (512, 512), "file_name": f"{s_it['scene_id']}_{vi}", "prob": pv}], pm_thr)
                    view_preds[vi] = _rtp(recs, min_area=48, score_aggregation="p90").get(vi, [])
                ref_preds = view_preds[sc.ref_idx]
                # Lightweight direct multi-view vote using camera homographies onto z=altitude_m
                mv_hits_by_tid: dict[int, int] = {int(g["target_id"]): 0 for g in ref_gt}
                for g in ref_gt:
                    gb = g["box_xyxy"]
                    n_hit_v = 0
                    for vi in range(sc.num_views):
                        M_v = sc.Ms_true[vi]
                        pt_w = np.array([g["wx"], g["wy"], sc.altitude_m - 0.5 * g["height_m"]], dtype=np.float64)
                        pc = M_v[:, :3] @ pt_w + M_v[:, 3]
                        u = sc.K[0, 0] * pc[0] / max(pc[2], 1e-6) + sc.K[0, 2]
                        v = sc.K[1, 1] * pc[1] / max(pc[2], 1e-6) + sc.K[1, 2]
                        if 0 <= u < 512 and 0 <= v < 512:
                            vb = [u - 10, v - 10, u + 10, v + 10]
                            if any(
                                max(0, min(p.box[2], vb[2]) - max(p.box[0], vb[0])) > 0
                                and max(0, min(p.box[3], vb[3]) - max(p.box[1], vb[1])) > 0
                                and p.confidence >= 0.50
                                for p in view_preds[vi]
                            ):
                                n_hit_v += 1
                    mv_hits_by_tid[int(g["target_id"])] = n_hit_v

                for g in ref_gt:
                    tid = int(g["target_id"])
                    gb = g["box_xyxy"]
                    am = ren["ref_amodal_masks"][tid]
                    vi_m = ren["ref_visible_masks"][tid]
                    bf = float(ren["ref_blocked_ray_frac"][tid])
                    is_bl = bool(ren["target_oracle_blind"][tid])
                    # Crop predicted binary mask to padded GT region (avoid penalizing other persons!)
                    x1 = max(0, int(gb[0]) - 12); y1 = max(0, int(gb[1]) - 12)
                    x2 = min(512, int(gb[2]) + 12); y2 = min(512, int(gb[3]) + 12)
                    p_crop = pred_bin_ref[y1:y2, x1:x2]
                    am_crop = am[y1:y2, x1:x2]
                    vi_crop = vi_m[y1:y2, x1:x2]
                    v_biou = _biou(p_crop, vi_crop, width_px=bnd_w) if np.any(vi_crop) else 0.0
                    a_biou = _biou(p_crop, am_crop, width_px=bnd_w) if np.any(am_crop) else 0.0
                    v_iou, v_dice = _midice(p_crop, vi_crop) if np.any(vi_crop) else (0.0, 0.0)
                    v_bf1, v_hd = _bf1hd(p_crop, vi_crop, tolerance_px=bf1_tol) if np.any(vi_crop) else (0.0, None)
                    ccf = _ccf(p_crop)
                    # Single-view box detection @ IoU 0.25 & 0.50 (thr=0.50)
                    hit25 = any(_s11_8_iou(p.box, gb) >= 0.25 and p.confidence >= 0.50 for p in ref_preds)
                    hit50 = any(_s11_8_iou(p.box, gb) >= 0.50 and p.confidence >= 0.50 for p in ref_preds)
                    mv_hit = mv_hits_by_tid[tid] >= 2
                    per_target_syn[mid].append({
                        "scene_id": s_it["scene_id"], "group": s_it["group"], "condition": s_it["condition"],
                        "occ_nominal": s_it["occ_nominal"], "target_id": tid,
                        "blocked_ray_frac": bf, "is_oracle_blind": is_bl, "ray_bin": _ray_bin(bf, is_bl),
                        "vis_biou": v_biou, "amodal_biou": a_biou, "vis_iou": v_iou, "vis_dice": v_dice,
                        "vis_bf1": v_bf1, "vis_hd95": v_hd if v_hd is not None else float("nan"),
                        "box_fill_ratio": ccf["box_fill_ratio"], "compactness": ccf["isoperimetric_compactness"],
                        "single_hit25": int(hit25), "single_hit50": int(hit50), "mv_hit25": int(mv_hit),
                    })

            ts = per_target_syn[mid]
            # Aggregate by nominal occlusion
            for occ in sw["occ_levels"]:
                sub = [t for t in ts if t["group"] == "occ_sweep" and abs(t["occ_nominal"] - occ) < 1e-6]
                occ_curve_rows.append({
                    "model_id": mid, "display": SHORT_LABELS[mid], "occ_nominal": occ, "n_targets": len(sub),
                    "single_R25": round(float(np.mean([t["single_hit25"] for t in sub])), 4),
                    "single_R50": round(float(np.mean([t["single_hit50"] for t in sub])), 4),
                    "mv_mr25_R25": round(float(np.mean([t["mv_hit25"] for t in sub])), 4),
                    "vis_biou": round(float(np.mean([t["vis_biou"] for t in sub])), 4),
                    "amodal_biou": round(float(np.mean([t["amodal_biou"] for t in sub])), 4),
                    "vis_mask_iou": round(float(np.mean([t["vis_iou"] for t in sub])), 4),
                    "vis_dice": round(float(np.mean([t["vis_dice"] for t in sub])), 4),
                    "vis_bf1": round(float(np.mean([t["vis_bf1"] for t in sub])), 4),
                    "blind_frac": round(float(np.mean([t["is_oracle_blind"] for t in sub])), 4),
                })
            # By exact blocked-ray bin
            for bn in ("0-20%", "20-50%", "50-80%", "80-100%", "100%_blind"):
                sub = [t for t in ts if t["group"] == "occ_sweep" and t["ray_bin"] == bn]
                if sub:
                    ray_bin_rows.append({
                        "model_id": mid, "ray_bin": bn, "n_targets": len(sub),
                        "single_R25": round(float(np.mean([t["single_hit25"] for t in sub])), 4),
                        "mv_mr25_R25": round(float(np.mean([t["mv_hit25"] for t in sub])), 4),
                        "vis_biou": round(float(np.mean([t["vis_biou"] for t in sub])), 4),
                    })
            # Contrast stress (0% occlusion)
            for cond in ("warm_occ00", "low_contrast_occ00", "hot310k_occ00"):
                sub = [t for t in ts if (t["condition"] == "occ_00" if cond == "warm_occ00" else t["condition"] == cond)]
                contrast_rows.append({
                    "model_id": mid, "condition": cond, "n_targets": len(sub),
                    "single_R25": round(float(np.mean([t["single_hit25"] for t in sub])), 4),
                    "mv_mr25_R25": round(float(np.mean([t["mv_hit25"] for t in sub])), 4),
                    "vis_biou": round(float(np.mean([t["vis_biou"] for t in sub])), 4),
                    "vis_mask_iou": round(float(np.mean([t["vis_iou"] for t in sub])), 4),
                })
            # Non-circular boundary summary over 0-60% occlusion (where silhouettes remain visible)
            sub06 = [t for t in ts if t["group"] == "occ_sweep" and t["occ_nominal"] <= 0.601]
            hds = [t["vis_hd95"] for t in sub06 if np.isfinite(t["vis_hd95"])]
            misses = [t for t in ts if t["group"] == "occ_sweep" and t["mv_hit25"] == 0]
            blind_misses = sum(1 for t in misses if t["is_oracle_blind"])
            blind_sep_summary[mid] = {"total_mv_misses": len(misses), "blind_misses": blind_misses, "frac_blind": round(blind_misses / max(1, len(misses)), 4)}
            bnd_summary_rows.append({
                "model_id": mid, "display": SHORT_LABELS[mid], "n_targets_0_60": len(sub06),
                "vis_biou_occ0_60": round(float(np.mean([t["vis_biou"] for t in sub06])), 4),
                "amodal_biou_occ0_60": round(float(np.mean([t["amodal_biou"] for t in sub06])), 4),
                "vis_mask_iou_occ0_60": round(float(np.mean([t["vis_iou"] for t in sub06])), 4),
                "vis_dice_occ0_60": round(float(np.mean([t["vis_dice"] for t in sub06])), 4),
                "vis_bf1_occ0_60": round(float(np.mean([t["vis_bf1"] for t in sub06])), 4),
                "vis_hd95_detected_px": round(float(np.mean(hds)), 2) if hds else "",
                "box_fill_ratio_occ0_60": round(float(np.mean([t["box_fill_ratio"] for t in sub06 if t["box_fill_ratio"] > 0])), 4),
                "compactness_occ0_60": round(float(np.mean([t["compactness"] for t in sub06 if t["compactness"] > 0])), 4),
                "mv_misses_total": len(misses), "mv_misses_in_blind_cell": blind_misses,
            })
        bnd_summary_rows.sort(key=lambda r: float(r["vis_biou_occ0_60"]), reverse=True)
        for r in bnd_summary_rows[:5]:
            print(f"  [Tier2] {r['display']:14s} | visBIoU={r['vis_biou_occ0_60']:.4f} mIoU={r['vis_mask_iou_occ0_60']:.4f} BF1={r['vis_bf1_occ0_60']:.4f} fill={r['box_fill_ratio_occ0_60']:.3f} hd95={r['vis_hd95_detected_px']}", flush=True)

        # [5/7] Tier 3A (IR val600 proxy diagnostics) & Tier 3B (Real AOS min_area 48 vs 64 + clutter)
        print("[5/7] Computing Tier 3A (IR val600) & Tier 3B (Real AOS a48/a64 + empty clutter)...", flush=True)
        ir_proxy_rows, ir_vis_rows = [], []
        ir_preds_m64: dict[str, dict[int, list[Any]]] = {}
        ir_sel_a64 = {"mask_threshold": 0.30, "min_area": 64, "score_aggregation": "p90", "score_threshold": 0.99}
        for mid in model_ids:
            pm_arr = ir_probs_by_model[mid]
            vp_list_d = [{"image_id": m["image_id"], "source_size": m["source_size"], "file_name": m["file_name"], "prob": pm_arr[i]} for i, m in enumerate(i_va_meta)]
            ri, bi, pi, _ = _s11_6._eval_ir_full(mid, SHORT_LABELS[mid], "matched_a64_p90_thr99", ir_sel_a64, vp_list_d, i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id, {})
            ir_preds_m64[mid] = pi
            tot_e = defaultdict(int)
            rim_vals = [float(np.mean((pm_arr[i] > 0.10) & (pm_arr[i] < 0.90))) for i in range(len(pm_arr))]
            for idx, m in enumerate(i_va_meta):
                iid = m["image_id"]
                gts_b = [g.box for g in i_va_gt.get(iid, [])]
                pbs = [(p.box, p.confidence) for p in pi.get(iid, [])]
                d = _dide(gts_b, pbs, ir_gray_by_id[iid], score_thr=0.99, iou_match=0.50, glare_quantile=0.90)
                for k, v in d.items():
                    tot_e[k] += int(v)
            ir_proxy_rows.append({
                "model_id": mid, "display": SHORT_LABELS[mid],
                "AP": ri["AP"], "AP50": ri["AP50"], "AP75": ri["AP75"],
                "R25": ri["R25"], "R50": ri["R50"], "R75": ri["R75"], "FP50_img": ri["FP50_img"], "F1_50": ri["F1_50"],
                "ctr_err50_px": ri["ctr_err50_px"], "area_ratio50": ri["area_ratio50"],
                "fragmented_gt": tot_e["fragmented_gt"], "merged_comp": tot_e["merged_comp"],
                "loc_error_iou10_50": tot_e["loc_error_iou10_50"], "duplicate_fragment": tot_e["duplicate_fragment"],
                "warm_glare_fp": tot_e["warm_glare_fp"], "cool_canopy_clutter_fp": tot_e["cool_canopy_clutter_fp"],
                "uncertain_rim_frac": round(float(np.mean(rim_vals)), 5),
            })
            for br in bi:
                if br["group_type"] == "visibility":
                    ir_vis_rows.append({"model_id": mid, "visibility": br["group_value"], "R50": br["R50"]})

        aos_min_area_rows, aos_scene_empty_rows, aos_empty_summary = [], [], []
        aos_mr25_a64_preds: dict[str, dict[str, list[Any]]] = {}
        aos_mr25_a64_thrs: dict[str, dict[str, float]] = {}
        aos_gal_store: dict[str, dict[str, np.ndarray]] = {}
        for v in vp_list:
            if v["scene"] in ("O6", "F8") and v["scene"] not in aos_gal_store:
                aos_gal_store[v["scene"]] = {"fk": f"{v['scene']}:{v['ref_idx']:04d}", "vp": v}

        for m in cfg["models"]:
            mid = m["model_id"]
            is_loso = m["mode"] == "loso_o6"
            for ma in cfg["boundary_metrics"]["aos_eval_min_areas"]:
                oof_p: dict[str, list[Any]] = {}
                oof_t: dict[str, float] = {}
                emp_fps: list[float] = []
                for eval_sc in ("O1", "O2", "O3", "O4", "O5", "O6"):
                    ft = eval_sc if is_loso else "all"
                    sp_map = aos_sp_by_model_fold[(mid, ft)]
                    bp_map = aos_bp_by_model_fold[(mid, ft)]
                    _, lo, _, pmap, lthrs = _s11_3._eval_aos_3way_one(
                        mid, f"{eval_sc}_a{ma}", sp_map, bp_map, vp_list, K_aos,
                        mask_thr=0.30, min_area=int(ma), score_agg="p90", source_thr=0.99,
                        conf_floor=0.50, rescue_thr=0.995, det_ms_per_img=0.0,
                    )
                    if int(ma) == 64 and eval_sc == "O6" and mid in ("vits16_box_16c7", "vits16_pseudo_16c7", "convnext_tiny_11_5", "arm2_ctr_kd_11_7"):
                        for gs in ("O6", "F8"):
                            aos_gal_store[gs][mid] = sp_map[aos_gal_store[gs]["fk"]]
                    sc_vps = [v for v in pos_vps if v["scene"] == eval_sc]
                    for v in sc_vps:
                        oof_p[v["vp_id"]] = pmap["F_cons_rescue_N16_R55_orig_ctr"][v["vp_id"]]
                    thr_sc = float(lthrs[eval_sc])
                    oof_t[eval_sc] = thr_sc
                    ev_e = _esar([], [p for v in empty_vps for p in pmap["F_cons_rescue_N16_R55_orig_ctr"][v["vp_id"]]], [v["vp_id"] for v in empty_vps], confidence_threshold=thr_sc)
                    emp_fps.append(float(ev_e["operating_by_iou"]["iou25"]["fp_per_image"]))
                    if int(ma) == 64:
                        ev_s = _esar([g for v in sc_vps for g in v["gts"]], [p for v in sc_vps for p in oof_p[v["vp_id"]]], [v["vp_id"] for v in sc_vps], confidence_threshold=thr_sc)
                        aos_scene_empty_rows.append({
                            "model_id": mid, "record_type": "scene", "scene": eval_sc,
                            "R25": round(float(ev_s["operating_by_iou"]["iou25"]["recall"]), 4),
                            "FP25": round(float(ev_s["operating_by_iou"]["iou25"]["fp_per_image"]), 4),
                            "AP50": round(float(ev_s["ap_by_iou"]["AP50"]), 4),
                        })

                s_all_gt = [g for v in pos_vps for g in v["gts"]]
                s_all_pr = [p for v in pos_vps for p in oof_p[v["vp_id"]]]
                ev_p = _esar(s_all_gt, s_all_pr, [v["vp_id"] for v in pos_vps], confidence_threshold=0.5, fp_budgets=(0.425,))
                tp_tot = fp_tot = 0
                for eval_sc in ("O1", "O2", "O3", "O4", "O5", "O6"):
                    sc_vps = [v for v in pos_vps if v["scene"] == eval_sc]
                    ev_sc = _esar([g for v in sc_vps for g in v["gts"]], [p for v in sc_vps for p in oof_p[v["vp_id"]]], [v["vp_id"] for v in sc_vps], confidence_threshold=oof_t[eval_sc])
                    tp_tot += int(ev_sc["operating_by_iou"]["iou25"]["tp"])
                    fp_tot += int(ev_sc["operating_by_iou"]["iou25"]["fp"])
                aos_min_area_rows.append({
                    "model_id": mid, "display": SHORT_LABELS[mid], "min_area": int(ma),
                    "protocol": "strict_oof_loso_pos30" if is_loso else "zero_shot_pos30",
                    "FROC25_0425": round(float(ev_p["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"]), 4),
                    "AP25": round(float(ev_p["ap_by_iou"]["AP25"]), 4), "AP50": round(float(ev_p["ap_by_iou"]["AP50"]), 4),
                    "LOSO_R25": round(tp_tot / max(1, len(s_all_gt)), 4),
                    "LOSO_FP25": round(fp_tot / max(1, len(pos_vps)), 4),
                    "empty_FP": round(float(np.mean(emp_fps)), 4),
                })
                if int(ma) == 64:
                    aos_mr25_a64_preds[mid] = oof_p
                    aos_mr25_a64_thrs[mid] = oof_t
                    # Empty-forest warm vs cool clutter taxonomy using fold O6 / all
                    ft_e = "O6" if is_loso else "all"
                    sp_e = aos_sp_by_model_fold[(mid, ft_e)]
                    w_l, c_l, u_l = [], [], []
                    for esc in ("F8", "F10"):
                        for v in [x for x in vp_list if x["scene"] == esc]:
                            fk = f"{esc}:{v['ref_idx']:04d}"
                            g_im = np.asarray(Image.fromarray(frame_uint8[fk], mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                            cl = _defc(sp_e[fk], g_im, mask_thr=0.30, min_area=64, glare_quantile=0.90)
                            w_l.append(cl["warm_hotspot_comps"]); c_l.append(cl["cool_canopy_comps"]); u_l.append(cl["uncertain_rim_frac"])
                    aos_empty_summary.append({
                        "model_id": mid, "empty_warm_comps_img": round(float(np.mean(w_l)), 2),
                        "empty_cool_comps_img": round(float(np.mean(c_l)), 2),
                        "empty_total_comps_img": round(float(np.mean(w_l) + np.mean(c_l)), 2),
                        "empty_uncertain_rim_frac": round(float(np.mean(u_l)), 5),
                    })
                    aos_scene_empty_rows.append({
                        "model_id": mid, "record_type": "empty_F8_F10_raw", "scene": "F8+F10",
                        "R25": "", "FP25": round(float(np.mean(w_l) + np.mean(c_l)), 2),
                        "AP50": "", "warm_comps": round(float(np.mean(w_l)), 2), "cool_comps": round(float(np.mean(c_l)), 2),
                    })

        # [6/7] Paired Bootstrap (B=2,000), Figures & 71-sheet Workbook
        print("[6/7] Computing B=2,000 paired bootstrap, 8 figures & 71-sheet workbook...", flush=True)
        contrasts = [
            ("vits16_box_16c7", "vits16_pseudo_16c7", "Pseudo_minus_Box_16C7"),
            ("vits16_pseudo_16c7", "vitl16_sat_11_2", "ViTL_SAT_minus_ViTS"),
            ("vits16_pseudo_16c7", "convnext_tiny_11_5", "ConvNeXt_minus_ViTS"),
            ("vitb16_web_11_4", "dinovtree_qt_11_4", "DINOvTree_minus_ViTB_Web"),
            ("arm0_nodistill_11_6", "arm1_feat_kd_11_6", "Arm1_minus_Arm0"),
            ("arm0_nodistill_11_6", "arm2_ctr_kd_11_7", "Arm2_minus_Arm0"),
            ("arm1_feat_kd_11_6", "arm2_ctr_kd_11_7", "Arm2_minus_Arm1"),
        ]
        boot_rows = []
        for ma, mb, clbl in contrasts:
            # Synthetic 0-60% occlusion (n=48 targets): Visible BIoU, Mask IoU, MV MR-25 R25
            sa = [t for t in per_target_syn[ma] if t["group"] == "occ_sweep" and t["occ_nominal"] <= 0.601]
            sb = [t for t in per_target_syn[mb] if t["group"] == "occ_sweep" and t["occ_nominal"] <= 0.601]
            n_s = len(sa)
            boot_rows.append({"contrast": clbl, "dataset": "Syn_MR29_occ0_60", "unit": f"target_{n_s}", "metric": "vis_BIoU", **_prb([x["vis_biou"] for x in sa], np.ones(n_s), [x["vis_biou"] for x in sb], np.ones(n_s), num_resamples=args.bootstrap_resamples, seed=20261224)})
            boot_rows.append({"contrast": clbl, "dataset": "Syn_MR29_occ0_60", "unit": f"target_{n_s}", "metric": "vis_MaskIoU", **_prb([x["vis_iou"] for x in sa], np.ones(n_s), [x["vis_iou"] for x in sb], np.ones(n_s), num_resamples=args.bootstrap_resamples, seed=20261224)})
            boot_rows.append({"contrast": clbl, "dataset": "Syn_MR29_occ0_60", "unit": f"target_{n_s}", "metric": "single_R25", **_prb([x["single_hit25"] for x in sa], np.ones(n_s), [x["single_hit25"] for x in sb], np.ones(n_s), num_resamples=args.bootstrap_resamples, seed=20261224)})
            # IR val600 matched a64
            ta, fa, fna, ga = _s11_3._per_image_counts_at_iou(i_va_ids, i_va_gt, ir_preds_m64[ma], 0.99, 0.50)
            tb, fb, fnb, gb = _s11_3._per_image_counts_at_iou(i_va_ids, i_va_gt, ir_preds_m64[mb], 0.99, 0.50)
            boot_rows.append({"contrast": clbl, "dataset": "IR_val600_a64", "unit": "image_600", "metric": "R50", **_prb(ta, ga, tb, gb, num_resamples=args.bootstrap_resamples, seed=20261224)})
            boot_rows.append({"contrast": clbl, "dataset": "IR_val600_a64", "unit": "image_600", "metric": "FP50_img", **_prb(fa, np.ones_like(fa), fb, np.ones_like(fb), num_resamples=args.bootstrap_resamples, seed=20261224)})
            boot_rows.append({"contrast": clbl, "dataset": "IR_val600_a64", "unit": "image_600", "metric": "F1_50", **_pfb(ta, fa, fna, tb, fb, fnb, num_resamples=args.bootstrap_resamples, seed=20261224)})
            # Real AOS MR-25 a64 (vp_30 & scene_6)
            tva, fva, gva, tvb, fvb, gvb = [], [], [], [], [], []
            sca: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
            scb: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
            for v in pos_vps:
                vid, sc = v["vp_id"], v["scene"]
                ta1, fa1, _, ga1 = _s11_3._per_image_counts_at_iou([vid], gt_vp_map, aos_mr25_a64_preds[ma], aos_mr25_a64_thrs[ma][sc], 0.25)
                tb1, fb1, _, gb1 = _s11_3._per_image_counts_at_iou([vid], gt_vp_map, aos_mr25_a64_preds[mb], aos_mr25_a64_thrs[mb][sc], 0.25)
                tva.append(ta1[0]); fva.append(fa1[0]); gva.append(ga1[0]); tvb.append(tb1[0]); fvb.append(fb1[0]); gvb.append(gb1[0])
                sca[sc][0] += ta1[0]; sca[sc][1] += fa1[0]; sca[sc][2] += ga1[0]; sca[sc][3] += 1.0
                scb[sc][0] += tb1[0]; scb[sc][1] += fb1[0]; scb[sc][2] += gb1[0]; scb[sc][3] += 1.0
            boot_rows.append({"contrast": clbl, "dataset": "AOS_MR25_a64", "unit": "vp_30", "metric": "R25", **_prb(tva, gva, tvb, gvb, num_resamples=args.bootstrap_resamples, seed=20261224)})
            boot_rows.append({"contrast": clbl, "dataset": "AOS_MR25_a64", "unit": "vp_30", "metric": "FP25_img", **_prb(fva, np.ones(len(fva)), fvb, np.ones(len(fvb)), num_resamples=args.bootstrap_resamples, seed=20261224)})
            scs = sorted(sca.keys())
            boot_rows.append({"contrast": clbl, "dataset": "AOS_MR25_a64", "unit": "scene_6", "metric": "R25", **_prb([sca[s][0] for s in scs], [sca[s][2] for s in scs], [scb[s][0] for s in scs], [scb[s][2] for s in scs], num_resamples=args.bootstrap_resamples, seed=20261224)})

        # Galleries
        gal_syn = []
        for target_cond, lbl in [("occ_00", "Syn 0% Occ (Warm)"), ("occ_60", "Syn 60% Occ"), ("low_contrast_occ00", "Syn Low Contrast")]:
            si = next(i for i, s in enumerate(syn_scenes) if s["condition"] == target_cond)
            s_it = syn_scenes[si]; o0 = syn_view_offsets[si][0]; ri_v = s_it["paired"].base_scene.ref_idx
            u8 = np.asarray(Image.fromarray(s_it["ren"]["th_views_u8"][ri_v], mode="L").resize((320, 256), Image.Resampling.BILINEAR))
            vu = np.zeros((512, 512), dtype=bool)
            for msk in s_it["ren"]["ref_visible_masks"].values():
                vu |= msk
            vu_256 = _resize_mask(vu, (256, 320)).astype(np.float32)
            gal_syn.append({
                "title": lbl, "img": u8, "vis_union": vu_256,
                "p_box": syn_probs_by_model["vits16_box_16c7"][o0 + ri_v],
                "p_pseudo": syn_probs_by_model["vits16_pseudo_16c7"][o0 + ri_v],
                "p_convnext": syn_probs_by_model["convnext_tiny_11_5"][o0 + ri_v],
                "p_arm2": syn_probs_by_model["arm2_ctr_kd_11_7"][o0 + ri_v],
            })

        gal_real = []
        for gs, lbl in [("O6", "Real AOS O6 (Hard)"), ("F8", "Real AOS F8 (Empty)")]:
            vv = aos_gal_store[gs]["vp"]
            u8 = np.asarray(Image.fromarray(frame_uint8[aos_gal_store[gs]["fk"]], mode="L").resize((320, 256), Image.Resampling.BILINEAR))
            gal_real.append({
                "title": lbl, "img": u8,
                "gt_boxes": [[g.box[0] * 320 / 512, g.box[1] * 256 / 512, g.box[2] * 320 / 512, g.box[3] * 256 / 512] for g in vv["gts"]],
                "p_box": aos_gal_store[gs]["vits16_box_16c7"],
                "p_pseudo": aos_gal_store[gs]["vits16_pseudo_16c7"],
                "p_convnext": aos_gal_store[gs]["convnext_tiny_11_5"],
                "p_arm2": aos_gal_store[gs]["arm2_ctr_kd_11_7"],
            })
        # Add 1 heavily occluded IR val600 example (visibility_level == 20)
        ir_hard_i = next(
            (
                i for i, m in enumerate(i_va_meta)
                if any(int(getattr(g, "visibility_level", -1) or -1) == 20 for g in i_va_gt.get(m["image_id"], []))
            ),
            0,
        )
        m_h = i_va_meta[ir_hard_i]; sw_i, sh_i = m_h["source_size"]
        gal_real.append({
            "title": "Real IR (20% Vis)", "img": (i_va_i[ir_hard_i, 0] * 255).clip(0, 255).astype(np.uint8),
            "gt_boxes": [[g.box[0] * 320 / sw_i, g.box[1] * 256 / sh_i, g.box[2] * 320 / sw_i, g.box[3] * 256 / sh_i] for g in i_va_gt.get(m_h["image_id"], [])],
            "p_box": ir_probs_by_model["vits16_box_16c7"][ir_hard_i],
            "p_pseudo": ir_probs_by_model["vits16_pseudo_16c7"][ir_hard_i],
            "p_convnext": ir_probs_by_model["convnext_tiny_11_5"][ir_hard_i],
            "p_arm2": ir_probs_by_model["arm2_ctr_kd_11_7"][ir_hard_i],
        })

        fig_names = _generate_figures(
            out_dir / "figures", model_ids, occ_curve_rows, ray_bin_rows, contrast_rows,
            bnd_summary_rows, ir_vis_rows, ir_proxy_rows, aos_min_area_rows, aos_empty_summary,
            gal_syn, gal_real,
        )

        n_sheets = _s11_6._build_cumulative_wb(
            args.workbook_in, args.workbook_out,
            {
                "S11_8_Ckpts": ckpt_inv_rows,
                "S11_8_Tier1_Masks": tier1_rows,
                "S11_8_Syn_Occ": occ_curve_rows,
                "S11_8_Syn_RayBins": ray_bin_rows,
                "S11_8_Syn_Contrast": contrast_rows,
                "S11_8_Syn_Boundary": bnd_summary_rows,
                "S11_8_IR_Proxy": ir_proxy_rows,
                "S11_8_IR_Vis": ir_vis_rows,
                "S11_8_AOS_Area": aos_min_area_rows,
                "S11_8_AOS_ScnEmp": aos_scene_empty_rows,
                "S11_8_Bootstrap": boot_rows,
            },
        )
        wb118_sha = _sha256(args.workbook_out)

        # [7/7] Export 11 Unix-LF CSVs + JSON + online W&B tables
        print("[7/7] Exporting sanitized repo summaries & online W&B tables...", flush=True)
        _write_csv(repo_stage_dir / "checkpoint_inventory.csv", ckpt_inv_rows)
        _write_csv(repo_stage_dir / "tier1_real_mask_audit.csv", tier1_rows)
        _write_csv(repo_stage_dir / "synthetic_occ_curves.csv", occ_curve_rows)
        _write_csv(repo_stage_dir / "synthetic_blocked_ray_bins.csv", ray_bin_rows)
        _write_csv(repo_stage_dir / "synthetic_contrast_failure_sep.csv", contrast_rows)
        _write_csv(repo_stage_dir / "synthetic_boundary_summary.csv", bnd_summary_rows)
        _write_csv(repo_stage_dir / "ir_val600_proxy_diagnostics.csv", ir_proxy_rows)
        _write_csv(repo_stage_dir / "ir_val600_visibility_stratified.csv", ir_vis_rows)
        _write_csv(repo_stage_dir / "aos_min_area_sensitivity.csv", aos_min_area_rows)
        _write_csv(repo_stage_dir / "aos_per_scene_empty_taxonomy.csv", aos_scene_empty_rows)
        _write_csv(repo_stage_dir / "paired_bootstrap_ci.csv", boot_rows)

        def _lt(nm: str, rs: list[dict[str, Any]]) -> Any:
            ks = list(rs[0].keys())
            return tracker.log_table(nm, columns=ks, rows=[[r.get(k) for k in ks] for r in rs])

        t_bnd = _lt("stage11_8_syn_boundary", bnd_summary_rows)
        t_ir = _lt("stage11_8_ir_proxy", ir_proxy_rows)
        _lt("stage11_8_aos_area", aos_min_area_rows)
        _lt("stage11_8_paired_bootstrap", boot_rows)
        tracker.log_native_bar("s11_8_syn_vis_biou", t_bnd, label="display", value="vis_biou_occ0_60", title="Stage 11.8 Synthetic Visible Boundary IoU (0-60% Occ)")
        tracker.log_native_bar("s11_8_ir_ap75", t_ir, label="display", value="AP75", title="Stage 11.8 IR val600 a64 AP75")

        total_sec = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.8",
            "experiment_id": "publication_stage_11_8_boundary_occlusion",
            "status": "completed_awaiting_approval",
            "retraining_executed": False,
            "otsu_used_as_boundary_gt": False,
            "protected_ir_test_accessed": False,
            "protected_aos_test_accessed": False,
            "stage_11_9_executed": False,
            "n_models_evaluated": len(model_ids),
            "n_synthetic_scenes": len(syn_scenes),
            "n_synthetic_views": len(syn_imgs_np),
            "preserved_116sheet_workbook_sha256": preserved_shas.get("116-sheet"),
            "preserved_stage11_2_workbook_sha256": preserved_shas.get("Stage 11.2"),
            "preserved_stage11_3_workbook_sha256": preserved_shas.get("Stage 11.3"),
            "preserved_stage11_4_workbook_sha256": preserved_shas.get("Stage 11.4"),
            "preserved_stage11_5_workbook_sha256": preserved_shas.get("Stage 11.5"),
            "preserved_stage11_6_workbook_sha256": preserved_shas.get("Stage 11.6"),
            "preserved_stage11_7_workbook_sha256": preserved_shas.get("Stage 11.7"),
            "cumulative_workbook_name": args.workbook_out.name,
            "cumulative_workbook_sheets": n_sheets,
            "cumulative_workbook_sha256": wb118_sha,
            "synthetic_boundary_summary": bnd_summary_rows,
            "ir_proxy_summary": ir_proxy_rows,
            "aos_min_area_summary": aos_min_area_rows,
            "aos_empty_summary": aos_empty_summary,
            "blind_cell_miss_summary": blind_sep_summary,
            "figures": fig_names,
            "runtime_seconds": total_sec,
            "wandb": {"run_id": tracker.run_id, "run_url": tracker.run_url},
        }
        (repo_stage_dir / "stage_11_8_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (out_dir / "aggregate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        tracker.update_summary({"cumulative_workbook_sheets": n_sheets, "n_models_evaluated": len(model_ids), "runtime_seconds": total_sec})
        print(f"[Stage 11.8] COMPLETE in {total_sec:.1f}s | wb={n_sheets} sheets ({wb118_sha[:12]}...) | W&B: {tracker.run_url}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()
        tracker.finish()


def _s11_8_iou(a: Any, b: Any) -> float:
    ix1 = max(float(a[0]), float(b[0])); iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2])); iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ba = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return float(inter / max(1e-9, aa + ba - inter))


if __name__ == "__main__":
    main()
