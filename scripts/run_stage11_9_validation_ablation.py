#!/usr/bin/env python3
"""Stage 11.9: Independent Validation and Statistical Ablation.

Consolidates statistical robustness across the Stage 11 publication family:
  - Phase A: Byte-identical SHA-256 verification of all 8 preserved workbooks and
             10 reference checkpoints; strict forbidden-TEST-split assertions.
  - Phase B: Bounded 3-seed stability experiment (seeds 20261210 [reused],
             20261211, 20261212) on Apple M4 MPS FP32 (256x320, 10 ep) for
             arm0_nodistill, convnext_tiny_web, arm1_feat_kd_O6, and
             arm2_contrastive_kd_O6 (8 new lightweight checkpoints).
  - Phase C: cal100 calibration-set bootstrap stability (B_cal=200) quantifying
             P(min_area < 64), selection entropy, and modal config frequency.
  - Phase D: Independent non-TEST POP thermal cross-dataset transfer
             (calibration200 [F13/F14] -> development200 [F15/F16]; zero-shot
             matched_a64 and flight-disjoint target recalibration; fold-averaged
             across all 6 folds for Arm 1 and Arm 2), plus ForestPersonsIR val600
             per-sequence (052/073/077) variance and locked AIResQ provenance.
  - Phase E: Consolidated 4-factor ablation matrix and B=5,000 paired bootstrap
             with Cohen's d_z, exact sign-flip permutation p-values (n<=12), and
             Holm-Bonferroni multiplicity correction across 7 prespecified families.
  - Phase F: 7 publication-grade figures, cumulative 81-sheet Excel workbook
             (preserving all 71 Stage 11.8 sheets), sanitized Unix-LF CSV/JSON
             exports, and online W&B tracking.

Strictly stops after Stage 11.9. Protected TEST splits (test1376, AOS F0-F7/F9/F11,
POP protected_test900) are NEVER accessed. AIResQ_Benchmark.zip is NEVER reopened.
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
from forestpersons.segmentation.statistical_ablation import (
    apply_family_holm_correction,
    compute_calibration_bootstrap_stability,
    paired_bootstrap_with_effect_size,
    summarize_multiseed_runs,
)

SHORT_LABELS: dict[str, str] = {
    "vits16_pseudo_16c7": "ViT-S Pseudo",
    "vits16_box_16c7": "ViT-S Box",
    "vitl16_web_11_3": "ViT-L Web",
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
    "vitl16_web_11_3": "#94A3B8",
    "vitl16_sat_11_2": "#4F46E5",
    "convnext_tiny_11_5": "#0284C7",
    "vitb16_web_11_4": "#64748B",
    "dinovtree_qt_11_4": "#16A34A",
    "arm0_nodistill_11_6": "#475569",
    "arm1_feat_kd_11_6": "#0D9488",
    "arm2_ctr_kd_11_7": "#D97706",
}

EXPECTED_VITS_WEB_SHA256 = "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d"
EXPECTED_TEACHER_CKPT_SHA256 = "2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161"
FORBIDDEN_SPLIT_TOKENS = ("test1376", "protected_test900", "protected_test")


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs/publication/stage_11_9_validation_ablation.json",
    )
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--workbook-in", type=Path, default=None)
    p.add_argument("--workbook-out", type=Path, default=None)
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--bootstrap-resamples", type=int, default=5000)
    p.add_argument("--cal-bootstrap-resamples", type=int, default=200)
    p.add_argument("--skip-cached", action="store_true")
    p.add_argument("--local-files-only", action="store_true", default=True)
    add_wandb_arguments(p)
    return p.parse_args()


def _assert_split_allowed(split_name: str) -> None:
    low = split_name.lower()
    for tok in FORBIDDEN_SPLIT_TOKENS:
        if tok in low:
            raise PermissionError(f"Access to forbidden protected split blocked: {split_name}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_gray_rgb_320(path: Path) -> np.ndarray:
    arr = np.asarray(
        Image.open(path).convert("L").resize((320, 256), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    return np.stack([arr, arr, arr], axis=0)


def _infer_probs_batch(model: Any, imgs_np: np.ndarray, device: Any, *, batch_size: int = 16) -> np.ndarray:
    import torch

    model.to(device).eval()
    out = np.empty((len(imgs_np), imgs_np.shape[2], imgs_np.shape[3]), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            out[i0 : i0 + len(xb)] = torch.sigmoid(model(xb)).squeeze(1).cpu().numpy().astype(np.float32)
    return out


def _infer_probs_cached_vits(model: Any, imgs_np: np.ndarray, grids: Any, device: Any, *, batch_size: int = 16) -> np.ndarray:
    import torch

    model.to(device).eval()
    out = np.empty((len(imgs_np), imgs_np.shape[2], imgs_np.shape[3]), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            gb = torch.from_numpy(np.array(grids[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32)
            out[i0 : i0 + len(xb)] = (
                torch.sigmoid(model.forward_from_semantic_grids(xb, [gb[:, li] for li in range(4)]))
                .squeeze(1)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
    return out


def _infer_probs_cached_convnext(
    model: Any,
    imgs_np: np.ndarray,
    mms: list[np.memmap],
    device: Any,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    import torch

    model.to(device).eval()
    out = np.empty((len(imgs_np), imgs_np.shape[2], imgs_np.shape[3]), dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            gb = [
                torch.from_numpy(np.array(mm[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32)
                for mm in mms
            ]
            out[i0 : i0 + len(xb)] = (
                torch.sigmoid(model.forward_from_semantic_grids(xb, gb)).squeeze(1).cpu().numpy().astype(np.float32)
            )
    return out


def _load_pop_non_test(data_root: Path, cfg_pop: dict[str, Any]) -> dict[str, dict[str, Any]]:
    from forestpersons.evaluation import EvaluationGroundTruth

    cal_name = str(cfg_pop["cal_split"])
    eval_name = str(cfg_pop["eval_split"])
    _assert_split_allowed(cal_name)
    _assert_split_allowed(eval_name)

    pop_val = data_root.parent / cfg_pop["dataset_rel"]
    man_root = data_root.parent / cfg_pop["manifests_rel"]
    coco = json.loads((pop_val / "Annotations" / "val.json").read_text(encoding="utf-8"))
    im_by_id = {int(im["id"]): im for im in coco["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    splits: dict[str, dict[str, Any]] = {}
    for skey, sname in (("cal", cal_name), ("dev", eval_name)):
        man = json.loads((man_root / f"{sname}.json").read_text(encoding="utf-8"))
        imgs_list = []
        metas = []
        img_ids = []
        gt_by_img: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
        gt_flat: list[EvaluationGroundTruth] = []
        flight_by_id: dict[int, str] = {}
        box_sides: list[float] = []
        for it in man["images"]:
            iid = int(it["image_id"])
            rec = im_by_id[iid]
            fn = str(rec["file_name"])
            fpath = pop_val / "JPEGImages" / fn
            with Image.open(fpath) as im:
                sw, sh = im.size
                g = np.asarray(im.convert("L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            imgs_list.append(np.stack([g, g, g], axis=0))
            img_ids.append(iid)
            flight_by_id[iid] = fn.split("_")[0]
            metas.append({"image_id": iid, "file_name": fn, "source_size": (sw, sh)})
            for a in anns_by_img.get(iid, []):
                x, y, w, h = map(float, a["bbox"])
                if w <= 0 or h <= 0:
                    continue
                gobj = EvaluationGroundTruth(image_id=iid, annotation_id=int(a["id"]), box=[x, y, x + w, y + h])
                gt_flat.append(gobj)
                gt_by_img[iid].append(gobj)
                box_sides.append(max(w, h))
        splits[skey] = {
            "name": sname,
            "imgs_np": np.stack(imgs_list, axis=0),
            "metas": metas,
            "image_ids": img_ids,
            "gt_by_img": dict(gt_by_img),
            "gt_flat": gt_flat,
            "flight_by_id": flight_by_id,
            "median_max_side_px": float(np.median(box_sides)) if box_sides else 0.0,
        }
    return splits


def _build_prob_items(metas: list[dict[str, Any]], probs_arr: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "image_id": int(m["image_id"]),
            "source_size": m["source_size"],
            "file_name": m["file_name"],
            "prob": probs_arr[i],
        }
        for i, m in enumerate(metas)
    ]


def _per_image_tp_fp_fn(
    image_ids: list[int],
    gt_by_img: dict[int, list[Any]],
    preds_by_img: dict[int, list[Any]],
    *,
    score_thr: float,
    iou_thr: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from forestpersons.evaluation import _match_predictions_at_iou

    n = len(image_ids)
    tps = np.zeros(n, dtype=np.float64)
    fps = np.zeros(n, dtype=np.float64)
    fns = np.zeros(n, dtype=np.float64)
    gts_c = np.zeros(n, dtype=np.float64)
    for i, iid in enumerate(image_ids):
        gts = gt_by_img.get(iid, [])
        ps = sorted(
            [p for p in preds_by_img.get(iid, []) if float(p.confidence) >= score_thr],
            key=lambda p: float(p.confidence),
            reverse=True,
        )
        matches = _match_predictions_at_iou(gts, ps, iou_thr)
        tp = sum(1 for _p, g, _iou in matches if g is not None)
        fp = len(matches) - tp
        fn = len(gts) - tp
        tps[i] = tp
        fps[i] = fp
        fns[i] = fn
        gts_c[i] = len(gts)
    return tps, fps, fns, gts_c


def _per_image_f1_vec(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    denom = 2.0 * tp + fp + fn
    out = np.ones_like(tp, dtype=np.float64)
    nz = denom > 0
    out[nz] = (2.0 * tp[nz]) / denom[nz]
    return out


def _per_image_recall_vec(tp: np.ndarray, gt: np.ndarray) -> np.ndarray:
    # Return NaN-free image recall only for positive images in callers when needed; here store tp/gt ratio.
    out = np.zeros_like(tp, dtype=np.float64)
    pos = gt > 0
    out[pos] = tp[pos] / gt[pos]
    return out


def _build_grid_configs(cal_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cfgs: list[dict[str, Any]] = []
    for mt in cal_cfg["mask_thresholds"]:
        for ma in cal_cfg["min_areas"]:
            for agg in cal_cfg["score_aggregations"]:
                for st in cal_cfg["score_thresholds"]:
                    cfgs.append({
                        "mask_threshold": float(mt),
                        "min_area": int(ma),
                        "score_aggregation": str(agg),
                        "score_threshold": float(st),
                    })
    return cfgs


def _compute_grid_tp_fp_matrices(
    prob_items: list[dict[str, Any]],
    image_ids: list[int],
    gt_by_img: dict[int, list[Any]],
    grid_configs: list[dict[str, Any]],
    *,
    extract_fn: Any,
    records_to_preds_fn: Any,
    iou_thr: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from forestpersons.evaluation import _match_predictions_at_iou

    n_cfg = len(grid_configs)
    n_img = len(image_ids)
    tp_m = np.zeros((n_cfg, n_img), dtype=np.int32)
    fp_m = np.zeros((n_cfg, n_img), dtype=np.int32)
    gt_c = np.asarray([len(gt_by_img.get(iid, [])) for iid in image_ids], dtype=np.int32)

    by_mt: dict[float, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for ci, cfg in enumerate(grid_configs):
        by_mt[float(cfg["mask_threshold"])].append((ci, cfg))

    for mt, mt_items in by_mt.items():
        recs = extract_fn(prob_items, mt)
        by_ma_agg: dict[tuple[int, str], list[tuple[int, float]]] = defaultdict(list)
        for ci, cfg in mt_items:
            by_ma_agg[(int(cfg["min_area"]), str(cfg["score_aggregation"]))].append((ci, float(cfg["score_threshold"])))
        for (ma, agg), thr_items in by_ma_agg.items():
            preds_map = records_to_preds_fn(recs, min_area=ma, score_aggregation=agg)
            for ii, iid in enumerate(image_ids):
                gts = gt_by_img.get(iid, [])
                ps_sorted = sorted(preds_map.get(iid, []), key=lambda p: float(p.confidence), reverse=True)
                for ci, st in thr_items:
                    ps_kept = [p for p in ps_sorted if float(p.confidence) >= st]
                    if not ps_kept:
                        continue
                    matches = _match_predictions_at_iou(gts, ps_kept, iou_thr)
                    tp = sum(1 for _p, g, _iou in matches if g is not None)
                    tp_m[ci, ii] = tp
                    fp_m[ci, ii] = len(matches) - tp
    return tp_m, fp_m, gt_c


def _eval_simple_split(
    prob_items: list[dict[str, Any]],
    image_ids: list[int],
    gt_by_img: dict[int, list[Any]],
    gt_flat: list[Any],
    sel_cfg: dict[str, Any],
    *,
    extract_fn: Any,
    records_to_preds_fn: Any,
    eval_sar_fn: Any,
) -> tuple[dict[str, Any], dict[int, list[Any]]]:
    recs = extract_fn(prob_items, float(sel_cfg["mask_threshold"]))
    preds_map = records_to_preds_fn(recs, min_area=int(sel_cfg["min_area"]), score_aggregation=str(sel_cfg["score_aggregation"]))
    preds_flat = [p for iid in image_ids for p in preds_map.get(iid, [])]
    thr = float(sel_cfg["score_threshold"])
    sar = eval_sar_fn(gt_flat, preds_flat, image_ids, confidence_threshold=thr, fp_budgets=(0.15, 0.30, 0.425))
    op25 = sar["operating_by_iou"]["iou25"]
    op50 = sar["operating_by_iou"]["iou50"]
    op75 = sar["operating_by_iou"]["iou75"]
    ap = sar["ap_by_iou"]
    froc50 = sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]
    froc25 = sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    r50 = float(op50["recall"])
    p50 = float(op50["precision"])
    f1 = (2.0 * p50 * r50 / (p50 + r50)) if (p50 + r50) > 0 else 0.0
    metrics = {
        "AP25": round(float(ap["AP25"]), 4),
        "AP50": round(float(ap["AP50"]), 4),
        "AP75": round(float(ap["AP75"]), 4),
        "R25": round(float(op25["recall"]), 4),
        "R50": round(r50, 4),
        "R75": round(float(op75["recall"]), 4),
        "P50": round(p50, 4),
        "F1_50": round(f1, 4),
        "FP25_img": round(float(op25["fp_per_image"]), 4),
        "FP50_img": round(float(op50["fp_per_image"]), 4),
        "FROC25_0425": round(float(froc25["0.425"]), 4),
        "FROC50_0425": round(float(froc50["0.425"]), 4),
        "tp50": int(op50["tp"]),
        "fp50": int(op50["fp"]),
        "fn50": int(op50["fn"]),
    }
    return metrics, preds_map


def _select_cal_config_exact(
    prob_items: list[dict[str, Any]],
    image_ids: list[int],
    gt_by_img: dict[int, list[Any]],
    grid_configs: list[dict[str, Any]],
    fp_budget: float,
    *,
    extract_fn: Any,
    records_to_preds_fn: Any,
) -> tuple[dict[str, Any], bool, np.ndarray, np.ndarray, np.ndarray]:
    tp_m, fp_m, gt_c = _compute_grid_tp_fp_matrices(
        prob_items, image_ids, gt_by_img, grid_configs,
        extract_fn=extract_fn, records_to_preds_fn=records_to_preds_fn, iou_thr=0.50,
    )
    from forestpersons.segmentation.statistical_ablation import _select_best_config_from_totals

    idx, feas = _select_best_config_from_totals(
        grid_configs, tp_m.sum(axis=1), fp_m.sum(axis=1), len(image_ids), int(gt_c.sum()), fp_budget
    )
    return dict(grid_configs[idx]), feas, tp_m, fp_m, gt_c


def _build_cumulative_wb(wb_in: Path, wb_out: Path, sheets_dict: dict[str, list[dict[str, Any]]]) -> int:
    import openpyxl

    wb_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wb_in, wb_out)
    wb = openpyxl.load_workbook(wb_out)
    for title, rows in sheets_dict.items():
        if not rows:
            continue
        safe = title[:31]
        if safe in wb.sheetnames:
            del wb[safe]
        ws = wb.create_sheet(title=safe)
        keys: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    keys.append(k)
                    seen.add(k)
        ws.append(keys)
        for r in rows:
            ws.append([r.get(k, "") for k in keys])
    wb.save(wb_out)
    return len(wb.sheetnames)


def _generate_figures(
    fig_dir: Path,
    boot_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    ms_per_run: list[dict[str, Any]],
    ms_summary: list[dict[str, Any]],
    cal_stab_rows: list[dict[str, Any]],
    pop_rows: list[dict[str, Any]],
    ir_seq_rows: list[dict[str, Any]],
    aos_scene_rows: list[dict[str, Any]],
    primary_summary: list[dict[str, Any]],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Fig 1: Paired CI Forest Plot with raw & Holm-adjusted p-values
    fams = [
        ("ir_val600_matched_a64", "R50", "IR val600 ΔR50 (n=600 imgs)"),
        ("aos_mr25_scene_matched_a64", "R25", "AOS MR-25 ΔR25 (n=6 scenes)"),
        ("pop_dev200_zeroshot_a64", "R50", "POP dev200 Zero-Shot ΔR50 (n=200)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=200)
    for ax, (fam, met, ttl) in zip(axes, fams):
        sub = [r for r in boot_rows if r["family"] == fam and r["metric"] == met]
        if not sub:
            ax.set_title(ttl)
            continue
        ys = np.arange(len(sub))[::-1]
        for y0, r in zip(ys, sub):
            diff = float(r["diff"])
            lo = float(r["ci_low"])
            hi = float(r["ci_high"])
            c = "#0F766E" if r["sig_holm_05"] else ("#D97706" if r["sig_raw_05"] else "#64748B")
            ax.plot([lo, hi], [y0, y0], color=c, lw=2.2)
            ax.plot(diff, y0, "o", color=c, ms=6.0)
            p_raw = float(r["p_raw"])
            p_h = float(r["p_holm"])
            tag = "**" if r["sig_holm_05"] else ("*" if r["sig_raw_05"] else "ns")
            ax.text(
                hi + 0.012 if hi >= 0 else max(hi, 0.0) + 0.012,
                y0,
                f"{diff:+.3f} (p={p_raw:.3f}, pH={p_h:.3f} {tag})",
                va="center",
                fontsize=6.3,
                color="#0F172A",
            )
        ax.axvline(0.0, color="#DC2626", ls="--", lw=1.0, alpha=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["comparison"] for r in sub], fontsize=7.0)
        ax.set_xlabel("Paired Difference (A − B) with 95% Bootstrap CI")
        ax.set_title(ttl, fontsize=9.2, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        xlim = ax.get_xlim()
        pad_r = 0.72 if fam == "aos_mr25_scene_matched_a64" else 0.36
        ax.set_xlim(xlim[0] - 0.04, max(xlim[1] + pad_r, 0.42))
    fig.suptitle(
        "Stage 11.9: Paired Bootstrap 95% CIs (B=5,000) — Raw p (*) vs. Holm–Bonferroni p_H (**)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fn = "fig1_paired_forest_plot_holm.png"
    fig.savefig(fig_dir / fn, dpi=200)
    plt.close(fig)
    saved.append(fn)

    # Fig 2: 4-Factor Ablation Marginal Effect Decomposition
    factor_order = ["Supervision", "Calibration", "Backbone/Pretrain", "Distillation"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=200)
    for ax, (mk, ttl) in zip(
        axes,
        [
            ("ir_R50", "IR val600 ΔR50"),
            ("aos_R25", "AOS MR-25 ΔR25"),
            ("pop_zs_R50", "POP dev200 Zero-Shot ΔR50"),
        ],
    ):
        sub = [r for r in ablation_rows if r["delta_metric"] == mk]
        if not sub:
            ax.set_title(ttl)
            continue
        ys = np.arange(len(sub))[::-1]
        f_colors = {
            "Supervision": "#DC2626",
            "Calibration": "#D97706",
            "Backbone/Pretrain": "#0284C7",
            "Distillation": "#0F766E",
        }
        vals = [float(r["delta_value"]) for r in sub]
        cs = [f_colors.get(r["factor"], "#64748B") for r in sub]
        ax.barh(ys, vals, color=cs, height=0.62)
        for y0, v0 in zip(ys, vals):
            ha = "left" if v0 >= 0 else "right"
            pad = 0.008 if v0 >= 0 else -0.008
            ax.text(v0 + pad, y0, f"{v0:+.3f}", va="center", ha=ha, fontsize=6.6)
        ax.axvline(0.0, color="#1E293B", lw=0.9)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"[{r['factor'][:4]}] {r['contrast']}" for r in sub], fontsize=6.7)
        ax.set_title(ttl, fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Marginal Δ Metric")
        ax.grid(axis="x", alpha=0.3)
        lo_x, hi_x = ax.get_xlim()
        ax.set_xlim(min(lo_x - 0.06, -0.08), max(hi_x + 0.08, 0.08))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#DC2626", "#D97706", "#0284C7", "#0F766E")]
    fig.legend(handles, factor_order, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Stage 11.9: Four-Factor Marginal Ablation Decomposition Across Three Benchmarks", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fn = "fig2_four_factor_ablation_waterfall.png"
    fig.savefig(fig_dir / fn, dpi=200)
    plt.close(fig)
    saved.append(fn)

    # Fig 3: 3-Seed Stability Strip & Mean ± SD
    arms_ms = ["arm0_nodistill", "convnext_tiny_web", "arm1_feat_kd_O6", "arm2_contrastive_kd_O6"]
    arm_lbl = {
        "arm0_nodistill": "Arm 0\n(ViT-S NoKD)",
        "convnext_tiny_web": "ConvNeXt-T\n(Web)",
        "arm1_feat_kd_O6": "Arm 1\n(Feat KD O6)",
        "arm2_contrastive_kd_O6": "Arm 2\n(Ctr KD O6)",
    }
    arm_col = {
        "arm0_nodistill": "#475569",
        "convnext_tiny_web": "#0284C7",
        "arm1_feat_kd_O6": "#0D9488",
        "arm2_contrastive_kd_O6": "#D97706",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=200)
    panels = [
        ("ir_a64_R50", "IR val600 R50 (matched a64)", (0.82, 1.01)),
        ("ir_a64_F1_50", "IR val600 F1@50 (matched a64)", (0.65, 0.95)),
        ("aos_a64_R25", "AOS MR-25 R25 (matched a64)", (0.65, 1.04)),
    ]
    xs = np.arange(len(arms_ms))
    for ax, (met, ttl, ylim) in zip(axes, panels):
        for xi, aid in enumerate(arms_ms):
            sr = [r for r in ms_per_run if r["arm_id"] == aid]
            vs = [float(r[met]) for r in sr if r.get(met, "") != ""]
            if not vs:
                continue
            sm = next((r for r in ms_summary if r["arm_id"] == aid and r["metric"] == met), None)
            m = float(sm["mean"]) if sm else float(np.mean(vs))
            sd = float(sm["sd"]) if sm else float(np.std(vs, ddof=1))
            ax.bar(xi, m, width=0.52, color=arm_col[aid], alpha=0.35, edgecolor=arm_col[aid], lw=1.2)
            ax.errorbar(xi, m, yerr=sd, fmt="none", ecolor="#0F172A", capsize=5, lw=1.3)
            offsets = np.linspace(-0.12, 0.12, len(vs))
            ax.scatter(xi + offsets, vs, color=arm_col[aid], edgecolor="#FFFFFF", s=46, zorder=4)
            ax.text(xi, ylim[0] + 0.012, f"{m:.3f}±{sd:.3f}", ha="center", fontsize=6.8, color="#0F172A")
        ax.set_xticks(xs)
        ax.set_xticklabels([arm_lbl[a] for a in arms_ms], fontsize=7.6)
        ax.set_ylim(*ylim)
        ax.set_title(ttl, fontsize=9.2, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Stage 11.9: 3-Seed Stability (Seeds 20261210 / 20261211 / 20261212, Mean ± SD)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fn = "fig3_multiseed_stability.png"
    fig.savefig(fig_dir / fn, dpi=200)
    plt.close(fig)
    saved.append(fn)

    # Fig 4: cal100 Bootstrap Stability (P(min_area < 64) & Config Entropy)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6), dpi=200)
    sub_c = list(cal_stab_rows)
    lbls_c = [SHORT_LABELS.get(r["model_id"], r["model_id"]) for r in sub_c][::-1]
    ys_c = np.arange(len(lbls_c))
    p_lt64 = [float(r["p_area_lt_64"]) * 100.0 for r in sub_c][::-1]
    p_eq64 = [float(r["p_area_eq_64"]) * 100.0 for r in sub_c][::-1]
    p_gt64 = [float(r["p_area_gt_64"]) * 100.0 for r in sub_c][::-1]
    axes[0].barh(ys_c, p_lt64, color="#DC2626", height=0.62, label="min_area < 64 px")
    axes[0].barh(ys_c, p_eq64, left=p_lt64, color="#0F766E", height=0.62, label="min_area = 64 px")
    left_gt = [a + b for a, b in zip(p_lt64, p_eq64)]
    axes[0].barh(ys_c, p_gt64, left=left_gt, color="#0284C7", height=0.62, label="min_area = 96 px")
    axes[0].set_yticks(ys_c)
    axes[0].set_yticklabels(lbls_c, fontsize=7.6)
    axes[0].set_xlim(0, 102)
    axes[0].set_xlabel("Share of B_cal=200 Bootstrap Draws (%)")
    axes[0].set_title("cal100 HPO Selected min_area Distribution", fontsize=9.5, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)

    ent = [float(r["cfg_entropy_bits"]) for r in sub_c][::-1]
    m_cs = [COLORS.get(r["model_id"], "#64748B") for r in sub_c][::-1]
    axes[1].barh(ys_c, ent, color=m_cs, height=0.62)
    for y0, e0 in zip(ys_c, ent):
        axes[1].text(e0 + 0.05, y0, f"{e0:.2f} b", va="center", fontsize=6.8)
    axes[1].set_yticks(ys_c)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("Selection Entropy (bits; lower = more stable)")
    axes[1].set_title("cal100 Bootstrap Config Selection Entropy", fontsize=9.5, fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].set_xlim(0, max(ent + [2.0]) + 0.65)
    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="lower center", ncol=3, fontsize=8.0, frameon=False)
    fig.suptitle("Stage 11.9: Calibration-Set Bootstrap Stability (FP50 ≤ 0.425/img, B_cal=200)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fn = "fig4_calibration_bootstrap_sensitivity.png"
    fig.savefig(fig_dir / fn, dpi=200)
    plt.close(fig)
    saved.append(fn)

    # Fig 5: Independent POP dev200 (F15/F16) Zero-Shot vs Flight-Disjoint Recalibrated
    pop_zs = {r["model_id"]: r for r in pop_rows if r["protocol"] == "zeroshot_matched_a64"}
    pop_rc = {r["model_id"]: r for r in pop_rows if r["protocol"] == "pop_cal200_recal0425"}
    mids_p = [r["model_id"] for r in pop_rows if r["protocol"] == "zeroshot_matched_a64"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.7), dpi=200)
    xp = np.arange(len(mids_p))
    bw = 0.36
    for ax, (mk, ttl, ref_y) in zip(
        axes,
        [
            ("R50", "POP dev200 (F15/F16) Recall@IoU50", None),
            ("FP50_img", "POP dev200 (F15/F16) FP/image", 0.425),
        ],
    ):
        v_zs = [float(pop_zs[m][mk]) for m in mids_p]
        v_rc = [float(pop_rc[m][mk]) if m in pop_rc else 0.0 for m in mids_p]
        ax.bar(xp - bw / 2, v_zs, bw, color="#475569", label="Zero-Shot (matched a64)")
        ax.bar(xp + bw / 2, v_rc, bw, color="#0F766E", label="POP cal200 (F13/F14) Recal")
        if ref_y is not None:
            ax.axhline(ref_y, color="#DC2626", ls="--", lw=1.1, label="0.425 FP/img budget")
        ax.set_xticks(xp)
        ax.set_xticklabels([SHORT_LABELS.get(m, m) for m in mids_p], rotation=28, ha="right", fontsize=7.0)
        ax.set_title(ttl, fontsize=9.4, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7.2)
    fig.suptitle("Stage 11.9: Independent Non-TEST POP Thermal Transfer (F13/F14 Cal → F15/F16 Dev, 542 Persons)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fn = "fig5_pop_cross_dataset_transfer.png"
    fig.savefig(fig_dir / fn, dpi=200)
    plt.close(fig)
    saved.append(fn)

    # Fig 6: Cluster Variance — IR val600 Sequences & Real AOS Scenes O1..O6
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.7), dpi=200)
    seqs = sorted({r["sequence"] for r in ir_seq_rows})
    focus_mids = ["vits16_pseudo_16c7", "vitl16_sat_11_2", "convnext_tiny_11_5", "dinovtree_qt_11_4", "arm0_nodistill_11_6", "arm1_feat_kd_11_6", "arm2_ctr_kd_11_7"]
    x_sq = np.arange(len(seqs))
    w_sq = 0.11
    for i, m in enumerate(focus_mids):
        vals = [
            next((float(r["R50"]) for r in ir_seq_rows if r["model_id"] == m and r["sequence"] == s), 0.0)
            for s in seqs
        ]
        axes[0].bar(x_sq + (i - len(focus_mids) / 2 + 0.5) * w_sq, vals, w_sq, color=COLORS[m], label=SHORT_LABELS[m])
    axes[0].set_xticks(x_sq)
    axes[0].set_xticklabels([f"Seq {s.split('_')[0]}" for s in seqs], fontsize=8.8)
    axes[0].set_ylim(0.75, 1.02)
    axes[0].set_ylabel("Recall @ IoU 0.50 (matched a64)")
    axes[0].set_title("ForestPersonsIR val600 Per-Sequence Variance", fontsize=9.4, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=6.6, ncol=2, loc="lower left", framealpha=0.92)

    scenes = ["O1", "O2", "O3", "O4", "O5", "O6"]
    x_sc = np.arange(len(scenes))
    for i, m in enumerate(focus_mids):
        vals = [
            next((float(r["R25"]) for r in aos_scene_rows if r["model_id"] == m and r["scene"] == s), 0.0)
            for s in scenes
        ]
        axes[1].bar(x_sc + (i - len(focus_mids) / 2 + 0.5) * w_sq, vals, w_sq, color=COLORS[m], label=SHORT_LABELS[m])
    axes[1].set_xticks(x_sc)
    axes[1].set_xticklabels(scenes, fontsize=8.5)
    axes[1].set_ylim(0.45, 1.04)
    axes[1].set_ylabel("MR-25 Recall @ IoU 0.25 (matched a64)")
    axes[1].set_title("Real AOS Per-Scene Variance (n=6; exact min p=0.03125)", fontsize=9.4, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Stage 11.9: Cluster-Level Variance Across Sequences (IR) and Scenes (AOS)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fn = "fig6_ir_sequence_and_aos_scene_variance.png"
    fig.savefig(fig_dir / fn, dpi=200)
    plt.close(fig)
    saved.append(fn)

    # Fig 7: Cross-Benchmark Pareto Landscape (Stage 11.10 Input — NOT Final Selection)
    offsets_xy = {
        "vits16_box_16c7": (10, 4),
        "arm0_nodistill_11_6": (-66, -12),
        "vits16_pseudo_16c7": (-42, 16),
        "convnext_tiny_11_5": (14, 18),
        "arm1_feat_kd_11_6": (-68, -28),
        "arm2_ctr_kd_11_7": (-18, -32),
        "vitl16_web_11_3": (12, 16),
        "vitl16_sat_11_2": (12, -28),
        "vitb16_web_11_4": (-34, 24),
        "dinovtree_qt_11_4": (12, 12),
    }
    fig, ax = plt.subplots(figsize=(9.6, 6.0), dpi=200)
    for r in primary_summary:
        mid = r["model_id"]
        x_v = float(r["ir_F1_50"])
        y_v = float(r["aos_R25"])
        pop_v = float(r["pop_zs_R50"])
        sz = 80.0 + 480.0 * max(0.05, pop_v)
        ec = "#0F766E" if float(r["aos_FP25"]) <= 0.425 else "#DC2626"
        ax.scatter(x_v, y_v, s=sz, color=COLORS.get(mid, "#64748B"), edgecolors=ec, linewidths=2.0, alpha=0.88, zorder=4)
        dx, dy = offsets_xy.get(mid, (8, 5))
        ax.annotate(
            f"{SHORT_LABELS.get(mid, mid)}\n(POP={pop_v:.2f})",
            (x_v, y_v),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=6.9,
            color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=0, shrinkB=4),
        )
    ax.set_xlabel("ForestPersonsIR val600 F1 @ IoU 0.50 (matched a64)")
    ax.set_ylabel("Real AOS MR-25 Recall @ IoU 0.25 (matched a64)")
    ax.set_title("Stage 11.9 Cross-Benchmark Pareto Landscape (Size = POP dev200 ZS R50; Green Ring = AOS FP≤0.425)", fontsize=9.4, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.set_xlim(0.74, 0.925)
    ax.set_ylim(0.30, 1.07)
    fig.tight_layout()
    fn = "fig7_publication_pareto_landscape.png"
    fig.savefig(fig_dir / fn, dpi=200)
    plt.close(fig)
    saved.append(fn)

    return saved


def main() -> None:
    args = parse_args()
    import torch

    from forestpersons.evaluation import EvaluationPrediction as _EP, evaluate_sar_detection_suite as _esar
    from forestpersons.mr25_multiview_fusion import fuse_projected_detections as _fpd, project_multiview_detections as _pmd
    from forestpersons.segmentation import BinarySegmentationLoss as _BSL, DinoUNetInspired as _DUI
    from forestpersons.segmentation.vitl_dino_unet import build_dino_unet_from_spec as _bdu, get_backbone_spec as _gbs
    from forestpersons.segmentation.convnext_dino_unet import (
        DinoUNetConvNeXtInspired as _CDUI,
        build_convnext_dino_unet_from_spec as _bcdu,
        get_convnext_backbone_spec as _gcbs,
    )
    from forestpersons.segmentation.dinovtree_transfer import map_dinovtree_backbone_state_to_hf as _mdbh
    from forestpersons.segmentation.self_distillation import (
        CANONICAL_AOS_DISTILL_MODES as _MODES,
        EMPTY_AOS_SCENES as _EMP,
        MultiScaleFeatureDistillationLoss as _MSFDL,
        POSITIVE_AOS_SCENES as _POS,
        verify_fold_disjointness as _vfd,
    )
    from scripts import (
        run_stage11_2_vitl_sat493m_dino_unet as _s11_2,
        run_stage11_3_vitl_web_comparison as _s11_3,
        run_stage11_5_vit_vs_convnext as _s11_5,
        run_stage11_6_self_distillation as _s11_6,
        run_stage11_7_contrastive_distillation as _s11_7,
    )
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
    import forestpersons.aos_pose_correction as _apc
    import forestpersons.aos_visibility as _av

    # Wire shared module globals exactly matching Stages 11.5–11.8
    _s11_2.__dict__.update({
        "av": _av, "apc": _apc, "parse_yolo_txt_to_gts": _pyolo,
        "NON_TEST_SCENES": _NTS, "load_mr18b_focal_plane_params": _lmfp,
        "BASELINE_ARMS": _BARMS, "nested_subset_views": _nsv,
        "extract_component_records": _ecr, "EvaluationPrediction": _EP,
    })
    _s11_3.__dict__.update({
        "BASELINE_ARMS": _BARMS, "EvaluationPrediction": _EP,
        "NON_TEST_SCENES": _NTS,
        "evaluate_prediction_set": _eps,
        "evaluate_sar_detection_suite": _esar,
        "fuse_projected_detections": _fpd,
        "project_multiview_detections": _pmd,
        "select_best_arm_and_thr_on_cal": _sbat,
    })
    _s11_5.__dict__.update({
        "BinarySegmentationLoss": _BSL,
        "ThermalMaskDataset": _TMD,
    })
    _s11_6.__dict__.update({
        "BinarySegmentationLoss": _BSL,
        "DinoUNetInspired": _DUI,
        "MultiScaleFeatureDistillationLoss": _MSFDL,
        "ThermalMaskDataset": _TMD,
        "extract_component_records": _ecr,
        "records_to_predictions": _rtp,
        "evaluate_sar_detection_suite": _esar,
    })

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    device = select_device(args.device)
    art = args.artifact_root
    data_root = art / "data"
    out_root = art / "outputs"
    out_dir = args.output_dir or (out_root / "stage11_9_validation_ablation")
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    pop_cache_dir = out_dir / "pop_prob_cache"
    for d in (out_dir, ckpt_dir, fig_dir, pop_cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    repo_stage_dir = args.repo_root / "docs/publication/stage_11_9"
    repo_stage_dir.mkdir(parents=True, exist_ok=True)
    wb_in = args.workbook_in or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_8.xlsx")
    wb_out = args.workbook_out or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_9.xlsx")

    # =========================================================================
    # PHASE A — Preserved Workbook & Checkpoint Integrity Preflight
    # =========================================================================
    print("[Phase A] Verifying 8 preserved workbooks & 10 primary checkpoints...", flush=True)
    preserved_shas: dict[str, str] = {}
    for lbl, (rel, exp) in cfg["preserved_workbooks"].items():
        p = art / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing preserved workbook {lbl}: {p}")
        got = _sha256(p)
        if got != exp:
            raise RuntimeError(f"Preserved workbook {lbl} hash mismatch: {got} != {exp}")
        preserved_shas[lbl] = got
    print(f"  [ok] All {len(preserved_shas)} preserved workbooks verified byte-identically.", flush=True)

    for m in cfg["primary_models"]:
        if m["mode"] == "loso_o6":
            for sc in _POS:
                cp = art / m["ckpt_rel"].format(fold=sc)
                if not cp.is_file():
                    raise FileNotFoundError(cp)
        else:
            cp = art / m["ckpt_rel"]
            if not cp.is_file():
                raise FileNotFoundError(cp)
            if "expected_sha256" in m:
                got = _sha256(cp)
                if got != m["expected_sha256"]:
                    raise RuntimeError(f"Checkpoint {m['model_id']} hash mismatch: {got} != {m['expected_sha256']}")

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_9_validation_ablation",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_9",
            tags=("publication", "stage-11-9", "validation", "ablation", "multiseed", "holm-bonferroni", "pop"),
        ),
        config={
            "stage": "11.9",
            "bootstrap_resamples": int(args.bootstrap_resamples),
            "cal_bootstrap_resamples": int(args.cal_bootstrap_resamples),
            "multiseed_seeds": cfg["multiseed"]["seeds"],
            "multiseed_arms": cfg["multiseed"]["arms"],
            "pop_cal_split": cfg["pop_cross_dataset"]["cal_split"],
            "pop_eval_split": cfg["pop_cross_dataset"]["eval_split"],
            "protected_test_accessed": False,
            "stage_11_10_executed": False,
            "device": str(device),
        },
        job_type="validation_and_ablation",
    )
    wandb_step = [0]

    def _wlog(payload: dict[str, Any]) -> None:
        wandb_step[0] += 1
        tracker.log(payload, step=wandb_step[0])

    tmp_dir = Path(tempfile.mkdtemp(prefix="logxy_s11_9_"))
    try:
        # Load datasets (IR train400/cal100/val600, POP cal200/dev200, AOS non-TEST)
        print("[Data] Loading ForestPersonsIR (400/100/600), POP (cal200/dev200), AOS non-TEST...", flush=True)
        ir_root = art / cfg["datasets"]["ir_dataset_rel"]
        tr_cfg = cfg["multiseed"]
        base_seed = int(tr_cfg["reused_seed"])
        i_tr_i, i_tr_m, _ = _s11_6._load_ir_arrays(ir_root, "train", "thermal_pseudo_mask", seed=base_seed)
        i_ca_i, i_ca_m, i_ca_meta = _s11_6._load_ir_arrays(ir_root, "calibration", "thermal_pseudo_mask", seed=base_seed)
        i_va_i, _, i_va_meta = _s11_6._load_ir_arrays(ir_root, "val", "box_mask", seed=base_seed)
        i_tr_if = np.ascontiguousarray(i_tr_i[:, :, :, ::-1])
        i_tr_mf = np.ascontiguousarray(i_tr_m[:, :, :, ::-1])
        i_ca_ids, i_ca_gt, i_ca_gt_flat, _ = _leg(ir_root, "calibration")
        i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id = _leg(ir_root, "val")

        pop_splits = _load_pop_non_test(data_root, cfg["pop_cross_dataset"])
        print(
            f"  [POP] cal200={len(pop_splits['cal']['image_ids'])} imgs ({len(pop_splits['cal']['gt_flat'])} GT, med_side={pop_splits['cal']['median_max_side_px']:.1f}px) | "
            f"dev200={len(pop_splits['dev']['image_ids'])} imgs ({len(pop_splits['dev']['gt_flat'])} GT, med_side={pop_splits['dev']['median_max_side_px']:.1f}px)",
            flush=True,
        )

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
        print(f"  [AOS] {len(aos_imgs_np)} frames (pos30 + empty10)", flush=True)

        grid_configs = _build_grid_configs(cfg["calibration_grid"])
        matched_a64 = dict(cfg["matched_a64_preset"])

        # Storage for primary model predictions/probs
        ir_cal_probs: dict[str, np.ndarray] = {}
        ir_val_probs: dict[str, np.ndarray] = {}
        pop_cal_probs: dict[str, np.ndarray] = {}
        pop_dev_probs: dict[str, np.ndarray] = {}
        pop_dev_probs_folds: dict[tuple[str, str], np.ndarray] = {}
        aos_sp_map: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        aos_bp_map: dict[tuple[str, str], dict[str, np.ndarray]] = {}

        ms_per_run: list[dict[str, Any]] = []
        ms_ckpt_inv: list[dict[str, Any]] = []

        # Helper to evaluate one single-ckpt or fold-O6 model on AOS MR-25
        def _eval_aos_single_scene_or_loso(
            tag: str,
            sp_by_fold: dict[str, dict[str, np.ndarray]],
            bp_by_fold: dict[str, dict[str, np.ndarray]],
            eval_scenes: list[str],
            sel_cfg: dict[str, Any],
        ) -> tuple[dict[str, Any], dict[str, list[Any]], dict[str, float], list[dict[str, Any]]]:
            oof_p: dict[str, list[Any]] = {}
            oof_t: dict[str, float] = {}
            sc_rows: list[dict[str, Any]] = []
            emp_fps: list[float] = []
            tp_tot = fp_tot = gt_tot = vp_tot = 0
            for esc in eval_scenes:
                ft = esc if esc in sp_by_fold else "all"
                sp_m = sp_by_fold[ft]
                bp_m = bp_by_fold[ft]
                _, _, _, pmap, lthrs = _s11_3._eval_aos_3way_one(
                    tag, esc, sp_m, bp_m, vp_list, K_aos,
                    mask_thr=float(sel_cfg["mask_threshold"]),
                    min_area=int(sel_cfg["min_area"]),
                    score_agg=str(sel_cfg["score_aggregation"]),
                    source_thr=float(sel_cfg["score_threshold"]),
                    conf_floor=0.50,
                    rescue_thr=0.995,
                    det_ms_per_img=0.0,
                )
                sc_vps = [v for v in pos_vps if v["scene"] == esc]
                for v in sc_vps:
                    oof_p[v["vp_id"]] = pmap["F_cons_rescue_N16_R55_orig_ctr"][v["vp_id"]]
                thr_sc = float(lthrs[esc])
                oof_t[esc] = thr_sc
                ev_s = _esar(
                    [g for v in sc_vps for g in v["gts"]],
                    [p for v in sc_vps for p in oof_p[v["vp_id"]]],
                    [v["vp_id"] for v in sc_vps],
                    confidence_threshold=thr_sc,
                )
                ev_e = _esar(
                    [],
                    [p for v in empty_vps for p in pmap["F_cons_rescue_N16_R55_orig_ctr"][v["vp_id"]]],
                    [v["vp_id"] for v in empty_vps],
                    confidence_threshold=thr_sc,
                )
                emp_fps.append(float(ev_e["operating_by_iou"]["iou25"]["fp_per_image"]))
                tp_tot += int(ev_s["operating_by_iou"]["iou25"]["tp"])
                fp_tot += int(ev_s["operating_by_iou"]["iou25"]["fp"])
                gt_tot += sum(len(v["gts"]) for v in sc_vps)
                vp_tot += len(sc_vps)
                sc_rows.append({
                    "scene": esc,
                    "R25": round(float(ev_s["operating_by_iou"]["iou25"]["recall"]), 4),
                    "FP25": round(float(ev_s["operating_by_iou"]["iou25"]["fp_per_image"]), 4),
                    "AP50": round(float(ev_s["ap_by_iou"]["AP50"]), 4),
                })
            s_all_gt = [g for v in pos_vps if v["scene"] in eval_scenes for g in v["gts"]]
            s_all_pr = [p for v in pos_vps if v["scene"] in eval_scenes for p in oof_p[v["vp_id"]]]
            s_all_ids = [v["vp_id"] for v in pos_vps if v["scene"] in eval_scenes]
            ev_p = _esar(s_all_gt, s_all_pr, s_all_ids, confidence_threshold=0.5, fp_budgets=(0.425,))
            summary = {
                "R25": round(tp_tot / max(1, gt_tot), 4),
                "FP25": round(fp_tot / max(1, vp_tot), 4),
                "empty_FP": round(float(np.mean(emp_fps)), 4),
                "AP25": round(float(ev_p["ap_by_iou"]["AP25"]), 4),
                "AP50": round(float(ev_p["ap_by_iou"]["AP50"]), 4),
                "FROC25_0425": round(float(ev_p["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"]), 4),
            }
            return summary, oof_p, oof_t, sc_rows

        # =========================================================================
        # PHASE B (ViT-S Family) + Primary ViT-S Caching & Multi-Seed Training
        # =========================================================================
        print("[Phase B.1] Loading frozen ViT-S/16 Web backbone & caching grids...", flush=True)
        spec_v = _gbs("vits16_lvd1689m")
        teacher, _ = _bdu("vits16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
        t_ckpt_path = out_root / "phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt"
        if _sha256(t_ckpt_path) != EXPECTED_TEACHER_CKPT_SHA256:
            raise RuntimeError("Teacher 16C.7 SHA-256 mismatch")
        t_pl = torch.load(t_ckpt_path, map_location="cpu", weights_only=False)
        teacher.load_trainable_state_dict(t_pl["trainable_state"] if "trainable_state" in t_pl else t_pl)
        teacher.requires_grad_(False).to(device).eval()
        shared_v_bb = teacher.backbone

        mm_ir_o, _ = _s11_6._extract_vits_grids(teacher, i_tr_i, tmp_dir / "ir_o.dat", device, label="ViT-S IR tr_o")
        mm_ir_f, _ = _s11_6._extract_vits_grids(teacher, i_tr_if, tmp_dir / "ir_f.dat", device, label="ViT-S IR tr_f")
        mm_ir_c, _ = _s11_6._extract_vits_grids(teacher, i_ca_i, tmp_dir / "ir_c.dat", device, label="ViT-S IR cal100")
        mm_ir_v, _ = _s11_6._extract_vits_grids(teacher, i_va_i, tmp_dir / "ir_v.dat", device, label="ViT-S IR val600")
        mm_pop_c, _ = _s11_6._extract_vits_grids(teacher, pop_splits["cal"]["imgs_np"], tmp_dir / "pop_c.dat", device, label="ViT-S POP cal200")
        mm_pop_d, _ = _s11_6._extract_vits_grids(teacher, pop_splits["dev"]["imgs_np"], tmp_dir / "pop_d.dat", device, label="ViT-S POP dev200")
        mm_aos, _ = _s11_6._extract_vits_grids(teacher, aos_imgs_np, tmp_dir / "aos.dat", device, label="ViT-S AOS 1754")

        # Build MR-18C pairs for multi-seed Arm 1 (O6) & Arm 2 (O6)
        recon_root = art / cfg["datasets"]["mr18c_recon_rel"]
        r0_files = sorted(p.name for p in (recon_root / "R0_single_view").glob("*.png") if p.name.split("_")[1] in _POS)
        r0_imgs = np.stack([_load_gray_rgb_320(recon_root / "R0_single_view" / fn) for fn in r0_files], axis=0)
        mm_r0, _ = _s11_6._extract_vits_grids(teacher, r0_imgs, tmp_dir / "r0.dat", device, label="ViT-S MR-18C R0")
        r0_grids = np.array(mm_r0, copy=True)

        t_r0_feats: list[list[np.ndarray]] = [[], [], [], []]
        t_r0_probs_l: list[np.ndarray] = []
        with torch.inference_mode():
            for i0 in range(0, len(r0_imgs), 15):
                xb = torch.from_numpy(r0_imgs[i0 : i0 + 15]).to(device=device, dtype=torch.float32)
                gb = torch.from_numpy(r0_grids[i0 : i0 + 15]).to(device=device, dtype=torch.float32)
                fs = teacher.encode_from_semantic_grids(xb, [gb[:, li] for li in range(4)])
                lg = _s11_6._decode_from_fapm(teacher, fs, (256, 320))
                t_r0_probs_l.append(torch.sigmoid(lg).cpu().numpy().astype(np.float32))
                for s in range(4):
                    t_r0_feats[s].append(fs[s].cpu().numpy().astype(np.float32))
        t_r0_feats_arr = [np.concatenate(t_r0_feats[s], axis=0) for s in range(4)]
        t_r0_probs_arr = np.concatenate(t_r0_probs_l, axis=0)

        pair_imgs_l, pair_meta_rows = [], []
        for r_idx, fn in enumerate(r0_files):
            sc = fn.split("_")[1]
            for mode in _MODES:
                pair_imgs_l.append(_load_gray_rgb_320(recon_root / mode / fn))
                pair_meta_rows.append({"r0_idx": r_idx, "scene": sc, "mode": mode, "file_name": fn})
        pair_imgs_aos = np.stack(pair_imgs_l, axis=0)
        mm_pair, _ = _s11_6._extract_vits_grids(teacher, pair_imgs_aos, tmp_dir / "pair.dat", device, label="ViT-S MR-18C 300 pairs")
        pair_grids_aos = np.array(mm_pair, copy=True)
        pair_r0_map = np.asarray([m["r0_idx"] for m in pair_meta_rows], dtype=np.int64)
        pair_t_feats = [t_r0_feats_arr[s][pair_r0_map] for s in range(4)]
        pair_t_probs = t_r0_probs_arr[pair_r0_map]
        tr_scs_o6 = _vfd([s for s in _POS if s != "O6"], "O6", empty_scenes=_EMP)
        pair_idxs_o6 = [i for i, m in enumerate(pair_meta_rows) if m["scene"] in tr_scs_o6]
        assert len(pair_idxs_o6) == 250

        # Infer all primary ViT-S checkpoints
        print("[Phase B.2] Caching FP32 prob maps for primary ViT-S checkpoints...", flush=True)
        vits_models = [m for m in cfg["primary_models"] if m["family"] == "vits16"]
        for m in vits_models:
            mid = m["model_id"]
            if m["mode"] == "loso_o6":
                for sc in _POS:
                    pl = torch.load(art / m["ckpt_rel"].format(fold=sc), map_location="cpu", weights_only=False)
                    teacher.load_trainable_state_dict(pl["trainable_state"] if "trainable_state" in pl else pl)
                    p_pd = _infer_probs_cached_vits(teacher, pop_splits["dev"]["imgs_np"], mm_pop_d, device)
                    pop_dev_probs_folds[(mid, sc)] = p_pd
                    if sc == "O6":
                        ir_cal_probs[mid] = _infer_probs_cached_vits(teacher, i_ca_i, mm_ir_c, device)
                        ir_val_probs[mid] = _infer_probs_cached_vits(teacher, i_va_i, mm_ir_v, device)
                        pop_cal_probs[mid] = _infer_probs_cached_vits(teacher, pop_splits["cal"]["imgs_np"], mm_pop_c, device)
                        pop_dev_probs[mid] = p_pd
                    pa = _infer_probs_cached_vits(teacher, aos_imgs_np, mm_aos, device)
                    aos_sp_map[(mid, sc)] = {k: pa[i] for i, k in enumerate(src_keys)}
                    aos_bp_map[(mid, sc)] = {k: pa[len(src_keys) + i] for i, k in enumerate(base_keys)}
            else:
                pl = torch.load(art / m["ckpt_rel"], map_location="cpu", weights_only=False)
                teacher.load_trainable_state_dict(pl["trainable_state"] if "trainable_state" in pl else pl)
                ir_cal_probs[mid] = _infer_probs_cached_vits(teacher, i_ca_i, mm_ir_c, device)
                ir_val_probs[mid] = _infer_probs_cached_vits(teacher, i_va_i, mm_ir_v, device)
                pop_cal_probs[mid] = _infer_probs_cached_vits(teacher, pop_splits["cal"]["imgs_np"], mm_pop_c, device)
                pop_dev_probs[mid] = _infer_probs_cached_vits(teacher, pop_splits["dev"]["imgs_np"], mm_pop_d, device)
                pa = _infer_probs_cached_vits(teacher, aos_imgs_np, mm_aos, device)
                aos_sp_map[(mid, "all")] = {k: pa[i] for i, k in enumerate(src_keys)}
                aos_bp_map[(mid, "all")] = {k: pa[len(src_keys) + i] for i, k in enumerate(base_keys)}
            print(f"  [cached] {mid}", flush=True)

        # Helper to record one multi-seed run across IR val600, AOS MR-25, POP dev200
        def _record_multiseed_eval(
            arm_id: str,
            seed: int,
            reused: bool,
            train_sec: float,
            cp_ir_cal: np.ndarray,
            cp_ir_val: np.ndarray,
            cp_pop_dev: np.ndarray,
            sp_all: dict[str, np.ndarray],
            bp_all: dict[str, np.ndarray],
            eval_scenes: list[str],
        ) -> None:
            cal_items = _build_prob_items(i_ca_meta, cp_ir_cal)
            val_items = _build_prob_items(i_va_meta, cp_ir_val)
            pd_items = _build_prob_items(pop_splits["dev"]["metas"], cp_pop_dev)
            hpo_cfg, hpo_feas, _, _, _ = _select_cal_config_exact(
                cal_items, i_ca_ids, i_ca_gt, grid_configs, 0.425,
                extract_fn=_ecr, records_to_preds_fn=_rtp,
            )
            ir_hpo, _ = _eval_simple_split(val_items, i_va_ids, i_va_gt, i_va_gt_flat, hpo_cfg, extract_fn=_ecr, records_to_preds_fn=_rtp, eval_sar_fn=_esar)
            ir_a64, _ = _eval_simple_split(val_items, i_va_ids, i_va_gt, i_va_gt_flat, matched_a64, extract_fn=_ecr, records_to_preds_fn=_rtp, eval_sar_fn=_esar)
            pop_a64, _ = _eval_simple_split(pd_items, pop_splits["dev"]["image_ids"], pop_splits["dev"]["gt_by_img"], pop_splits["dev"]["gt_flat"], matched_a64, extract_fn=_ecr, records_to_preds_fn=_rtp, eval_sar_fn=_esar)
            aos_hpo, _, _, _ = _eval_aos_single_scene_or_loso(f"{arm_id}_s{seed}_hpo", {"all": sp_all}, {"all": bp_all}, eval_scenes, hpo_cfg)
            aos_a64, _, _, _ = _eval_aos_single_scene_or_loso(f"{arm_id}_s{seed}_a64", {"all": sp_all}, {"all": bp_all}, eval_scenes, matched_a64)
            row = {
                "arm_id": arm_id,
                "seed": seed,
                "reused_checkpoint": reused,
                "eval_scenes": ",".join(eval_scenes),
                "train_seconds": round(train_sec, 1),
                "hpo_feasible": hpo_feas,
                "hpo_min_area": int(hpo_cfg["min_area"]),
                "hpo_score_agg": str(hpo_cfg["score_aggregation"]),
                "hpo_score_thr": float(hpo_cfg["score_threshold"]),
                "ir_hpo_R50": ir_hpo["R50"], "ir_hpo_FP50": ir_hpo["FP50_img"], "ir_hpo_F1_50": ir_hpo["F1_50"],
                "ir_a64_R50": ir_a64["R50"], "ir_a64_FP50": ir_a64["FP50_img"], "ir_a64_F1_50": ir_a64["F1_50"], "ir_a64_AP50": ir_a64["AP50"],
                "aos_hpo_R25": aos_hpo["R25"], "aos_hpo_FP25": aos_hpo["FP25"], "aos_hpo_AP50": aos_hpo["AP50"],
                "aos_a64_R25": aos_a64["R25"], "aos_a64_FP25": aos_a64["FP25"], "aos_a64_AP50": aos_a64["AP50"],
                "pop_a64_R50": pop_a64["R50"], "pop_a64_FP50": pop_a64["FP50_img"],
            }
            ms_per_run.append(row)
            print(
                f"  [MS] {arm_id:22s} seed={seed} | IR_a64 R50={ir_a64['R50']:.3f} F1={ir_a64['F1_50']:.3f} | "
                f"AOS_a64 R25={aos_a64['R25']:.3f} FP={aos_a64['FP25']:.3f} | hpo_a={hpo_cfg['min_area']}",
                flush=True,
            )

        # Record reused seed 20261210 for the 3 ViT-S multi-seed arms
        _record_multiseed_eval(
            "arm0_nodistill", base_seed, True, 0.0,
            ir_cal_probs["arm0_nodistill_11_6"], ir_val_probs["arm0_nodistill_11_6"], pop_dev_probs["arm0_nodistill_11_6"],
            aos_sp_map[("arm0_nodistill_11_6", "all")], aos_bp_map[("arm0_nodistill_11_6", "all")], list(_POS),
        )
        _record_multiseed_eval(
            "arm1_feat_kd_O6", base_seed, True, 0.0,
            ir_cal_probs["arm1_feat_kd_11_6"], ir_val_probs["arm1_feat_kd_11_6"], pop_dev_probs["arm1_feat_kd_11_6"],
            aos_sp_map[("arm1_feat_kd_11_6", "O6")], aos_bp_map[("arm1_feat_kd_11_6", "O6")], ["O6"],
        )
        _record_multiseed_eval(
            "arm2_contrastive_kd_O6", base_seed, True, 0.0,
            ir_cal_probs["arm2_ctr_kd_11_7"], ir_val_probs["arm2_ctr_kd_11_7"], pop_dev_probs["arm2_ctr_kd_11_7"],
            aos_sp_map[("arm2_ctr_kd_11_7", "O6")], aos_bp_map[("arm2_ctr_kd_11_7", "O6")], ["O6"],
        )

        # Train new seeds (20261211, 20261212) for the 3 ViT-S arms (6 lightweight models)
        print("[Phase B.3] Training 6 new ViT-S multi-seed checkpoints (20261211, 20261212)...", flush=True)
        dd = tr_cfg["distill_defaults"]
        for seed in tr_cfg["new_seeds"]:
            for aid in ("arm0_nodistill", "arm1_feat_kd_O6", "arm2_contrastive_kd_O6"):
                cp_out = ckpt_dir / f"{aid}_seed{seed}.pt"
                if args.skip_cached and cp_out.is_file():
                    pl_s = torch.load(cp_out, map_location="cpu", weights_only=False)
                    state_cpu = pl_s["trainable_state"]
                    dt_tr = float(pl_s.get("train_seconds", 0.0))
                else:
                    if aid == "arm0_nodistill":
                        state_cpu, hist, dt_tr = _s11_6._train_student_arm_fold(
                            shared_v_bb, spec_v, arm_id=aid, fold_tag="all",
                            lambda_feat=0.0, lambda_prob=0.0,
                            tr_imgs_o=i_tr_i, tr_masks_o=i_tr_m, tr_imgs_f=i_tr_if, tr_masks_f=i_tr_mf,
                            mm_ir_o=mm_ir_o, mm_ir_f=mm_ir_f, ca_imgs=i_ca_i, ca_masks=i_ca_m, mm_ir_c=mm_ir_c,
                            pair_imgs_aos=pair_imgs_aos, pair_grids_aos=pair_grids_aos,
                            pair_teacher_feats=pair_t_feats, pair_teacher_probs=pair_t_probs, pair_indices=[],
                            device=device, epochs=int(tr_cfg["epochs"]), batch_size=int(tr_cfg["batch_size"]),
                            distill_bs=int(tr_cfg["distill_batch_size"]), lr=float(tr_cfg["lr"]),
                            weight_decay=float(tr_cfg["weight_decay"]), grad_clip=float(tr_cfg["grad_clip_norm"]),
                            seed=int(seed), tracker=None,
                        )
                    elif aid == "arm1_feat_kd_O6":
                        state_cpu, hist, dt_tr = _s11_6._train_student_arm_fold(
                            shared_v_bb, spec_v, arm_id=aid, fold_tag="O6",
                            lambda_feat=float(dd["arm1_lambda_feat"]), lambda_prob=0.0,
                            tr_imgs_o=i_tr_i, tr_masks_o=i_tr_m, tr_imgs_f=i_tr_if, tr_masks_f=i_tr_mf,
                            mm_ir_o=mm_ir_o, mm_ir_f=mm_ir_f, ca_imgs=i_ca_i, ca_masks=i_ca_m, mm_ir_c=mm_ir_c,
                            pair_imgs_aos=pair_imgs_aos, pair_grids_aos=pair_grids_aos,
                            pair_teacher_feats=pair_t_feats, pair_teacher_probs=pair_t_probs, pair_indices=pair_idxs_o6,
                            device=device, epochs=int(tr_cfg["epochs"]), batch_size=int(tr_cfg["batch_size"]),
                            distill_bs=int(tr_cfg["distill_batch_size"]), lr=float(tr_cfg["lr"]),
                            weight_decay=float(tr_cfg["weight_decay"]), grad_clip=float(tr_cfg["grad_clip_norm"]),
                            seed=int(seed), tracker=None,
                        )
                    else:
                        state_cpu, hist, dt_tr = _s11_7._train_contrastive_student_fold(
                            shared_v_bb, spec_v, arm_id=aid, fold_tag="O6",
                            lambda_feat=0.0, lambda_ctr=float(dd["arm2_lambda_ctr"]),
                            temperature=float(dd["temperature"]), fn_cos_threshold=float(dd["fn_cos_threshold"]),
                            neighbor_radius=int(dd["neighbor_radius"]),
                            anchors_per_scale=tuple(int(x) for x in dd["anchors_per_scale"]),
                            salience_thr=float(dd["salience_thr"]),
                            tr_imgs_o=i_tr_i, tr_masks_o=i_tr_m, tr_imgs_f=i_tr_if, tr_masks_f=i_tr_mf,
                            mm_ir_o=mm_ir_o, mm_ir_f=mm_ir_f, ca_imgs=i_ca_i, ca_masks=i_ca_m, mm_ir_c=mm_ir_c,
                            pair_imgs_aos=pair_imgs_aos, pair_grids_aos=pair_grids_aos,
                            pair_teacher_feats=pair_t_feats, pair_teacher_probs=pair_t_probs, pair_indices=pair_idxs_o6,
                            device=device, epochs=int(tr_cfg["epochs"]), batch_size=int(tr_cfg["batch_size"]),
                            distill_bs=int(tr_cfg["distill_batch_size"]), lr=float(tr_cfg["lr"]),
                            weight_decay=float(tr_cfg["weight_decay"]), grad_clip=float(tr_cfg["grad_clip_norm"]),
                            seed=int(seed), tracker=None,
                        )
                    torch.save({"arm_id": aid, "seed": int(seed), "train_seconds": dt_tr, "trainable_state": state_cpu, "history": hist}, cp_out)
                ms_ckpt_inv.append({"arm_id": aid, "seed": int(seed), "sha256": _sha256(cp_out), "train_seconds": round(dt_tr, 1)})
                teacher.load_trainable_state_dict(state_cpu)
                pc_s = _infer_probs_cached_vits(teacher, i_ca_i, mm_ir_c, device)
                pv_s = _infer_probs_cached_vits(teacher, i_va_i, mm_ir_v, device)
                pp_s = _infer_probs_cached_vits(teacher, pop_splits["dev"]["imgs_np"], mm_pop_d, device)
                pa_s = _infer_probs_cached_vits(teacher, aos_imgs_np, mm_aos, device)
                sp_s = {k: pa_s[i] for i, k in enumerate(src_keys)}
                bp_s = {k: pa_s[len(src_keys) + i] for i, k in enumerate(base_keys)}
                esc_l = list(_POS) if aid == "arm0_nodistill" else ["O6"]
                _record_multiseed_eval(aid, int(seed), False, dt_tr, pc_s, pv_s, pp_s, sp_s, bp_s, esc_l)
                _wlog({f"ms/{aid}/seed": int(seed), f"ms/{aid}/train_sec": round(dt_tr, 1)})

        del teacher, shared_v_bb, pair_imgs_aos, pair_grids_aos, pair_t_feats, pair_t_probs
        gc.collect()

        # =========================================================================
        # PHASE B.4 — ConvNeXt-Tiny Web (Primary + 2 new seeds)
        # =========================================================================
        print("[Phase B.4] ConvNeXt-Tiny Web: primary cache + 2 new seeds (20261211, 20261212)...", flush=True)
        m_c, _ = _bcdu("convnext_tiny_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)
        m_c.requires_grad_(False).to(device).eval()
        mms_c_tr_o, _ = _s11_5._extract_convnext_stages_to_mms(m_c, i_tr_i, tmp_dir, "cnx_tr_o", device, batch_size=16, label="ConvNeXt IR tr_o")
        mms_c_tr_f, _ = _s11_5._extract_convnext_stages_to_mms(m_c, i_tr_if, tmp_dir, "cnx_tr_f", device, batch_size=16, label="ConvNeXt IR tr_f")
        mms_c_ca, _ = _s11_5._extract_convnext_stages_to_mms(m_c, i_ca_i, tmp_dir, "cnx_ca", device, batch_size=16, label="ConvNeXt IR cal100")
        mms_c_va, _ = _s11_5._extract_convnext_stages_to_mms(m_c, i_va_i, tmp_dir, "cnx_va", device, batch_size=16, label="ConvNeXt IR val600")
        mms_c_pc, _ = _s11_5._extract_convnext_stages_to_mms(m_c, pop_splits["cal"]["imgs_np"], tmp_dir, "cnx_pc", device, batch_size=16, label="ConvNeXt POP cal200")
        mms_c_pd, _ = _s11_5._extract_convnext_stages_to_mms(m_c, pop_splits["dev"]["imgs_np"], tmp_dir, "cnx_pd", device, batch_size=16, label="ConvNeXt POP dev200")
        mms_c_aos, _ = _s11_5._extract_convnext_stages_to_mms(m_c, aos_imgs_np, tmp_dir, "cnx_aos", device, batch_size=16, label="ConvNeXt AOS 1754")

        pl_c = torch.load(art / "outputs/stage11_5_vit_vs_convnext/checkpoints/convnext_tiny_lvd1689m_dino_unet_pseudo_e10.pt", map_location="cpu", weights_only=False)
        m_c.load_trainable_state_dict(pl_c["trainable_state"] if "trainable_state" in pl_c else pl_c)
        ir_cal_probs["convnext_tiny_11_5"] = _infer_probs_cached_convnext(m_c, i_ca_i, mms_c_ca, device)
        ir_val_probs["convnext_tiny_11_5"] = _infer_probs_cached_convnext(m_c, i_va_i, mms_c_va, device)
        pop_cal_probs["convnext_tiny_11_5"] = _infer_probs_cached_convnext(m_c, pop_splits["cal"]["imgs_np"], mms_c_pc, device)
        pop_dev_probs["convnext_tiny_11_5"] = _infer_probs_cached_convnext(m_c, pop_splits["dev"]["imgs_np"], mms_c_pd, device)
        pa_c = _infer_probs_cached_convnext(m_c, aos_imgs_np, mms_c_aos, device)
        aos_sp_map[("convnext_tiny_11_5", "all")] = {k: pa_c[i] for i, k in enumerate(src_keys)}
        aos_bp_map[("convnext_tiny_11_5", "all")] = {k: pa_c[len(src_keys) + i] for i, k in enumerate(base_keys)}
        _record_multiseed_eval(
            "convnext_tiny_web", base_seed, True, 0.0,
            ir_cal_probs["convnext_tiny_11_5"], ir_val_probs["convnext_tiny_11_5"], pop_dev_probs["convnext_tiny_11_5"],
            aos_sp_map[("convnext_tiny_11_5", "all")], aos_bp_map[("convnext_tiny_11_5", "all")], list(_POS),
        )
        cnx_bb = m_c.backbone
        spec_c = _gcbs("convnext_tiny_lvd1689m")
        del m_c
        gc.collect()

        for seed in tr_cfg["new_seeds"]:
            cp_out = ckpt_dir / f"convnext_tiny_web_seed{seed}.pt"
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
            fresh_c = _CDUI(
                cnx_bb,
                stage_channels=spec_c.stage_channels,
                image_mean=spec_c.image_mean,
                image_std=spec_c.image_std,
            )
            if args.skip_cached and cp_out.is_file():
                pl_s = torch.load(cp_out, map_location="cpu", weights_only=False)
                fresh_c.load_trainable_state_dict(pl_s["trainable_state"])
                dt_tr = float(pl_s.get("train_seconds", 0.0))
            else:
                hist_c, dt_tr, _ = _s11_5._train_convnext_on_cached(
                    fresh_c, i_tr_i, i_tr_m, i_tr_if, i_tr_mf,
                    mms_c_tr_o, mms_c_tr_f, i_ca_i, i_ca_m, mms_c_ca, device,
                    epochs=int(tr_cfg["epochs"]), batch_size=int(tr_cfg["batch_size"]),
                    lr=float(tr_cfg["lr"]), weight_decay=float(tr_cfg["weight_decay"]),
                    grad_clip=float(tr_cfg["grad_clip_norm"]), seed=int(seed), tracker=None,
                )
                st_c = {k: v.detach().cpu().clone() for k, v in fresh_c.trainable_state_dict().items()}
                torch.save({"arm_id": "convnext_tiny_web", "seed": int(seed), "train_seconds": dt_tr, "trainable_state": st_c, "history": hist_c}, cp_out)
            ms_ckpt_inv.append({"arm_id": "convnext_tiny_web", "seed": int(seed), "sha256": _sha256(cp_out), "train_seconds": round(dt_tr, 1)})
            pc_s = _infer_probs_cached_convnext(fresh_c, i_ca_i, mms_c_ca, device)
            pv_s = _infer_probs_cached_convnext(fresh_c, i_va_i, mms_c_va, device)
            pp_s = _infer_probs_cached_convnext(fresh_c, pop_splits["dev"]["imgs_np"], mms_c_pd, device)
            pa_s = _infer_probs_cached_convnext(fresh_c, aos_imgs_np, mms_c_aos, device)
            sp_s = {k: pa_s[i] for i, k in enumerate(src_keys)}
            bp_s = {k: pa_s[len(src_keys) + i] for i, k in enumerate(base_keys)}
            _record_multiseed_eval("convnext_tiny_web", int(seed), False, dt_tr, pc_s, pv_s, pp_s, sp_s, bp_s, list(_POS))
            del fresh_c
            gc.collect()
        del cnx_bb
        gc.collect()

        # =========================================================================
        # PHASE B.5 — Remaining Primary Checkpoints (ViT-L Web, ViT-L SAT, ViT-B, DINOvTree-B)
        # =========================================================================
        print("[Phase B.5] Caching FP32 prob maps for ViT-L Web, ViT-L SAT, ViT-B Web, DINOvTree-B...", flush=True)
        for mid, bb_id, is_dt, bs in [
            ("vitl16_web_11_3", "vitl16_lvd1689m", False, 8),
            ("vitl16_sat_11_2", "vitl16_sat493m", False, 8),
            ("vitb16_web_11_4", "vitb16_lvd1689m", False, 12),
            ("dinovtree_qt_11_4", "vitb16_lvd1689m", True, 12),
        ]:
            m_obj, _ = _bdu(bb_id, local_files_only=args.local_files_only, verify_cache=False)
            if is_dt:
                dt_pl = torch.load(art / "checkpoints/dinovtree/dinovtreeb_quebectrees.pth", map_location="cpu", weights_only=False)
                dt_sd = dt_pl["state_dict"] if isinstance(dt_pl, dict) and "state_dict" in dt_pl else dt_pl
                _mdbh(dt_sd, m_obj.backbone, num_layers=12, hidden_size=768, load_into_model=True)
            ckpt_rel = next(x["ckpt_rel"] for x in cfg["primary_models"] if x["model_id"] == mid)
            pl_o = torch.load(art / ckpt_rel, map_location="cpu", weights_only=False)
            m_obj.load_trainable_state_dict(pl_o["trainable_state"] if "trainable_state" in pl_o else pl_o)
            ir_cal_probs[mid] = _infer_probs_batch(m_obj, i_ca_i, device, batch_size=bs)
            ir_val_probs[mid] = _infer_probs_batch(m_obj, i_va_i, device, batch_size=bs)
            pop_cal_probs[mid] = _infer_probs_batch(m_obj, pop_splits["cal"]["imgs_np"], device, batch_size=bs)
            pop_dev_probs[mid] = _infer_probs_batch(m_obj, pop_splits["dev"]["imgs_np"], device, batch_size=bs)
            pa_o = _infer_probs_batch(m_obj, aos_imgs_np, device, batch_size=bs)
            aos_sp_map[(mid, "all")] = {k: pa_o[i] for i, k in enumerate(src_keys)}
            aos_bp_map[(mid, "all")] = {k: pa_o[len(src_keys) + i] for i, k in enumerate(base_keys)}
            print(f"  [cached] {mid}", flush=True)
            del m_obj
            gc.collect()

        # Multi-seed summary table
        ms_summary_rows: list[dict[str, Any]] = []
        ms_metrics = ("ir_hpo_R50", "ir_a64_R50", "ir_a64_F1_50", "ir_a64_AP50", "aos_hpo_R25", "aos_hpo_FP25", "aos_a64_R25", "aos_a64_FP25", "pop_a64_R50")
        for aid in cfg["multiseed"]["arms"]:
            sub = [r for r in ms_per_run if r["arm_id"] == aid]
            for met in ms_metrics:
                vals = [float(r[met]) for r in sub]
                sm = summarize_multiseed_runs(vals)
                ms_summary_rows.append({
                    "arm_id": aid,
                    "metric": met,
                    "n_seeds": int(sm["n"]),
                    "mean": round(sm["mean"], 4),
                    "sd": round(sm["sd"], 4),
                    "min": round(sm["min"], 4),
                    "max": round(sm["max"], 4),
                    "range": round(sm["range"], 4),
                    "cv_pct": round(sm["cv_pct"], 2),
                    "ci_low_t95": round(sm["ci_low"], 4),
                    "ci_high_t95": round(sm["ci_high"], 4),
                })

        # =========================================================================
        # PHASE C — cal100 Calibration Bootstrap Stability (B_cal = 200)
        # =========================================================================
        print(f"[Phase C] Running cal100 calibration bootstrap stability (B_cal={args.cal_bootstrap_resamples})...", flush=True)
        cal_stab_rows: list[dict[str, Any]] = []
        model_ids = [m["model_id"] for m in cfg["primary_models"]]
        cal_hpo_cfgs: dict[str, dict[str, Any]] = {}
        for mid in model_ids:
            cal_items = _build_prob_items(i_ca_meta, ir_cal_probs[mid])
            p_cfg, p_feas, tp_m, fp_m, gt_c = _select_cal_config_exact(
                cal_items, i_ca_ids, i_ca_gt, grid_configs, float(cfg["calibration_grid"]["fp_budget"]),
                extract_fn=_ecr, records_to_preds_fn=_rtp,
            )
            cal_hpo_cfgs[mid] = p_cfg
            stab = compute_calibration_bootstrap_stability(
                tp_m, fp_m, gt_c, grid_configs,
                fp_budget=float(cfg["calibration_grid"]["fp_budget"]),
                n_resamples=int(args.cal_bootstrap_resamples),
                seed=int(cfg["bootstrap_seed"]),
            )
            cal_stab_rows.append({
                "model_id": mid,
                "display": SHORT_LABELS[mid],
                "point_min_area": int(p_cfg["min_area"]),
                "point_score_agg": str(p_cfg["score_aggregation"]),
                "point_score_thr": float(p_cfg["score_threshold"]),
                "point_mask_thr": float(p_cfg["mask_threshold"]),
                "point_feasible": p_feas,
                "feasible_frac": round(stab["feasible_frac"], 4),
                "p_area_lt_64": round(stab["p_area_lt_64"], 4),
                "p_area_eq_64": round(stab["p_area_eq_64"], 4),
                "p_area_gt_64": round(stab["p_area_gt_64"], 4),
                "mean_selected_area": round(stab["mean_selected_area"], 2),
                "sd_selected_area": round(stab["sd_selected_area"], 2),
                "modal_cfg": stab["modal_cfg"],
                "modal_freq": round(stab["modal_freq"], 4),
                "unique_cfgs_selected": int(stab["unique_cfgs_selected"]),
                "cfg_entropy_bits": round(stab["cfg_entropy_bits"], 4),
            })
            print(
                f"  [CalStab] {SHORT_LABELS[mid]:12s} | pt=a{p_cfg['min_area']}/{p_cfg['score_aggregation']}/{p_cfg['score_threshold']} "
                f"| P(<64)={stab['p_area_lt_64']:.2f} P(=64)={stab['p_area_eq_64']:.2f} H={stab['cfg_entropy_bits']:.2f}b",
                flush=True,
            )

        # =========================================================================
        # PHASE D — Evaluation on IR val600 (+ sequences), AOS MR-25, & POP dev200
        # =========================================================================
        print("[Phase D] Evaluating IR val600, Real AOS MR-25, and POP dev200 (F13/F14 -> F15/F16)...", flush=True)
        ir_preds_a64: dict[str, dict[int, list[Any]]] = {}
        ir_metrics_a64: dict[str, dict[str, Any]] = {}
        ir_metrics_hpo: dict[str, dict[str, Any]] = {}
        ir_seq_rows: list[dict[str, Any]] = []
        aos_metrics_a64: dict[str, dict[str, Any]] = {}
        aos_metrics_hpo: dict[str, dict[str, Any]] = {}
        aos_preds_a64: dict[str, dict[str, list[Any]]] = {}
        aos_thrs_a64: dict[str, dict[str, float]] = {}
        aos_scene_rows: list[dict[str, Any]] = []
        pop_rows: list[dict[str, Any]] = []
        pop_flight_rows: list[dict[str, Any]] = []
        pop_preds_zs: dict[str, dict[int, list[Any]]] = {}
        pop_preds_rc: dict[str, dict[int, list[Any]]] = {}
        pop_rc_cfgs: dict[str, dict[str, Any]] = {}
        pop_zs_map: dict[str, dict[str, Any]] = {}
        pop_rc_map: dict[str, dict[str, Any]] = {}

        seqs_sorted = sorted(set(val_seq_by_id.values()))
        pop_dev_ids = pop_splits["dev"]["image_ids"]
        pop_dev_gt_img = pop_splits["dev"]["gt_by_img"]
        pop_dev_gt_flat = pop_splits["dev"]["gt_flat"]
        pop_cal_ids = pop_splits["cal"]["image_ids"]
        pop_cal_gt_img = pop_splits["cal"]["gt_by_img"]
        pop_flights = sorted(set(pop_splits["dev"]["flight_by_id"].values()))

        for m in cfg["primary_models"]:
            mid = m["model_id"]
            is_loso = m["mode"] == "loso_o6"
            vi = _build_prob_items(i_va_meta, ir_val_probs[mid])
            ir_m_a64, p_ir = _eval_simple_split(vi, i_va_ids, i_va_gt, i_va_gt_flat, matched_a64, extract_fn=_ecr, records_to_preds_fn=_rtp, eval_sar_fn=_esar)
            ir_m_hpo, _ = _eval_simple_split(vi, i_va_ids, i_va_gt, i_va_gt_flat, cal_hpo_cfgs[mid], extract_fn=_ecr, records_to_preds_fn=_rtp, eval_sar_fn=_esar)
            ir_metrics_a64[mid] = ir_m_a64
            ir_metrics_hpo[mid] = ir_m_hpo
            ir_preds_a64[mid] = p_ir

            for sq in seqs_sorted:
                sq_ids = [iid for iid in i_va_ids if val_seq_by_id[iid] == sq]
                sq_gt = [g for iid in sq_ids for g in i_va_gt.get(iid, [])]
                sq_pr = [p for iid in sq_ids for p in p_ir.get(iid, [])]
                ev_sq = _esar(sq_gt, sq_pr, sq_ids, confidence_threshold=0.99, fp_budgets=(0.425,))
                op50 = ev_sq["operating_by_iou"]["iou50"]
                r50_s = float(op50["recall"])
                p50_s = float(op50["precision"])
                ir_seq_rows.append({
                    "model_id": mid, "display": SHORT_LABELS[mid], "sequence": sq, "n_images": len(sq_ids), "n_gt": len(sq_gt),
                    "R25": round(float(ev_sq["operating_by_iou"]["iou25"]["recall"]), 4),
                    "R50": round(r50_s, 4),
                    "AP50": round(float(ev_sq["ap_by_iou"]["AP50"]), 4),
                    "FP50_img": round(float(op50["fp_per_image"]), 4),
                    "F1_50": round((2 * p50_s * r50_s / (p50_s + r50_s)) if (p50_s + r50_s) > 0 else 0.0, 4),
                })

            # AOS MR-25 (all 6 positive scenes + empty F8/F10)
            sp_d = {sc: aos_sp_map[(mid, sc)] for sc in _POS} if is_loso else {"all": aos_sp_map[(mid, "all")]}
            bp_d = {sc: aos_bp_map[(mid, sc)] for sc in _POS} if is_loso else {"all": aos_bp_map[(mid, "all")]}
            am_a64, ap_a64, at_a64, sc_a64 = _eval_aos_single_scene_or_loso(mid, sp_d, bp_d, list(_POS), matched_a64)
            am_hpo, _, _, _ = _eval_aos_single_scene_or_loso(f"{mid}_hpo", sp_d, bp_d, list(_POS), cal_hpo_cfgs[mid])
            aos_metrics_a64[mid] = am_a64
            aos_metrics_hpo[mid] = am_hpo
            aos_preds_a64[mid] = ap_a64
            aos_thrs_a64[mid] = at_a64
            for sr in sc_a64:
                aos_scene_rows.append({"model_id": mid, "display": SHORT_LABELS[mid], **sr})

            # POP dev200: Protocol 1 (zero-shot matched_a64) & Protocol 2 (POP cal200 F13/F14 recal)
            pc_it = _build_prob_items(pop_splits["cal"]["metas"], pop_cal_probs[mid])
            pd_it = _build_prob_items(pop_splits["dev"]["metas"], pop_dev_probs[mid])
            pz_m, pz_p = _eval_simple_split(pd_it, pop_dev_ids, pop_dev_gt_img, pop_dev_gt_flat, matched_a64, extract_fn=_ecr, records_to_preds_fn=_rtp, eval_sar_fn=_esar)
            pop_rc_cfg, pop_rc_feas, _, _, _ = _select_cal_config_exact(
                pc_it, pop_cal_ids, pop_cal_gt_img, grid_configs, float(cfg["pop_cross_dataset"]["fp_budget"]),
                extract_fn=_ecr, records_to_preds_fn=_rtp,
            )
            pr_m, pr_p = _eval_simple_split(pd_it, pop_dev_ids, pop_dev_gt_img, pop_dev_gt_flat, pop_rc_cfg, extract_fn=_ecr, records_to_preds_fn=_rtp, eval_sar_fn=_esar)
            pop_preds_zs[mid] = pz_p
            pop_preds_rc[mid] = pr_p
            pop_rc_cfgs[mid] = pop_rc_cfg
            pop_zs_map[mid] = pz_m
            pop_rc_map[mid] = pr_m
            pop_rows.append({
                "model_id": mid, "display": SHORT_LABELS[mid], "protocol": "zeroshot_matched_a64",
                "fold_note": "O6" if is_loso else "all", "recal_feasible": True,
                "mask_thr": matched_a64["mask_threshold"], "min_area": matched_a64["min_area"],
                "score_agg": matched_a64["score_aggregation"], "score_thr": matched_a64["score_threshold"],
                **pz_m,
            })
            pop_rows.append({
                "model_id": mid, "display": SHORT_LABELS[mid], "protocol": "pop_cal200_recal0425",
                "fold_note": "O6" if is_loso else "all", "recal_feasible": pop_rc_feas,
                "mask_thr": pop_rc_cfg["mask_threshold"], "min_area": pop_rc_cfg["min_area"],
                "score_agg": pop_rc_cfg["score_aggregation"], "score_thr": pop_rc_cfg["score_threshold"],
                **pr_m,
            })
            for fl in pop_flights:
                f_ids = [iid for iid in pop_dev_ids if pop_splits["dev"]["flight_by_id"][iid] == fl]
                f_gt = [g for iid in f_ids for g in pop_dev_gt_img.get(iid, [])]
                for prot_lbl, pmap, thr_v in (("zeroshot_matched_a64", pz_p, 0.99), ("pop_cal200_recal0425", pr_p, float(pop_rc_cfg["score_threshold"]))):
                    ev_f = _esar(f_gt, [p for iid in f_ids for p in pmap.get(iid, [])], f_ids, confidence_threshold=thr_v)
                    op50_f = ev_f["operating_by_iou"]["iou50"]
                    pop_flight_rows.append({
                        "model_id": mid, "display": SHORT_LABELS[mid], "protocol": prot_lbl, "flight": fl,
                        "n_images": len(f_ids), "n_gt": len(f_gt),
                        "R25": round(float(ev_f["operating_by_iou"]["iou25"]["recall"]), 4),
                        "R50": round(float(op50_f["recall"]), 4),
                        "FP50_img": round(float(op50_f["fp_per_image"]), 4),
                        "AP50": round(float(ev_f["ap_by_iou"]["AP50"]), 4),
                    })
            if is_loso:
                f_r25, f_r50, f_fp50, f_ap50 = [], [], [], []
                for sc in _POS:
                    f_it = _build_prob_items(pop_splits["dev"]["metas"], pop_dev_probs_folds[(mid, sc)])
                    fm, _ = _eval_simple_split(f_it, pop_dev_ids, pop_dev_gt_img, pop_dev_gt_flat, matched_a64, extract_fn=_ecr, records_to_preds_fn=_rtp, eval_sar_fn=_esar)
                    f_r25.append(fm["R25"]); f_r50.append(fm["R50"]); f_fp50.append(fm["FP50_img"]); f_ap50.append(fm["AP50"])
                pop_rows.append({
                    "model_id": mid, "display": f"{SHORT_LABELS[mid]} (6-fold avg)", "protocol": "zeroshot_matched_a64_6fold_mean",
                    "fold_note": "mean_O1_O6", "recal_feasible": True,
                    "mask_thr": matched_a64["mask_threshold"], "min_area": matched_a64["min_area"],
                    "score_agg": matched_a64["score_aggregation"], "score_thr": matched_a64["score_threshold"],
                    "AP25": "", "AP50": round(float(np.mean(f_ap50)), 4), "AP75": "",
                    "R25": round(float(np.mean(f_r25)), 4), "R50": round(float(np.mean(f_r50)), 4), "R75": "",
                    "P50": "", "F1_50": "", "FP25_img": "", "FP50_img": round(float(np.mean(f_fp50)), 4),
                    "FROC25_0425": "", "FROC50_0425": "", "tp50": "", "fp50": "", "fn50": "",
                })
            print(
                f"  [Eval] {SHORT_LABELS[mid]:12s} | IR a64 R50={ir_m_a64['R50']:.3f} F1={ir_m_a64['F1_50']:.3f} | "
                f"AOS R25={am_a64['R25']:.3f} FP={am_a64['FP25']:.3f} | POP_ZS R50={pz_m['R50']:.3f} FP={pz_m['FP50_img']:.3f} | POP_RC R50={pr_m['R50']:.3f} FP={pr_m['FP50_img']:.3f}",
                flush=True,
            )

        # Save cached POP probs summary file (compact JSON provenance only)
        primary_summary = [
            {
                "model_id": mid,
                "display": SHORT_LABELS[mid],
                "ir_R50": ir_metrics_a64[mid]["R50"],
                "ir_FP50": ir_metrics_a64[mid]["FP50_img"],
                "ir_F1_50": ir_metrics_a64[mid]["F1_50"],
                "ir_AP50": ir_metrics_a64[mid]["AP50"],
                "aos_R25": aos_metrics_a64[mid]["R25"],
                "aos_FP25": aos_metrics_a64[mid]["FP25"],
                "aos_AP50": aos_metrics_a64[mid]["AP50"],
                "aos_empty_FP": aos_metrics_a64[mid]["empty_FP"],
                "pop_zs_R50": pop_zs_map[mid]["R50"],
                "pop_zs_FP50": pop_zs_map[mid]["FP50_img"],
                "pop_rc_R50": pop_rc_map[mid]["R50"],
                "pop_rc_FP50": pop_rc_map[mid]["FP50_img"],
            }
            for mid in model_ids
        ]

        # External benchmark provenance (locked AIResQ cited verbatim; ZIP NOT reopened)
        external_prov_rows = [
            {"benchmark": "ForestPersonsIR val600", "modality": "LWIR thermal (aerial forest)", "split_status": "non-TEST validation", "n_images": 600, "n_persons": 600, "best_model_or_ref": "ViT-L SAT / DINOvTree-B / ConvNeXt-T", "key_metric": f"R50={ir_metrics_a64['vitl16_sat_11_2']['R50']:.3f} / F1={ir_metrics_a64['dinovtree_qt_11_4']['F1_50']:.3f}", "source": "Stage 11.9 live (matched a64)"},
            {"benchmark": "Real AOS Zenodo 4024677", "modality": "LWIR integral/MV (O1-O6 + F8/F10)", "split_status": "non-TEST LOSO (F0-F7/F9/F11 locked)", "n_images": 40, "n_persons": 192, "best_model_or_ref": "ViT-S Pseudo / Arm 0 / ConvNeXt-T", "key_metric": f"R25={aos_metrics_a64['vits16_pseudo_16c7']['R25']:.3f} / FP={aos_metrics_a64['vits16_pseudo_16c7']['FP25']:.3f}", "source": "Stage 11.9 live (MR-25 a64)"},
            {"benchmark": "POP Song 2024 (F15/F16)", "modality": "LWIR grayscale (1024x1280)", "split_status": "non-TEST dev200 (protected_test900 locked)", "n_images": 200, "n_persons": 542, "best_model_or_ref": "Zero-shot a64 vs F13/F14 recal", "key_metric": f"ZS R50 max={max(r['pop_zs_R50'] for r in primary_summary):.3f} / RC R50 max={max(r['pop_rc_R50'] for r in primary_summary):.3f}", "source": "Stage 11.9 live"},
            {"benchmark": "AIResQ (Zenodo 17405074)", "modality": "LWIR thermal (640x512 & 1280x1024)", "split_status": "historical locked negative transfer (ZIP NOT reopened)", "n_images": 1988, "n_persons": 2643, "best_model_or_ref": "YOLO11s / Frozen MVR / LoRA MVR", "key_metric": "R50=0.0288 / 0.0076 / 0.0076 (FP=1.91/1.36/1.49)", "source": "docs/reports/phase16c2_airesq_locked_transfer_2026-12-10.md"},
        ]

        # =========================================================================
        # PHASE E — 4-Factor Ablation Matrix + B=5,000 Paired Bootstrap & Holm-Bonferroni
        # =========================================================================
        print(f"[Phase E] Computing 4-factor ablation matrix & B={args.bootstrap_resamples} paired bootstrap + Holm-Bonferroni...", flush=True)
        ablation_rows: list[dict[str, Any]] = []
        factor_pairs = [
            ("Supervision", "Pseudo − Box (ViT-S 16C.7)", "vits16_pseudo_16c7", "vits16_box_16c7", "a64"),
            ("Calibration", "cal_hpo − a64 (Arm 0)", "arm0_nodistill_11_6", "arm0_nodistill_11_6", "hpo_vs_a64"),
            ("Calibration", "cal_hpo − a64 (Arm 1)", "arm1_feat_kd_11_6", "arm1_feat_kd_11_6", "hpo_vs_a64"),
            ("Calibration", "cal_hpo − a64 (Arm 2)", "arm2_ctr_kd_11_7", "arm2_ctr_kd_11_7", "hpo_vs_a64"),
            ("Backbone/Pretrain", "ViT-L Web − ViT-S Web", "vitl16_web_11_3", "vits16_pseudo_16c7", "a64"),
            ("Backbone/Pretrain", "ViT-L SAT − ViT-L Web", "vitl16_sat_11_2", "vitl16_web_11_3", "a64"),
            ("Backbone/Pretrain", "ViT-L SAT − ViT-S Web", "vitl16_sat_11_2", "vits16_pseudo_16c7", "a64"),
            ("Backbone/Pretrain", "ConvNeXt-T − ViT-S Web", "convnext_tiny_11_5", "vits16_pseudo_16c7", "a64"),
            ("Backbone/Pretrain", "DINOvTree-B − ViT-B Web", "dinovtree_qt_11_4", "vitb16_web_11_4", "a64"),
            ("Distillation", "Arm 1 (Feat) − Arm 0 (a64)", "arm1_feat_kd_11_6", "arm0_nodistill_11_6", "a64"),
            ("Distillation", "Arm 2 (Ctr) − Arm 0 (a64)", "arm2_ctr_kd_11_7", "arm0_nodistill_11_6", "a64"),
            ("Distillation", "Arm 2 (Ctr) − Arm 1 (a64)", "arm2_ctr_kd_11_7", "arm1_feat_kd_11_6", "a64"),
        ]
        for fac, clbl, ma, mb, mode in factor_pairs:
            if mode == "hpo_vs_a64":
                d_ir = round(ir_metrics_hpo[ma]["R50"] - ir_metrics_a64[mb]["R50"], 4)
                d_aos = round(aos_metrics_hpo[ma]["R25"] - aos_metrics_a64[mb]["R25"], 4)
                ablation_rows.append({"factor": fac, "contrast": clbl, "delta_metric": "ir_R50", "delta_value": d_ir})
                ablation_rows.append({"factor": fac, "contrast": clbl, "delta_metric": "aos_R25", "delta_value": d_aos})
            else:
                ablation_rows.append({"factor": fac, "contrast": clbl, "delta_metric": "ir_R50", "delta_value": round(ir_metrics_a64[ma]["R50"] - ir_metrics_a64[mb]["R50"], 4)})
                ablation_rows.append({"factor": fac, "contrast": clbl, "delta_metric": "aos_R25", "delta_value": round(aos_metrics_a64[ma]["R25"] - aos_metrics_a64[mb]["R25"], 4)})
                ablation_rows.append({"factor": fac, "contrast": clbl, "delta_metric": "pop_zs_R50", "delta_value": round(pop_zs_map[ma]["R50"] - pop_zs_map[mb]["R50"], 4)})

        # Paired bootstrap across prespecified families
        contrasts_boot = [
            ("Pseudo−Box", "vits16_pseudo_16c7", "vits16_box_16c7"),
            ("ViT-L SAT−Web", "vitl16_sat_11_2", "vitl16_web_11_3"),
            ("ViT-L SAT−ViT-S", "vitl16_sat_11_2", "vits16_pseudo_16c7"),
            ("ConvNeXt−ViT-S", "convnext_tiny_11_5", "vits16_pseudo_16c7"),
            ("DINOvTree−ViT-B", "dinovtree_qt_11_4", "vitb16_web_11_4"),
            ("Arm1−Arm0", "arm1_feat_kd_11_6", "arm0_nodistill_11_6"),
            ("Arm2−Arm0", "arm2_ctr_kd_11_7", "arm0_nodistill_11_6"),
            ("Arm2−Arm1", "arm2_ctr_kd_11_7", "arm1_feat_kd_11_6"),
        ]
        B = int(args.bootstrap_resamples)
        bseed = int(cfg["bootstrap_seed"])
        boot_rows: list[dict[str, Any]] = []

        for clbl, ma, mb in contrasts_boot:
            # 1) IR val600 matched_a64 (n=600)
            ta, fa, fna, ga = _per_image_tp_fp_fn(i_va_ids, i_va_gt, ir_preds_a64[ma], score_thr=0.99, iou_thr=0.50)
            tb, fb, fnb, gb = _per_image_tp_fp_fn(i_va_ids, i_va_gt, ir_preds_a64[mb], score_thr=0.99, iou_thr=0.50)
            r_va = _per_image_recall_vec(ta, ga)
            r_vb = _per_image_recall_vec(tb, gb)
            f1_va = _per_image_f1_vec(ta, fa, fna)
            f1_vb = _per_image_f1_vec(tb, fb, fnb)
            for met, va, vb in (("R50", r_va, r_vb), ("FP50_img", fa, fb), ("F1_50", f1_va, f1_vb)):
                res = paired_bootstrap_with_effect_size(va, vb, n_resamples=B, seed=bseed, unit_label="image")
                boot_rows.append({"family": "ir_val600_matched_a64", "comparison": clbl, "metric": met, "source": "stage_11_9_live_B5000", **res})

            # 2) AOS MR-25 matched_a64 (viewpoint n=30, scene n=6)
            v_r_a, v_r_b, v_fp_a, v_fp_b = [], [], [], []
            sc_tot_a: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
            sc_tot_b: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
            for v in pos_vps:
                vid, sc = v["vp_id"], v["scene"]
                ta1, fa1, _, ga1 = _per_image_tp_fp_fn([vid], gt_vp_map, aos_preds_a64[ma], score_thr=aos_thrs_a64[ma][sc], iou_thr=0.25)
                tb1, fb1, _, gb1 = _per_image_tp_fp_fn([vid], gt_vp_map, aos_preds_a64[mb], score_thr=aos_thrs_a64[mb][sc], iou_thr=0.25)
                v_r_a.append(ta1[0] / max(1.0, ga1[0]))
                v_r_b.append(tb1[0] / max(1.0, gb1[0]))
                v_fp_a.append(fa1[0])
                v_fp_b.append(fb1[0])
                sc_tot_a[sc][0] += ta1[0]; sc_tot_a[sc][1] += fa1[0]; sc_tot_a[sc][2] += ga1[0]
                sc_tot_b[sc][0] += tb1[0]; sc_tot_b[sc][1] += fb1[0]; sc_tot_b[sc][2] += gb1[0]
            res_vp = paired_bootstrap_with_effect_size(v_r_a, v_r_b, n_resamples=B, seed=bseed, unit_label="viewpoint")
            boot_rows.append({"family": "aos_mr25_viewpoint_matched_a64", "comparison": clbl, "metric": "R25", "source": "stage_11_9_live_B5000", **res_vp})
            res_vfp = paired_bootstrap_with_effect_size(v_fp_a, v_fp_b, n_resamples=B, seed=bseed, unit_label="viewpoint")
            boot_rows.append({"family": "aos_mr25_viewpoint_matched_a64", "comparison": clbl, "metric": "FP25_img", "source": "stage_11_9_live_B5000", **res_vfp})
            scs = sorted(sc_tot_a.keys())
            res_sc = paired_bootstrap_with_effect_size(
                [sc_tot_a[s][0] / max(1.0, sc_tot_a[s][2]) for s in scs],
                [sc_tot_b[s][0] / max(1.0, sc_tot_b[s][2]) for s in scs],
                n_resamples=B, seed=bseed, unit_label="scene",
            )
            boot_rows.append({"family": "aos_mr25_scene_matched_a64", "comparison": clbl, "metric": "R25", "source": "stage_11_9_live_B5000", **res_sc})

            # 3) POP dev200 Zero-Shot & Recalibrated (n=200)
            pza, pfza, _, pgza = _per_image_tp_fp_fn(pop_dev_ids, pop_dev_gt_img, pop_preds_zs[ma], score_thr=0.99, iou_thr=0.50)
            pzb, pfzb, _, pgzb = _per_image_tp_fp_fn(pop_dev_ids, pop_dev_gt_img, pop_preds_zs[mb], score_thr=0.99, iou_thr=0.50)
            res_pz = paired_bootstrap_with_effect_size(_per_image_recall_vec(pza, pgza), _per_image_recall_vec(pzb, pgzb), n_resamples=B, seed=bseed, unit_label="image")
            boot_rows.append({"family": "pop_dev200_zeroshot_a64", "comparison": clbl, "metric": "R50", "source": "stage_11_9_live_B5000", **res_pz})
            pra, _, _, pgra = _per_image_tp_fp_fn(pop_dev_ids, pop_dev_gt_img, pop_preds_rc[ma], score_thr=float(pop_rc_cfgs[ma]["score_threshold"]), iou_thr=0.50)
            prb, _, _, pgrb = _per_image_tp_fp_fn(pop_dev_ids, pop_dev_gt_img, pop_preds_rc[mb], score_thr=float(pop_rc_cfgs[mb]["score_threshold"]), iou_thr=0.50)
            res_pr = paired_bootstrap_with_effect_size(_per_image_recall_vec(pra, pgra), _per_image_recall_vec(prb, pgrb), n_resamples=B, seed=bseed, unit_label="image")
            boot_rows.append({"family": "pop_dev200_recal0425", "comparison": clbl, "metric": "R50", "source": "stage_11_9_live_B5000", **res_pr})

        # 4) Attach Stage 11.8 preserved Tier 2 synthetic vis_BIoU family (explicit provenance)
        s118_boot_path = args.repo_root / "docs/publication/stage_11_8/paired_bootstrap_ci.csv"
        if s118_boot_path.is_file():
            for r in _read_csv(s118_boot_path):
                if r["dataset"] == "Syn_MR29_occ0_60" and r["metric"] == "vis_BIoU":
                    boot_rows.append({
                        "family": "synthetic_boundary_tier2",
                        "comparison": r["contrast"],
                        "metric": "vis_BIoU",
                        "source": "stage_11_8_preserved_B2000",
                        "unit": "target",
                        "n_units": int(r["n_units"]),
                        "val_a": float(r["rate_b"]),
                        "val_b": float(r["rate_a"]),
                        "diff": float(r["delta_b_minus_a"]),
                        "ci_low": float(r["ci_low"]),
                        "ci_high": float(r["ci_high"]),
                        "sd_diff": "",
                        "cohens_dz": "",
                        "wins_a": "",
                        "ties": "",
                        "wins_b": "",
                        "p_raw": max(float(r["p_two_sided_approx"]), 1.0 / 2001.0),
                        "p_exact_signflip": "",
                        "small_sample_note": "preserved Stage 11.8 B=2,000 exact target draw",
                    })

        # Apply exact Holm-Bonferroni correction independently within each family
        apply_family_holm_correction(boot_rows, family_key="family", p_key="p_raw", alpha=0.05)

        # Round float formatting cleanly for CSV export
        for r in boot_rows:
            for k in ("val_a", "val_b", "diff", "ci_low", "ci_high", "sd_diff", "cohens_dz", "p_exact_signflip"):
                if isinstance(r.get(k), float):
                    r[k] = round(r[k], 5)
            if isinstance(r.get("p_raw"), float):
                r["p_raw"] = round(r["p_raw"], 6)

        # =========================================================================
        # PHASE F — Figures, Cumulative 81-Sheet Workbook, CSV/JSON & Online W&B
        # =========================================================================
        print("[Phase F] Generating 7 figures, 81-sheet workbook, sanitized exports & W&B...", flush=True)
        fig_names = _generate_figures(
            fig_dir, boot_rows, ablation_rows, ms_per_run, ms_summary_rows,
            cal_stab_rows, pop_rows, ir_seq_rows, aos_scene_rows, primary_summary,
        )

        # Export sanitized Unix-LF CSVs to docs/publication/stage_11_9/
        _write_csv(repo_stage_dir / "four_factor_ablation_matrix.csv", ablation_rows)
        _write_csv(repo_stage_dir / "paired_bootstrap_holm_ci.csv", boot_rows)
        _write_csv(repo_stage_dir / "multiseed_per_run.csv", ms_per_run)
        _write_csv(repo_stage_dir / "multiseed_summary.csv", ms_summary_rows)
        _write_csv(repo_stage_dir / "multiseed_checkpoints.csv", ms_ckpt_inv)
        _write_csv(repo_stage_dir / "calibration_stability_cal100.csv", cal_stab_rows)
        _write_csv(repo_stage_dir / "pop_dev200_transfer.csv", pop_rows)
        _write_csv(repo_stage_dir / "pop_dev200_per_flight.csv", pop_flight_rows)
        _write_csv(repo_stage_dir / "ir_val600_per_sequence.csv", ir_seq_rows)
        _write_csv(repo_stage_dir / "aos_mr25_per_scene.csv", aos_scene_rows)
        _write_csv(repo_stage_dir / "primary_models_summary.csv", primary_summary)
        _write_csv(repo_stage_dir / "external_benchmark_provenance.csv", external_prov_rows)

        # Cumulative 81-sheet workbook (71 preserved Stage 11.8 + 10 Stage 11.9)
        overview_rows = [
            {"key": "stage", "value": "11.9"},
            {"key": "status", "value": "completed_awaiting_approval"},
            {"key": "device", "value": str(device)},
            {"key": "bootstrap_resamples", "value": B},
            {"key": "cal_bootstrap_resamples", "value": int(args.cal_bootstrap_resamples)},
            {"key": "multiseed_seeds", "value": str(cfg["multiseed"]["seeds"])},
            {"key": "protected_test_accessed", "value": "false"},
            {"key": "airesq_zip_reopened", "value": "false"},
            {"key": "elapsed_seconds", "value": round(time.perf_counter() - t0, 1)},
        ]
        n_sheets = _build_cumulative_wb(
            wb_in,
            wb_out,
            {
                "S11_9_Overview": overview_rows,
                "S11_9_4Factor_Ablation": ablation_rows,
                "S11_9_Bootstrap_Holm": boot_rows,
                "S11_9_MultiSeed_Runs": ms_per_run,
                "S11_9_MultiSeed_Summary": ms_summary_rows,
                "S11_9_Cal_Stability": cal_stab_rows,
                "S11_9_POP_Transfer": pop_rows,
                "S11_9_POP_Flights": pop_flight_rows,
                "S11_9_IR_Sequences": ir_seq_rows,
                "S11_9_External_Prov": external_prov_rows,
            },
        )
        wb_out_sha = _sha256(wb_out)

        # Re-verify ALL 8 preserved workbooks remain byte-identical after write
        for lbl, (rel, exp) in cfg["preserved_workbooks"].items():
            got = _sha256(art / rel)
            if got != exp:
                raise RuntimeError(f"POST-RUN preserved workbook {lbl} hash mismatch: {got} != {exp}")

        # Summary JSON (zero /Users/ paths)
        summary_json = {
            "stage": "11.9",
            "experiment_id": cfg["experiment_id"],
            "status": "completed_awaiting_approval",
            "device": str(device),
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
            "bootstrap_resamples": B,
            "calibration_bootstrap_resamples": int(args.cal_bootstrap_resamples),
            "protected_test_accessed": False,
            "airesq_zip_reopened": False,
            "stage_11_10_started": False,
            "manuscript_writing_started": False,
            "multiseed_new_checkpoints": len(ms_ckpt_inv),
            "workbook_sheets": n_sheets,
            "workbook_out_sha256": wb_out_sha,
            "preserved_workbooks_sha256": preserved_shas,
            "figures": fig_names,
            "pop_dataset_stats": {
                "cal200_images": len(pop_splits["cal"]["image_ids"]),
                "cal200_persons": len(pop_splits["cal"]["gt_flat"]),
                "cal200_median_max_side_px": round(pop_splits["cal"]["median_max_side_px"], 2),
                "dev200_images": len(pop_splits["dev"]["image_ids"]),
                "dev200_persons": len(pop_splits["dev"]["gt_flat"]),
                "dev200_median_max_side_px": round(pop_splits["dev"]["median_max_side_px"], 2),
            },
            "holm_significant_counts": {
                fam: {
                    "total": sum(1 for r in boot_rows if r["family"] == fam),
                    "sig_raw_05": sum(1 for r in boot_rows if r["family"] == fam and r["sig_raw_05"]),
                    "sig_holm_05": sum(1 for r in boot_rows if r["family"] == fam and r["sig_holm_05"]),
                }
                for fam in cfg["holm_families"]
            },
            "wandb_run_url": getattr(tracker, "url", "") or "",
        }
        (repo_stage_dir / "stage_11_9_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")

        # Online W&B summary & tables
        _wlog({
            "summary/elapsed_seconds": summary_json["elapsed_seconds"],
            "summary/workbook_sheets": n_sheets,
            "summary/multiseed_new_ckpts": len(ms_ckpt_inv),
            "summary/pop_max_zs_R50": max(r["pop_zs_R50"] for r in primary_summary),
            "summary/pop_max_rc_R50": max(r["pop_rc_R50"] for r in primary_summary),
            "summary/boot_total_tests": len(boot_rows),
            "summary/boot_sig_raw": sum(1 for r in boot_rows if r["sig_raw_05"]),
            "summary/boot_sig_holm": sum(1 for r in boot_rows if r["sig_holm_05"]),
        })
        if getattr(tracker, "run", None) is not None and hasattr(tracker, "log_image"):
            for fn in fig_names:
                tracker.log_image(f"figures/{fn.replace('.png', '')}", fig_dir / fn)
        print(f"[DONE] Stage 11.9 completed in {summary_json['elapsed_seconds']}s | sheets={n_sheets} | wb_sha={wb_out_sha[:16]}...", flush=True)
    finally:
        tracker.finish()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
