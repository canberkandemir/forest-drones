#!/usr/bin/env python3
"""Stage 11.4: DINOvTree Architecture, Forest Representation & Transfer Learning Investigation.

Controlled 4-arm ViT-B/16 (768-dim, blocks 3/6/9/12, exact FP32) comparison:
  - Arm A (vitb_web_base):     Generic DINOv3 ViT-B/16 Web + DinoUNetInspired
  - Arm B (vitb_web_attn):     Generic DINOv3 ViT-B/16 Web + DinoUNetWithQueryAdapter (spatial)
  - Arm C (dinovtree_qt_base): Forest-fine-tuned DINOvTree-B (Quebec Trees) + DinoUNetInspired
  - Arm D (dinovtree_qt_attn): Forest-fine-tuned DINOvTree-B (Quebec Trees) + DinoUNetWithQueryAdapter
  + Spatial-Collapse Diagnostic (vitb_web_global_collapse) on ForestPersonsIR.

Benchmarks (ALL protected TEST splits strictly locked):
  1. ForestPersons RGB scene-disjoint protocol_v8 (train400 -> cal100 -> eval200, box_mask)
  2. ForestPersonsIR thermal (train400 -> cal100 -> val600, Otsu thermal_pseudo_mask)
  3. Real AOS thermal Zenodo 4024677 (40 non-TEST vps, 192 GT, canonical MR-25 N=16/R=5.5)
  4. Feature representation & attention-map analysis (native DINOvTree + spatial-query adapter)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device


PRESERVED_WORKBOOK_116_SHA256 = (
    "0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b"
)
PRESERVED_WORKBOOK_11_2_SHA256 = (
    "8d1543c83a0ed57b9d3ecc851d80974bb4aa51d32d17bca9eb2cd5554d1d8991"
)
PRESERVED_WORKBOOK_11_3_SHA256 = (
    "e1de0e686121360f379138b76e6d2f200afb0b1cd56bbe84ebb5e631d697bc16"
)
ARMS = (
    ("vitb_web_base", "vitb_web", "base", "A: ViT-B Web + Dino U-Net"),
    ("vitb_web_attn", "vitb_web", "spatial_query", "B: ViT-B Web + SpatialQuery Attn"),
    ("dinovtree_qt_base", "dinovtree_qt", "base", "C: DINOvTree-B QT + Dino U-Net"),
    ("dinovtree_qt_attn", "dinovtree_qt", "spatial_query", "D: DINOvTree-B QT + SpatialQuery Attn"),
)
DISP_MAP = {k: lbl for k, _, _, lbl in ARMS}


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_4_dinovtree_transfer.json")
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--workbook-in", type=Path, default=None)
    p.add_argument("--workbook-out", type=Path, default=None)
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--skip-cached", action="store_true")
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
        for k in r:
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _device_peak_bytes(device: torch.device, cur: int = 0) -> int:
    if device.type == "mps":
        torch.mps.synchronize()
        return max(cur, int(torch.mps.driver_allocated_memory()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        return max(cur, int(torch.cuda.max_memory_allocated(device)))
    return cur


def _dice_iou(logits: torch.Tensor, targets: torch.Tensor, thr: float = 0.5) -> tuple[float, float]:
    preds = (torch.sigmoid(logits) >= thr).float()
    t = (targets >= 0.5).float()
    inter = (preds * t).sum(dim=(1, 2, 3))
    dd = preds.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    du = dd - inter
    dice = torch.where(dd > 0, (2.0 * inter) / dd.clamp_min(1e-6), torch.ones_like(inter))
    iou = torch.where(du > 0, inter / du.clamp_min(1e-6), torch.ones_like(inter))
    return float(dice.mean().item()), float(iou.mean().item())


def _load_rgb_partition(
    data_root: Path,
    manifest_path: Path,
    ann_by_img: dict[int, list[dict[str, Any]]],
    *,
    image_size: tuple[int, int] = (256, 320),
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[int, list[Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recs = sorted(manifest["images"], key=lambda r: int(r["image_id"]))
    n = len(recs)
    h, w = image_size
    imgs = np.empty((n, 3, h, w), dtype=np.float32)
    masks = np.zeros((n, 1, h, w), dtype=np.float32)
    meta_out: list[dict[str, Any]] = []
    gt_map: dict[int, list[Any]] = defaultdict(list)

    for i, r in enumerate(recs):
        iid = int(r["image_id"])
        fn = str(r["file_name"])
        sw, sh = int(r["width"]), int(r["height"])
        with Image.open(data_root / "images" / fn) as im:
            rgb = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        imgs[i] = np.transpose(rgb, (2, 0, 1))
        for a in ann_by_img.get(iid, []):
            bx, by, bw, bh = [float(v) for v in a["bbox"]]
            if bw <= 0 or bh <= 0:
                continue
            x1 = max(0, int(round(bx * w / sw))); x2 = min(w, max(x1 + 1, int(round((bx + bw) * w / sw))))
            y1 = max(0, int(round(by * h / sh))); y2 = min(h, max(y1 + 1, int(round((by + bh) * h / sh))))
            masks[i, 0, y1:y2, x1:x2] = 1.0
            vis = a.get("attributes", {}).get("visibility_level")
            gt_map[iid].append(EvaluationGroundTruth(iid, int(a["id"]), [bx, by, bx + bw, by + bh], int(vis) if vis is not None else None))
        meta_out.append({"image_id": iid, "file_name": fn, "source_size": (sw, sh), "folder": str(r.get("folder", fn.split("/")[0]))})
    return imgs, masks, meta_out, gt_map


def _load_ir_arrays(
    ir_root: Path,
    split: str,
    mask_mode: str,
    *,
    seed: int = 20261210,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    ds = ThermalMaskDataset(ir_root, split, mask_mode=mask_mode, training=False, seed=seed)
    n = len(ds)
    imgs = np.empty((n, 3, 256, 320), dtype=np.float32)
    masks = np.empty((n, 1, 256, 320), dtype=np.float32)
    metas: list[dict[str, Any]] = []
    for i in range(n):
        it = ds[i]
        imgs[i] = it["image"].numpy()
        masks[i] = it["mask"].numpy()
        metas.append({"image_id": int(it["image_id"]), "file_name": str(it["file_name"]), "source_size": (int(it["source_width"]), int(it["source_height"]))})
    return imgs, masks, metas


@torch.inference_mode()
def _extract_vitb_features_to_mm(
    base_model: torch.nn.Module,
    imgs_np: np.ndarray,
    mm_path: Path,
    device: torch.device,
    *,
    batch_size: int = 8,
    label: str = "",
) -> tuple[np.memmap, float]:
    n = len(imgs_np)
    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n, 4, 768, 16, 20))
    t0 = time.perf_counter()
    base_model.to(device).eval()
    for i0 in range(0, n, batch_size):
        xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
        grids = base_model.extract_semantic_grids(xb)
        mm[i0 : i0 + len(xb)] = torch.stack(grids, dim=1).cpu().numpy().astype(np.float32, copy=False)
    mm.flush()
    dt = time.perf_counter() - t0
    if label:
        print(f"    [feat] {label}: {n} imgs in {dt:.1f}s ({(dt / max(1, n)) * 1000:.1f} ms/img)", flush=True)
    return mm, dt


def _train_decoder_on_cached(
    model: torch.nn.Module,
    tr_imgs_orig: np.ndarray,
    tr_masks_orig: np.ndarray,
    tr_imgs_flip: np.ndarray,
    tr_masks_flip: np.ndarray,
    mm_orig: np.memmap,
    mm_flip: np.memmap,
    ca_imgs: np.ndarray,
    ca_masks: np.ndarray,
    mm_cal: np.memmap,
    device: torch.device,
    *,
    epochs: int = 10,
    batch_size: int = 4,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 5.0,
    seed: int = 20261210,
    arm_tag: str = "",
) -> tuple[list[dict[str, Any]], float, int]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    crit = BinarySegmentationLoss()
    n_tr = len(tr_imgs_orig)
    n_ca = len(ca_imgs)

    # Bit-exact check on batch 0
    model.eval()
    with torch.inference_mode():
        xb0 = torch.from_numpy(tr_imgs_orig[:2]).to(device=device, dtype=torch.float32)
        gb0 = [torch.from_numpy(np.array(mm_orig[:2, li], copy=True)).to(device=device, dtype=torch.float32) for li in range(4)]
        diff = float((model(xb0) - model.forward_from_semantic_grids(xb0, gb0)).abs().max().item())
        if diff > 1e-4:
            raise RuntimeError(f"Cached vs online mismatch for {arm_tag}: {diff}")

    hist: list[dict[str, Any]] = []
    peak = 0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        gen = torch.Generator().manual_seed(seed + ep)
        order = torch.randperm(n_tr, generator=gen).tolist()
        flips = [random.Random(seed + ep * n_tr + idx).random() < 0.5 for idx in range(n_tr)]
        ls = bs = ds = 0.0
        steps = 0
        for i0 in range(0, n_tr, batch_size):
            bidx = order[i0 : i0 + batch_size]
            xb_l, yb_l = [], []
            gb = np.empty((len(bidx), 4, 768, 16, 20), dtype=np.float32)
            for j, idx in enumerate(bidx):
                if flips[idx]:
                    xb_l.append(tr_imgs_flip[idx]); yb_l.append(tr_masks_flip[idx]); gb[j] = mm_flip[idx]
                else:
                    xb_l.append(tr_imgs_orig[idx]); yb_l.append(tr_masks_orig[idx]); gb[j] = mm_orig[idx]
            xb = torch.from_numpy(np.stack(xb_l, 0)).to(device=device, dtype=torch.float32)
            yb = torch.from_numpy(np.stack(yb_l, 0)).to(device=device, dtype=torch.float32)
            gd = torch.from_numpy(gb).to(device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            logits = model.forward_from_semantic_grids(xb, [gd[:, li] for li in range(4)])
            losses = crit(logits, yb)
            loss = losses["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {arm_tag} ep {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            ls += float(loss.detach().cpu()); bs += float(losses["bce"].detach().cpu()); ds += float(losses["dice"].detach().cpu())
            steps += 1
            peak = _device_peak_bytes(device, peak)

        model.eval()
        cl = cd = ci = 0.0; cs = 0
        with torch.inference_mode():
            for i0 in range(0, n_ca, batch_size):
                xb = torch.from_numpy(ca_imgs[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
                yb = torch.from_numpy(ca_masks[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
                gd = torch.from_numpy(np.array(mm_cal[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32)
                lg = model.forward_from_semantic_grids(xb, [gd[:, li] for li in range(4)])
                lo = crit(lg, yb)
                dv, iv = _dice_iou(lg, yb)
                cl += float(lo["loss"].item()); cd += dv; ci += iv; cs += 1
        hist.append({
            "arm": arm_tag, "epoch": ep,
            "train_loss": round(ls / max(1, steps), 5),
            "train_bce": round(bs / max(1, steps), 5),
            "train_dice_loss": round(ds / max(1, steps), 5),
            "cal_loss": round(cl / max(1, cs), 5),
            "cal_dice": round(cd / max(1, cs), 5),
            "cal_iou": round(ci / max(1, cs), 5),
        })
    dt = time.perf_counter() - t0
    print(f"    [train] {arm_tag:26s} | {epochs} ep in {dt:.1f}s | loss={hist[-1]['train_loss']:.4f} cal_dice={hist[-1]['cal_dice']:.4f} (eq={diff:.1e})", flush=True)
    return hist, dt, peak


@torch.inference_mode()
def _infer_probs_cached(
    model: torch.nn.Module,
    imgs_np: np.ndarray,
    mm: np.memmap,
    metas: list[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    model.eval()
    out: list[dict[str, Any]] = []
    for i0 in range(0, len(imgs_np), batch_size):
        xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
        gd = torch.from_numpy(np.array(mm[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32)
        ps = torch.sigmoid(model.forward_from_semantic_grids(xb, [gd[:, li] for li in range(4)])).squeeze(1).cpu().numpy().astype(np.float32)
        for j in range(len(xb)):
            m = metas[i0 + j]
            out.append({"image_id": m["image_id"], "file_name": m["file_name"], "source_size": m["source_size"], "prob": ps[j]})
    return out


def _eval_dense_split(
    dataset_label: str,
    arm_id: str,
    display: str,
    regime: str,
    cfg: dict[str, Any],
    probs: list[dict[str, Any]],
    ids: list[int],
    gt_map: dict[int, list[Any]],
    gt_flat: list[Any],
    trainable_params: int,
) -> tuple[dict[str, Any], dict[int, list[Any]]]:
    mthr = float(cfg["mask_threshold"])
    ma = int(cfg["min_area"])
    agg = str(cfg["score_aggregation"])
    sthr = float(cfg["score_threshold"])
    recs = extract_component_records(probs, mthr)
    pby = records_to_predictions(recs, min_area=ma, score_aggregation=agg)
    pflat = [p for iid in ids for p in pby[iid]]
    coco = evaluate_coco_style(gt_flat, pflat, ids)
    sar = evaluate_sar_detection_suite(gt_flat, pflat, ids, confidence_threshold=sthr)
    op25, op50, op75 = sar["operating_by_iou"]["iou25"], sar["operating_by_iou"]["iou50"], sar["operating_by_iou"]["iou75"]
    by_vis = evaluate_custom_metrics(gt_map, pby, ids, sthr, 0.50).get("by_visibility", {})
    cand50 = float(evaluate_custom_metrics(gt_map, pby, ids, 0.0, 0.50)["overall"]["recall"])
    cand25 = float(evaluate_custom_metrics(gt_map, pby, ids, 0.0, 0.25)["overall"]["recall"])

    row = {
        "dataset": dataset_label, "arm_id": arm_id, "display": display, "regime": regime,
        "trainable_params": trainable_params,
        "mask_thr": mthr, "min_area": ma, "score_agg": agg, "score_thr": sthr,
        "AP": round(float(coco["AP"]), 4),
        "AP25": round(float(sar["ap_by_iou"]["AP25"]), 4),
        "AP50": round(float(coco["AP50"]), 4),
        "AP75": round(float(coco["AP75"]), 4),
        "AR100": round(float(coco["AR_by_max_dets"]["100"]), 4),
        "R25": round(float(op25["recall"]), 4),
        "R50": round(float(op50["recall"]), 4),
        "R75": round(float(op75["recall"]), 4),
        "P50": round(float(op50["precision"]), 4),
        "F1_50": round(float(op50["f1"]), 4),
        "FP50_img": round(float(op50["fp_per_image"]), 4),
        "R20": round(float(by_vis.get("20", {}).get("recall", 0.0)), 4),
        "R40": round(float(by_vis.get("40", {}).get("recall", 0.0)), 4),
        "R70": round(float(by_vis.get("70", {}).get("recall", 0.0)), 4),
        "R100": round(float(by_vis.get("100", {}).get("recall", 0.0)), 4),
        "FROC25_0425": round(float(sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"]), 4),
        "FROC50_0425": round(float(sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]["0.425"]), 4),
        "cand_cov25": round(cand25, 4),
        "cand_cov50": round(cand50, 4),
        "ctr_err50_px": round(op50["center_error_px_median"], 2) if not math.isnan(op50["center_error_px_median"]) else None,
        "area_ratio50": round(op50["pred_to_gt_area_ratio_median"], 3) if not math.isnan(op50["pred_to_gt_area_ratio_median"]) else None,
    }
    return row, pby


def _build_cumulative_wb(wb_in: Path, wb_out: Path, sheets: dict[str, list[dict[str, Any]]]) -> int:
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill

    wb = load_workbook(wb_in)
    hfill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hfont = Font(bold=True, color="FFFFFF")
    for title, rows in sheets.items():
        sn = title[:31]
        if sn in wb.sheetnames:
            del wb[sn]
        ws = wb.create_sheet(title=sn)
        if not rows:
            ws.append(["status"]); ws.append(["no_rows"]); continue
        cols: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    cols.append(k); seen.add(k)
        ws.append(cols)
        for c in ws[1]:
            c.fill = hfill; c.font = hfont
        for r in rows:
            ws.append([json.dumps(r.get(k)) if isinstance(r.get(k), (list, dict)) else r.get(k) for k in cols])
    wb_out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(wb_out)
    n = len(wb.sheetnames)
    wb.close()
    return n


def _generate_figures(
    fig_dir: Path,
    drift_rows: list[dict[str, Any]],
    rgb_rows: list[dict[str, Any]],
    ir_rows: list[dict[str, Any]],
    aos_rows: list[dict[str, Any]],
    feat_rows: list[dict[str, Any]],
    veg_rows: list[dict[str, Any]],
    attn_panels: list[dict[str, Any]],
    collapse_rows: list[dict[str, Any]],
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    cols_m = {
        "vitb_web_base": "#64748B",
        "vitb_web_attn": "#0F766E",
        "dinovtree_qt_base": "#2563EB",
        "dinovtree_qt_attn": "#7C3AED",
    }

    # 1. Per-block L2 fine-tuning drift (DINOvTree-B QT vs Generic ViT-B/16 Web)
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    bs = [r["block"] for r in drift_rows]
    ax.plot(bs, [r["qkv_rel_l2_pct"] for r in drift_rows], marker="o", lw=2, label="Attention QKV", color="#1D4ED8")
    ax.plot(bs, [r["mlp_up_rel_l2_pct"] for r in drift_rows], marker="s", lw=2, label="MLP Up Proj", color="#0F766E")
    ax.plot(bs, [r["mlp_dn_rel_l2_pct"] for r in drift_rows], marker="^", lw=2, label="MLP Down Proj", color="#D97706")
    ax.set_xticks(bs); ax.set_xlabel("Transformer Block (1–12)")
    ax.set_ylabel("Relative L2 Weight Drift (%)")
    ax.set_title("DINOvTree-B (Quebec Trees) vs. Generic DINOv3 ViT-B/16 Web — Full Fine-Tuning Drift")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    p = fig_dir / "01_dinovtree_weight_drift_by_block.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 2. ForestPersons RGB & IR 4-arm bars
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, rows_ds, ttl in [
        (axes[0], [r for r in rgb_rows if r["regime"] == "cal_hpo_0.425"], "ForestPersons RGB (Scene-Disjoint eval200)"),
        (axes[1], [r for r in ir_rows if r["regime"] == "cal_hpo_0.425"], "ForestPersonsIR Thermal (val600)"),
    ]:
        x = np.arange(len(rows_ds)); w = 0.19
        for i, (m, col, ml) in enumerate([("AP", "#0F766E", "AP"), ("AP50", "#1D4ED8", "AP50"), ("AP75", "#7C3AED", "AP75"), ("R50", "#D97706", "R50")]):
            ax.bar(x + (i - 1.5) * w, [r[m] for r in rows_ds], w, label=ml, color=col)
        ax.set_xticks(x, ["A: Web\nBase", "B: Web\nAttn", "C: DTree\nBase", "D: DTree\nAttn"], fontsize=8.5)
        ax.set_ylim(0, 1.15); ax.set_title(ttl); ax.grid(axis="y", alpha=0.3); ax.legend(ncol=4, loc="upper center", fontsize=8)
    fig.suptitle("Stage 11.4: Controlled 4-Arm ViT-B/16 Transfer (Indep. cal ≤ 0.425 FP/img)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = fig_dir / "02_rgb_and_ir_4arm_comparison.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 3. AOS Canonical MR-25 4-arm vs preserved baselines
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    mr_rows = [r for r in aos_rows if r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr" or r["regime"] == "preserved_baseline"]
    lbls = [r["display_label"] for r in mr_rows]
    yx = np.arange(len(lbls))
    bcols = [cols_m.get(r["model_key"], "#94A3B8") for r in mr_rows]
    for ax, col_k, ttl in [(axes[0], "FROC25_0425", "Pooled FROC25@0.425"), (axes[1], "LOSO_R25", "6-Fold LOSO R25 (≤0.425 cal)")]:
        vals = [float(r[col_k] or 0.0) for r in mr_rows]
        ax.barh(yx, vals, color=bcols, alpha=0.92)
        ax.set_yticks(yx, lbls, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 1.12)
        ax.set_title(ttl); ax.grid(axis="x", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=7.5)
    fig.suptitle("Stage 11.4: Real AOS (Zenodo 4024677, 40 non-TEST vps) — DINOvTree-B vs. Baselines", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = fig_dir / "03_aos_mr25_4arm_vs_baselines.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 4. Feature separation + Spatial-Collapse diagnostic + Empty-forest veg FP
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    stages = [1, 2, 3, 4]
    for mk, lbl, col in [("vitb_web", "ViT-B Web (Generic)", "#64748B"), ("dinovtree_qt", "DINOvTree-B QT (Forest)", "#2563EB")]:
        for ds, ls in [("RGB_eval200_strat60", "-"), ("IR_val600_strat60", "--"), ("AOS_pos_30vp", ":")]:
            vals = [next(r["centroid_auroc"] for r in feat_rows if r["dataset"] == ds and r["backbone"] == mk and r["stage_idx"] == st) for st in stages]
            axes[0].plot(stages, vals, marker="o", ls=ls, color=col, lw=1.7, label=f"{lbl} ({ds.split('_')[0]})")
    axes[0].set_xticks(stages, ["B3", "B6", "B9", "B12"]); axes[0].set_ylim(0.5, 1.0)
    axes[0].set_ylabel("Person/Bg Centroid AUROC"); axes[0].set_title("Layer-wise Person vs. Forest Separation")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=6.5)

    # Global collapse vs spatial query vs base on IR val600
    cl_lbls = [r["display"] for r in collapse_rows]
    cx = np.arange(len(cl_lbls))
    axes[1].bar(cx - 0.18, [r["AP50"] for r in collapse_rows], 0.35, label="AP50", color="#1D4ED8")
    axes[1].bar(cx + 0.18, [r["AP75"] for r in collapse_rows], 0.35, label="AP75", color="#7C3AED")
    axes[1].set_xticks(cx, ["Base", "Spatial\nQuery", "Global\nCollapse"], fontsize=8.5)
    axes[1].set_ylim(0, 1.08); axes[1].set_title("Spatial Preservation vs. Global Collapse (IR)"); axes[1].grid(axis="y", alpha=0.3); axes[1].legend(fontsize=8)

    ex = np.arange(2)
    for idx, (ak, _, _, _) in enumerate(ARMS):
        vals = [next(r["comp_ge64_per_img_030"] for r in veg_rows if r["arm_id"] == ak and r["scene"] == sc) for sc in ("F8", "F10")]
        axes[2].bar(ex + (idx - 1.5) * 0.2, vals, 0.2, label=ak, color=cols_m[ak])
    axes[2].set_xticks(ex, ["F8 (empty)", "F10 (empty)"]); axes[2].set_ylabel("Raw Comps (≥0.30, area≥64)/img")
    axes[2].set_title("Empty-Forest Vegetation FP (Single View)"); axes[2].grid(axis="y", alpha=0.3); axes[2].legend(fontsize=6.5)
    fig.suptitle("Stage 11.4: Representation Separation, Spatial Collapse & Vegetation Clutter", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = fig_dir / "04_feature_sep_collapse_and_veg_fp.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 5. Native DINOvTree & SpatialQuery attention maps + FP32 prob maps (6 columns)
    if attn_panels:
        nr = len(attn_panels)
        fig, axes = plt.subplots(nr, 6, figsize=(17.5, 3.0 * nr))
        if nr == 1:
            axes = np.expand_dims(axes, axis=0)
        for ri, pnl in enumerate(attn_panels):
            axes[ri, 0].imshow(pnl["img"])
            for bx in pnl["gt_boxes"]:
                x1, y1, x2, y2 = bx
                axes[ri, 0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.3, ec="#22C55E", fc="none"))
            axes[ri, 0].set_title(f"{pnl['title']}\nInput+GT", fontsize=7.5)
            axes[ri, 1].imshow(pnl["native_cls_attn"], cmap="viridis"); axes[ri, 1].set_title("Native DINOvTree\nCLS Query Attn", fontsize=7.5)
            axes[ri, 2].imshow(pnl["native_h_attn"], cmap="viridis"); axes[ri, 2].set_title("Native DINOvTree\nHeight Query Attn", fontsize=7.5)
            axes[ri, 3].imshow(pnl["adapted_attn"], cmap="plasma"); axes[ri, 3].set_title("Arm D SpatialQuery\nScale-4 Attn", fontsize=7.5)
            axes[ri, 4].imshow(pnl["prob_arm_a"], cmap="magma", vmin=0, vmax=1); axes[ri, 4].set_title("Arm A (Web Base)\nFP32 Prob", fontsize=7.5)
            axes[ri, 5].imshow(pnl["prob_arm_d"], cmap="magma", vmin=0, vmax=1); axes[ri, 5].set_title("Arm D (DTree+Attn)\nFP32 Prob", fontsize=7.5)
            for ci in range(6):
                axes[ri, ci].axis("off")
        fig.suptitle("Stage 11.4: Native DINOvTree Attention vs. Adapted Spatial-Query Attention & Prob Maps", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        p = fig_dir / "05_attention_maps_and_probmaps.png"
        fig.savefig(p, dpi=150); plt.close(fig); saved.append(p.name)

    return saved


def main() -> None:
    args = parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Stage 11.4 requires mandatory online W&B tracking (--wandb-mode online).")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as _patches
    import matplotlib.pyplot as _plt
    from transformers import AutoModel as _AutoModel
    from forestpersons import aos_pose_correction as _apc
    from forestpersons import aos_visibility as _av
    from forestpersons.evaluation import (
        EvaluationGroundTruth as _EGT,
        EvaluationPrediction as _EP,
        evaluate_coco_style as _ecoco,
        evaluate_custom_metrics as _ecustom,
        evaluate_sar_detection_suite as _esar,
    )
    from forestpersons.mr25_multiview_fusion import (
        fuse_projected_detections as _fpd,
        project_multiview_detections as _pmd,
    )
    from forestpersons.segmentation import (
        BinarySegmentationLoss as _BSL,
        DinoUNetInspired as _DUI,
        load_coco_split as _lcs,
        verify_split_sequences as _vss,
    )
    from forestpersons.segmentation.dinovtree_transfer import (
        DinoUNetWithQueryAdapter as _DUQA,
        EXPECTED_QUEBECTREES_SHA256 as _EQT,
        NativeDINOvTreeAttentionProbe as _NDAP,
        compute_sha256 as _csha,
        inspect_dinovtree_checkpoint as _idc,
        map_dinovtree_backbone_state_to_hf as _mdbh,
    )
    from forestpersons.segmentation.stage11_3_analysis import (
        linear_cka as _lcka,
        paired_ratio_bootstrap_ci as _prb,
        patch_person_background_separation as _ppbs,
    )
    from forestpersons.segmentation.vitl_dino_unet import (
        build_dino_unet_from_spec as _bdu,
        compute_file_sha256 as _cfsha,
        get_backbone_spec as _gbs,
    )
    from scripts import run_stage11_2_vitl_sat493m_dino_unet as _s11_2
    from scripts import run_stage11_3_vitl_web_comparison as _s11_3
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
        CALIBRATION_FP_BUDGETS as _CFB,
        MASK_THRESHOLDS as _P7MT,
        MIN_AREAS as _P7MA,
        SCORE_AGGREGATIONS as _P7SA,
        SCORE_THRESHOLDS as _P7ST,
        extract_component_records as _ecr,
        load_eval_gt_with_sequences as _leg,
        records_to_predictions as _rtp,
        run_calibration_grid_search as _rcgs,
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
    globals().update({
        "patches": _patches, "plt": _plt, "av": _av,
        "EvaluationGroundTruth": _EGT, "EvaluationPrediction": _EP,
        "evaluate_coco_style": _ecoco, "evaluate_custom_metrics": _ecustom,
        "evaluate_sar_detection_suite": _esar,
        "fuse_projected_detections": _fpd, "project_multiview_detections": _pmd,
        "BinarySegmentationLoss": _BSL, "DinoUNetInspired": _DUI,
        "load_coco_split": _lcs, "verify_split_sequences": _vss,
        "ThermalMaskDataset": _TMD,
        "extract_component_records": _ecr, "load_eval_gt_with_sequences": _leg,
        "records_to_predictions": _rtp, "run_calibration_grid_search": _rcgs,
        "BASELINE_ARMS": _BARMS, "NON_TEST_SCENES": _NTS,
        "evaluate_prediction_set": _eps, "select_best_arm_and_thr_on_cal": _sbat,
    })

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    device = select_device(args.device)
    art = args.artifact_root
    data_root = art / "data"
    out_root = art / "outputs"
    out_dir = args.output_dir or (out_root / "stage11_4_dinovtree_investigation")
    args.workbook_in = args.workbook_in or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_3.xlsx")
    args.workbook_out = args.workbook_out or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_4.xlsx")
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_stage_dir = args.repo_root / "docs/publication/stage_11_4"
    repo_stage_dir.mkdir(parents=True, exist_ok=True)

    # Verify preserved workbooks untouched
    wb116 = next(iter(out_root.rglob("LogXY_Benchmark_20261213_selection.xlsx")), None)
    wb116_sha = _cfsha(wb116) if wb116 else None
    wb112 = out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_2.xlsx"
    wb112_sha = _cfsha(wb112) if wb112.is_file() else None
    wb113_sha = _cfsha(args.workbook_in)
    if wb116_sha and wb116_sha != PRESERVED_WORKBOOK_116_SHA256:
        raise RuntimeError(f"116-sheet workbook changed: {wb116_sha}")
    if wb112_sha and wb112_sha != PRESERVED_WORKBOOK_11_2_SHA256:
        raise RuntimeError(f"Stage 11.2 workbook changed: {wb112_sha}")
    if wb113_sha != PRESERVED_WORKBOOK_11_3_SHA256:
        raise RuntimeError(f"Stage 11.3 workbook changed: {wb113_sha}")

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_4_dinovtree_investigation",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_4",
            tags=("publication", "stage-11-4", "dinovtree", "vitb16", "cross-attention", "rgb", "thermal", "aos"),
        ),
        config={
            "stage": "11.4",
            "arms": [a[0] for a in ARMS],
            "device": str(device),
            "protected_splits_locked": True,
            "stage_11_5_executed": False,
        },
        job_type="train_and_eval",
    )

    try:
        # 1. Checkpoint audit & exact Meta->HF ViT-B/16 mapping
        print("[1/7] Auditing dinovtreeb_quebectrees.pth & building matched ViT-B/16 backbones...", flush=True)
        dt_ckpt_path = art / cfg["dinovtree_checkpoint_rel_path"]
        dt_sha = _csha(dt_ckpt_path)
        if dt_sha != _EQT:
            raise ValueError(f"DINOvTree QT SHA-256 mismatch: {dt_sha}")
        dt_state = torch.load(dt_ckpt_path, map_location="cpu", weights_only=False)
        dt_audit = _idc(dt_state, file_sha256=dt_sha, file_size_bytes=dt_ckpt_path.stat().st_size)

        spec_b = _gbs("vitb16_lvd1689m")
        base_web, meta_web = _bdu("vitb16_lvd1689m", local_files_only=args.local_files_only, verify_cache=True)
        bb_dt_hf = _AutoModel.from_pretrained(spec_b.model_id, local_files_only=args.local_files_only)
        map_info = _mdbh(dt_state, bb_dt_hf, num_layers=12, hidden_size=768, load_into_model=True)
        base_dt = _DUI(bb_dt_hf, hidden_size=768, layer_indices=(3, 6, 9, 12), image_mean=spec_b.image_mean, image_std=spec_b.image_std)
        base_web.to(device).eval()
        base_dt.to(device).eval()
        native_probe = _NDAP.from_dinovtree_state(dt_state).to(device).eval()
        print(
            f"  Mapped {map_info['mapped_tensor_count']} tensors (missing={len(map_info['missing_non_rope'])}, "
            f"max|k_bias|={map_info['max_k_bias_abs']:.1e}) | block-12 qkv drift={map_info['block_rel_l2_pct'][-1]['qkv_rel_l2_pct']:.2f}%",
            flush=True,
        )

        # Save checkpoint audit table
        ckpt_inv = [
            {
                "checkpoint_file": "dinovtreeb_quebectrees.pth", "biome": "Temperate forest (Quebec, 1.9 cm/px)",
                "downloaded": True, "size_bytes": dt_ckpt_path.stat().st_size, "sha256": dt_sha,
                "transferable_backbone_params": dt_audit["transferable_backbone_params"],
                "non_transferable_head_params": dt_audit["non_transferable_head_params"],
                "selected_for_pilot": True,
            },
            {
                "checkpoint_file": "dinovtreeb_bci.pth", "biome": "Tropical forest (Panama, 4.0 cm/px)",
                "downloaded": False, "size_bytes": 399714707, "sha256": "9f38c13c5cbeca8686ae53e79cd0cbfb94f7a54a72ca9bcf6007ab682fe3306f",
                "transferable_backbone_params": dt_audit["transferable_backbone_params"],
                "non_transferable_head_params": None,
                "selected_for_pilot": False,
            },
            {
                "checkpoint_file": "dinovtreeb_quebecplantations.pth", "biome": "Boreal plantation (Quebec)",
                "downloaded": False, "size_bytes": 399638083, "sha256": "44e3f2c85b78b9feda74258f937c775a7b835957a75dad5c9179455050540e8a",
                "transferable_backbone_params": dt_audit["transferable_backbone_params"],
                "non_transferable_head_params": None,
                "selected_for_pilot": False,
            },
            {
                "checkpoint_file": "facebook/dinov3-vitb16-pretrain-lvd1689m", "biome": "Generic Web (LVD-1689M)",
                "downloaded": True, "size_bytes": meta_web["safetensors_size_bytes"], "sha256": meta_web["safetensors_sha256"],
                "transferable_backbone_params": dt_audit["transferable_backbone_params"],
                "non_transferable_head_params": 0,
                "selected_for_pilot": True,
            },
        ]

        # Helper to instantiate one trainable arm sharing the immutable backbone object
        def _make_arm(bb_module: torch.nn.Module, mode: str) -> tuple[torch.nn.Module, int]:
            base = _DUI(bb_module, hidden_size=768, layer_indices=(3, 6, 9, 12), image_mean=spec_b.image_mean, image_std=spec_b.image_std)
            if mode == "base":
                mod = base
            else:
                mod = _DUQA(base, mode=mode, num_queries=int(cfg["decoder"]["spatial_query_num_queries"]), num_heads=int(cfg["decoder"]["spatial_query_num_heads"]))
            tp = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            return mod, tp

        tr = cfg["training"]
        tmp_dir = Path(tempfile.mkdtemp(prefix="logxy_s11_4_"))
        all_train_hist: list[dict[str, Any]] = []
        rgb_rows: list[dict[str, Any]] = []
        ir_rows: list[dict[str, Any]] = []
        collapse_rows: list[dict[str, Any]] = []
        aos_all_rows: list[dict[str, Any]] = []
        aos_loso_rows: list[dict[str, Any]] = []
        aos_scene_rows: list[dict[str, Any]] = []
        boot_rows: list[dict[str, Any]] = []
        feat_rows: list[dict[str, Any]] = []
        cka_rows: list[dict[str, Any]] = []
        veg_rows: list[dict[str, Any]] = []
        ckpt_saved_shas: dict[str, str] = {}

        try:
            # 2. ForestPersons RGB (scene-disjoint protocol_v8: train400 -> cal100 -> eval200)
            print("[2/7] Running 4-arm ForestPersons RGB scene-disjoint protocol_v8 (box_mask)...", flush=True)
            rgb_ann_raw = json.loads((art / cfg["datasets"]["rgb_annotations_rel"]).read_text(encoding="utf-8"))
            rgb_ann_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for a in rgb_ann_raw["annotations"]:
                rgb_ann_by_img[int(a["image_id"])].append(a)
            p8 = art / cfg["datasets"]["rgb_manifest_rel_dir"]
            r_tr_i, r_tr_m, r_tr_meta, _ = _load_rgb_partition(data_root, p8 / "scene_disjoint_train400.json", rgb_ann_by_img)
            r_ca_i, r_ca_m, r_ca_meta, r_ca_gt = _load_rgb_partition(data_root, p8 / "calibration100.json", rgb_ann_by_img)
            r_ev_i, r_ev_m, r_ev_meta, r_ev_gt = _load_rgb_partition(data_root, p8 / "locked_evaluation200.json", rgb_ann_by_img)
            # Assert strictly scene-disjoint
            s_tr = {m["folder"] for m in r_tr_meta}; s_ca = {m["folder"] for m in r_ca_meta}; s_ev = {m["folder"] for m in r_ev_meta}
            assert not (s_tr & s_ca) and not (s_tr & s_ev) and not (s_ca & s_ev), "RGB scene leakage detected!"
            r_tr_if = np.ascontiguousarray(r_tr_i[:, :, :, ::-1]); r_tr_mf = np.ascontiguousarray(r_tr_m[:, :, :, ::-1])
            r_ca_ids = [m["image_id"] for m in r_ca_meta]; r_ev_ids = [m["image_id"] for m in r_ev_meta]
            r_ev_gt_flat = [g for iid in r_ev_ids for g in r_ev_gt[iid]]

            rgb_probs_eval: dict[str, list[dict[str, Any]]] = {}
            rgb_preds_ind: dict[str, dict[int, list[Any]]] = {}
            rgb_sels: dict[str, dict[str, Any]] = {}
            for bb_key, bb_mod in [("vitb_web", base_web), ("dinovtree_qt", base_dt)]:
                mm_o, _ = _extract_vitb_features_to_mm(bb_mod, r_tr_i, tmp_dir / f"rgb_{bb_key}_o.dat", device, label=f"RGB {bb_key} tr_orig")
                mm_f, _ = _extract_vitb_features_to_mm(bb_mod, r_tr_if, tmp_dir / f"rgb_{bb_key}_f.dat", device, label=f"RGB {bb_key} tr_flip")
                mm_c, _ = _extract_vitb_features_to_mm(bb_mod, r_ca_i, tmp_dir / f"rgb_{bb_key}_c.dat", device, label=f"RGB {bb_key} cal100")
                mm_e, _ = _extract_vitb_features_to_mm(bb_mod, r_ev_i, tmp_dir / f"rgb_{bb_key}_e.dat", device, label=f"RGB {bb_key} eval200")
                for ak, bk, mode, disp in [a for a in ARMS if a[1] == bb_key]:
                    mod, tp = _make_arm(bb_mod.backbone, mode)
                    cp_out = out_dir / "checkpoints" / f"rgb_{ak}.pt"
                    cp_out.parent.mkdir(parents=True, exist_ok=True)
                    if args.skip_cached and cp_out.is_file():
                        ckpt_p = torch.load(cp_out, map_location="cpu", weights_only=False)
                        mod.load_trainable_state_dict(ckpt_p["trainable_state"])
                        mod.to(device).eval()
                        print(f"    [reuse] rgb_{ak:24s} | loaded {cp_out.name} ({tp:,} params)", flush=True)
                    else:
                        hist, _, _ = _train_decoder_on_cached(
                            mod, r_tr_i, r_tr_m, r_tr_if, r_tr_mf, mm_o, mm_f, r_ca_i, r_ca_m, mm_c,
                            device, epochs=int(tr["epochs"]), batch_size=int(tr["batch_size"]),
                            lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]),
                            grad_clip=float(tr["grad_clip_norm"]), seed=int(tr["seed"]), arm_tag=f"rgb_{ak}",
                        )
                        all_train_hist.extend(hist)
                        torch.save({"arm": ak, "dataset": "rgb_v8", "trainable_state": mod.trainable_state_dict(), "trainable_params": tp}, cp_out)
                    cp = _infer_probs_cached(mod, r_ca_i, mm_c, r_ca_meta, device)
                    ep = _infer_probs_cached(mod, r_ev_i, mm_e, r_ev_meta, device)
                    _, sels = _rcgs(f"rgb_{ak}", cp, r_ca_ids, r_ca_gt, mask_thresholds=_P7MT, min_areas=_P7MA, score_aggregations=_P7SA, score_thresholds=_P7ST, fp_budgets=(0.425,))
                    rgb_sels[ak] = sels["0.425"]
                    row_i, p_ind = _eval_dense_split("ForestPersons_RGB_eval200", ak, disp, "cal_hpo_0.425", sels["0.425"], ep, r_ev_ids, r_ev_gt, r_ev_gt_flat, tp)
                    rgb_rows.append(row_i)
                    rgb_probs_eval[ak] = ep
                    rgb_preds_ind[ak] = p_ind
                    ckpt_saved_shas[f"rgb_{ak}"] = _csha(cp_out)
                # Compute RGB feature separation on 60 stratified eval images
                s_idx = np.linspace(0, len(r_ev_i) - 1, 60, dtype=int)
                rgb_fg = []
                for idx in s_idx:
                    m = r_ev_meta[idx]; sw, sh = m["source_size"]
                    mk = np.zeros((16, 20), dtype=bool)
                    for g in r_ev_gt[m["image_id"]]:
                        x1, y1, x2, y2 = g.box
                        mk[max(0, int(y1 * 16 // sh)):min(16, max(1, int(math.ceil(y2 * 16 / sh)))), max(0, int(x1 * 20 // sw)):min(20, max(1, int(math.ceil(x2 * 20 / sw))))] = True
                    rgb_fg.append(mk.ravel())
                fg_cat = np.concatenate(rgb_fg)
                for li in range(4):
                    fm = np.array(mm_e[s_idx, li], copy=True).transpose(0, 2, 3, 1).reshape(-1, 768)
                    sp = _ppbs(fm, fg_cat)
                    feat_rows.append({"dataset": "RGB_eval200_strat60", "backbone": bb_key, "stage_idx": li + 1, "layer_num": (3, 6, 9, 12)[li], "centroid_auroc": round(sp["centroid_auroc"], 4), "fg_bg_cos_dist": round(sp["fg_bg_centroid_cos_dist"], 4)})
                del mm_o, mm_f, mm_c, mm_e
                for fn in (f"rgb_{bb_key}_o.dat", f"rgb_{bb_key}_f.dat", f"rgb_{bb_key}_c.dat", f"rgb_{bb_key}_e.dat"):
                    (tmp_dir / fn).unlink(missing_ok=True)

            # 3. ForestPersonsIR Thermal (exact train400 -> cal100 -> val600, Otsu pseudo-mask)
            print("[3/7] Running 4-arm ForestPersonsIR thermal + Spatial-Collapse diagnostic...", flush=True)
            ir_root = art / cfg["datasets"]["ir_dataset_rel"]
            verify_split_sequences(ir_root, ("train", "calibration", "val"))
            i_tr_i, i_tr_m, _ = _load_ir_arrays(ir_root, "train", "thermal_pseudo_mask", seed=int(tr["seed"]))
            i_ca_i, i_ca_m, i_ca_meta = _load_ir_arrays(ir_root, "calibration", "thermal_pseudo_mask", seed=int(tr["seed"]))
            i_va_i, _, i_va_meta = _load_ir_arrays(ir_root, "val", "box_mask", seed=int(tr["seed"]))
            i_tr_if = np.ascontiguousarray(i_tr_i[:, :, :, ::-1]); i_tr_mf = np.ascontiguousarray(i_tr_m[:, :, :, ::-1])
            i_ca_ids, i_ca_gt, _, _ = load_eval_gt_with_sequences(ir_root, "calibration")
            i_va_ids, i_va_gt, i_va_gt_flat, _ = load_eval_gt_with_sequences(ir_root, "val")

            ir_models_trained: dict[str, torch.nn.Module] = {}
            ir_sels: dict[str, dict[str, Any]] = {}
            ir_probs_val: dict[str, list[dict[str, Any]]] = {}
            ir_preds_ind: dict[str, dict[int, list[Any]]] = {}
            matched_64 = {"mask_threshold": 0.30, "min_area": 64, "score_aggregation": "p90", "score_threshold": 0.99}

            for bb_key, bb_mod in [("vitb_web", base_web), ("dinovtree_qt", base_dt)]:
                mm_o, _ = _extract_vitb_features_to_mm(bb_mod, i_tr_i, tmp_dir / f"ir_{bb_key}_o.dat", device, label=f"IR {bb_key} tr_orig")
                mm_f, _ = _extract_vitb_features_to_mm(bb_mod, i_tr_if, tmp_dir / f"ir_{bb_key}_f.dat", device, label=f"IR {bb_key} tr_flip")
                mm_c, _ = _extract_vitb_features_to_mm(bb_mod, i_ca_i, tmp_dir / f"ir_{bb_key}_c.dat", device, label=f"IR {bb_key} cal100")
                mm_v, _ = _extract_vitb_features_to_mm(bb_mod, i_va_i, tmp_dir / f"ir_{bb_key}_v.dat", device, label=f"IR {bb_key} val600")
                for ak, bk, mode, disp in [a for a in ARMS if a[1] == bb_key]:
                    mod, tp = _make_arm(bb_mod.backbone, mode)
                    cp_out = out_dir / "checkpoints" / f"ir_{ak}.pt"
                    cp_out.parent.mkdir(parents=True, exist_ok=True)
                    if args.skip_cached and cp_out.is_file():
                        ckpt_p = torch.load(cp_out, map_location="cpu", weights_only=False)
                        mod.load_trainable_state_dict(ckpt_p["trainable_state"])
                        mod.to(device).eval()
                        print(f"    [reuse] ir_{ak:25s} | loaded {cp_out.name} ({tp:,} params)", flush=True)
                    else:
                        hist, _, _ = _train_decoder_on_cached(
                            mod, i_tr_i, i_tr_m, i_tr_if, i_tr_mf, mm_o, mm_f, i_ca_i, i_ca_m, mm_c,
                            device, epochs=int(tr["epochs"]), batch_size=int(tr["batch_size"]),
                            lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]),
                            grad_clip=float(tr["grad_clip_norm"]), seed=int(tr["seed"]), arm_tag=f"ir_{ak}",
                        )
                        all_train_hist.extend(hist)
                        torch.save({"arm": ak, "dataset": "ir_400_100_600", "trainable_state": mod.trainable_state_dict(), "trainable_params": tp}, cp_out)
                    cp = _infer_probs_cached(mod, i_ca_i, mm_c, i_ca_meta, device)
                    vp = _infer_probs_cached(mod, i_va_i, mm_v, i_va_meta, device)
                    _, sels = _rcgs(f"ir_{ak}", cp, i_ca_ids, i_ca_gt, mask_thresholds=_P7MT, min_areas=_P7MA, score_aggregations=_P7SA, score_thresholds=_P7ST, fp_budgets=_CFB)
                    ir_sels[ak] = sels["0.425"]
                    row_i, p_ind = _eval_dense_split("ForestPersonsIR_val600", ak, disp, "cal_hpo_0.425", sels["0.425"], vp, i_va_ids, i_va_gt, i_va_gt_flat, tp)
                    row_m, _ = _eval_dense_split("ForestPersonsIR_val600", ak, disp, "matched_area64_p90_thr99", matched_64, vp, i_va_ids, i_va_gt, i_va_gt_flat, tp)
                    ir_rows.extend([row_i, row_m])
                    ir_probs_val[ak] = vp
                    ir_preds_ind[ak] = p_ind
                    # Keep shared backbone on device; do NOT call mod.cpu() here!
                    ir_models_trained[ak] = mod.eval()
                    ckpt_saved_shas[f"ir_{ak}"] = _csha(cp_out)
                    if ak in ("vitb_web_base", "vitb_web_attn"):
                        collapse_rows.append(row_m)

                # Spatial-Collapse Diagnostic (only once on generic ViT-B Web)
                if bb_key == "vitb_web":
                    c_mod, c_tp = _make_arm(bb_mod.backbone, "global_collapse")
                    c_out = out_dir / "checkpoints" / "ir_vitb_web_global_collapse.pt"
                    if args.skip_cached and c_out.is_file():
                        c_ckpt = torch.load(c_out, map_location="cpu", weights_only=False)
                        c_mod.load_trainable_state_dict(c_ckpt["trainable_state"])
                        c_mod.to(device).eval()
                    else:
                        c_hist, _, _ = _train_decoder_on_cached(
                            c_mod, i_tr_i, i_tr_m, i_tr_if, i_tr_mf, mm_o, mm_f, i_ca_i, i_ca_m, mm_c,
                            device, epochs=int(tr["epochs"]), batch_size=int(tr["batch_size"]),
                            lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]),
                            grad_clip=float(tr["grad_clip_norm"]), seed=int(tr["seed"]), arm_tag="ir_global_collapse",
                        )
                        all_train_hist.extend(c_hist)
                        torch.save({"arm": "vitb_web_global_collapse", "dataset": "ir_400_100_600", "trainable_state": c_mod.trainable_state_dict(), "trainable_params": c_tp}, c_out)
                    cvp = _infer_probs_cached(c_mod, i_va_i, mm_v, i_va_meta, device)
                    c_row, _ = _eval_dense_split("ForestPersonsIR_val600", "vitb_web_global_collapse", "Global Query Collapse (Diag)", "matched_area64_p90_thr99", matched_64, cvp, i_va_ids, i_va_gt, i_va_gt_flat, c_tp)
                    collapse_rows.append(c_row)

                # IR feature separation on 60 stratified val images
                s_idx = np.linspace(0, len(i_va_i) - 1, 60, dtype=int)
                ir_fg = []
                for idx in s_idx:
                    m = i_va_meta[idx]; sw, sh = m["source_size"]
                    mk = np.zeros((16, 20), dtype=bool)
                    for g in i_va_gt[m["image_id"]]:
                        x1, y1, x2, y2 = g.box
                        mk[max(0, int(y1 * 16 // sh)):min(16, max(1, int(math.ceil(y2 * 16 / sh)))), max(0, int(x1 * 20 // sw)):min(20, max(1, int(math.ceil(x2 * 20 / sw))))] = True
                    ir_fg.append(mk.ravel())
                fg_cat = np.concatenate(ir_fg)
                for li in range(4):
                    fm = np.array(mm_v[s_idx, li], copy=True).transpose(0, 2, 3, 1).reshape(-1, 768)
                    sp = _ppbs(fm, fg_cat)
                    feat_rows.append({"dataset": "IR_val600_strat60", "backbone": bb_key, "stage_idx": li + 1, "layer_num": (3, 6, 9, 12)[li], "centroid_auroc": round(sp["centroid_auroc"], 4), "fg_bg_cos_dist": round(sp["fg_bg_centroid_cos_dist"], 4)})
                del mm_o, mm_f, mm_c, mm_v
                for fn in (f"ir_{bb_key}_o.dat", f"ir_{bb_key}_f.dat", f"ir_{bb_key}_c.dat", f"ir_{bb_key}_v.dat"):
                    (tmp_dir / fn).unlink(missing_ok=True)

            # 4. Real AOS Thermal (Zenodo 4024677, 40 non-TEST vps, canonical MR-25 N=16/R=5.5)
            print("[4/7] Running 4-arm real AOS inference (1,754 frames × 2 shared backbones) & canonical MR-25...", flush=True)
            pose_cache_path = out_root / "mr25_geometric_multiview_detection/mr18c_pose_corrections_N32_R35.json"
            vp_list, frame_uint8, baseline_uint8, K = _s11_2._load_aos_non_test_dataset(data_root, out_root, pose_cache_path)
            src_keys = sorted(frame_uint8.keys()); base_keys = sorted(baseline_uint8.keys())
            comb_imgs_np = np.empty((len(src_keys) + len(base_keys), 3, 256, 320), dtype=np.float32)
            for idx, k in enumerate(src_keys + base_keys):
                u8 = frame_uint8[k] if idx < len(src_keys) else baseline_uint8[k]
                g = np.asarray(Image.fromarray(u8, mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                comb_imgs_np[idx] = np.stack([g, g, g], axis=0)

            aos_src_probs: dict[str, dict[str, np.ndarray]] = {}
            aos_summary_rows: list[dict[str, Any]] = []
            aos_preds_mr25: dict[str, dict[str, list[Any]]] = {}
            aos_loso_thrs: dict[str, dict[str, float]] = {}
            pos_vps = [v for v in vp_list if not v["is_empty"]]
            pos_ref_idx = [src_keys.index(f"{v['scene']}:{v['ref_idx']:04d}") for v in pos_vps]
            aos_fg_list = []
            for v in pos_vps:
                mk = np.zeros((16, 20), dtype=bool)
                for g in v["gts"]:
                    x1, y1, x2, y2 = g.box
                    mk[max(0, int(y1 * 16 // 512)):min(16, max(1, int(math.ceil(y2 * 16 / 512)))), max(0, int(x1 * 20 // 512)):min(20, max(1, int(math.ceil(x2 * 20 / 512))))] = True
                aos_fg_list.append(mk.ravel())
            aos_fg_cat = np.concatenate(aos_fg_list)
            aos_bb_feats_sub: dict[str, list[np.ndarray]] = {}

            for bb_key, bb_mod in [("vitb_web", base_web), ("dinovtree_qt", base_dt)]:
                mm_a, dt_a = _extract_vitb_features_to_mm(bb_mod, comb_imgs_np, tmp_dir / f"aos_{bb_key}.dat", device, batch_size=8, label=f"AOS {bb_key}")
                ms_img = (dt_a / len(comb_imgs_np)) * 1000.0
                aos_bb_feats_sub[bb_key] = [np.array(mm_a[pos_ref_idx, li], copy=True).transpose(0, 2, 3, 1).reshape(-1, 768) for li in range(4)]
                for li in range(4):
                    sp = _ppbs(aos_bb_feats_sub[bb_key][li], aos_fg_cat)
                    feat_rows.append({"dataset": "AOS_pos_30vp", "backbone": bb_key, "stage_idx": li + 1, "layer_num": (3, 6, 9, 12)[li], "centroid_auroc": round(sp["centroid_auroc"], 4), "fg_bg_cos_dist": round(sp["fg_bg_centroid_cos_dist"], 4)})

                for ak, bk, mode, disp in [a for a in ARMS if a[1] == bb_key]:
                    mod = ir_models_trained[ak].to(device).eval()
                    probs_arr = np.empty((len(comb_imgs_np), 256, 320), dtype=np.float32)
                    with torch.inference_mode():
                        for i0 in range(0, len(comb_imgs_np), 8):
                            xb = torch.from_numpy(comb_imgs_np[i0 : i0 + 8]).to(device=device, dtype=torch.float32)
                            gd = torch.from_numpy(np.array(mm_a[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32)
                            probs_arr[i0 : i0 + len(xb)] = torch.sigmoid(mod.forward_from_semantic_grids(xb, [gd[:, li] for li in range(4)])).squeeze(1).cpu().numpy()
                    sp_map = {k: probs_arr[i] for i, k in enumerate(src_keys)}
                    bp_map = {k: probs_arr[len(src_keys) + i] for i, k in enumerate(base_keys)}
                    aos_src_probs[ak] = sp_map

                    cs = ir_sels[ak]
                    s_thr = float(cs["score_threshold"])
                    from scripts.run_stage11_3_vitl_web_comparison import _eval_aos_3way_one
                    ov, lo, sc, pmap, lthrs = _eval_aos_3way_one(
                        ak, "ir_cal0425_locked", sp_map, bp_map, vp_list, K,
                        mask_thr=float(cs["mask_threshold"]), min_area=int(cs["min_area"]),
                        score_agg=str(cs["score_aggregation"]), source_thr=s_thr,
                        conf_floor=max(0.30, min(0.50, s_thr * 0.5)),
                        rescue_thr=min(0.995, max(s_thr, 0.995 if s_thr >= 0.98 else s_thr + 0.05)),
                        det_ms_per_img=ms_img,
                    )
                    aos_all_rows.extend(ov); aos_loso_rows.extend(lo); aos_scene_rows.extend(sc)
                    aos_preds_mr25[ak] = pmap["F_cons_rescue_N16_R55_orig_ctr"]
                    aos_loso_thrs[ak] = lthrs
                    mr = next(r for r in ov if r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr")
                    ml = next(r for r in lo if r["arm_family"] == "Canonical_F_N16_R55" and r["protocol"] == "6fold_LOSO_mean")
                    aos_summary_rows.append({
                        "display_label": f"{disp} (MR-25)", "model_key": ak, "regime": "ir_cal0425_locked",
                        "arm_id": "F_cons_rescue_N16_R55_orig_ctr",
                        "FROC25_0425": mr["FROC25_0425"], "AP25": mr["AP25"], "AP50": mr["AP50"],
                        "LOSO_R25": ml["eval_R25"], "LOSO_FP25": ml["eval_FP25"], "LOSO_empty_FP": ml["empty_FP_at_thr"],
                    })
                    print(f"    AOS {disp:34s} | FROC25={mr['FROC25_0425']:.4f} AP25={mr['AP25']:.4f} AP50={mr['AP50']:.4f} | LOSO R25={ml['eval_R25']:.4f} FP25={ml['eval_FP25']:.4f} emp={ml['empty_FP_at_thr']:.4f}", flush=True)
                del mm_a
                (tmp_dir / f"aos_{bb_key}.dat").unlink(missing_ok=True)

            # Linear CKA between generic ViT-B Web vs DINOvTree-B QT on AOS
            rng = np.random.default_rng(20261223)
            s_i = rng.choice(len(aos_fg_cat), size=min(1600, len(aos_fg_cat)), replace=False)
            for li in range(4):
                cka_rows.append({"dataset": "AOS_pos_30vp", "stage_idx": li + 1, "layer_num": (3, 6, 9, 12)[li], "linear_cka_web_vs_dt": round(_lcka(aos_bb_feats_sub["vitb_web"][li][s_i], aos_bb_feats_sub["dinovtree_qt"][li][s_i]), 4)})

            # Add preserved baseline references
            for lbl, mk, fr, ap25, ap50, lr25, lfp25, lemp in [
                ("ViT-S Web — MR-25 (16C.7 ref)", "vits16_web_ref", 0.9948, 0.9837, 0.3143, 0.9750, 0.3333, 0.0),
                ("ViT-L SAT-493M — MR-25 (11.2 ref)", "vitl16_sat_ref", 0.9688, 0.9603, 0.3223, 0.9250, 0.4667, 0.0),
                ("ViT-L Web — MR-25 (11.3 ref)", "vitl16_web_ref", 0.9427, 0.9288, 0.0568, 0.9297, 0.6333, 0.0),
                ("Thermal YOLO11s — MR-25 (ref)", "yolo11s_ref", 0.4063, 0.6365, 0.4649, 0.3777, 0.5667, 0.05),
            ]:
                aos_summary_rows.append({"display_label": lbl, "model_key": mk, "regime": "preserved_baseline", "arm_id": "preserved", "FROC25_0425": fr, "AP25": ap25, "AP50": ap50, "LOSO_R25": lr25, "LOSO_FP25": lfp25, "LOSO_empty_FP": lemp})

            # 5. Empty-forest vegetation FP activation + Paired Bootstrap
            print("[5/7] Computing vegetation FP activation & paired bootstrap CIs...", flush=True)
            from forestpersons.segmentation.proposals import _components
            for ak, _, _, _ in ARMS:
                for sc in ("F8", "F10"):
                    svps = [v for v in vp_list if v["scene"] == sc]
                    px30, c64 = [], []
                    for v in svps:
                        pr = aos_src_probs[ak][f"{sc}:{v['ref_idx']:04d}"]
                        px30.append(float((pr >= 0.30).mean()))
                        c64.append(sum(1 for c in _components(pr >= 0.30) if len(c) >= 64))
                    veg_rows.append({"arm_id": ak, "scene": sc, "frac_px_ge_030": round(float(np.mean(px30)), 5), "comp_ge64_per_img_030": round(float(np.mean(c64)), 2)})

            from scripts.run_stage11_3_vitl_web_comparison import _per_image_counts_at_iou
            for ma, mb, qlbl in [
                ("vitb_web_base", "dinovtree_qt_base", "Transfer_DTree_minus_Web_Base"),
                ("vitb_web_base", "vitb_web_attn", "Adapter_Attn_minus_Base_Web"),
                ("dinovtree_qt_base", "dinovtree_qt_attn", "Adapter_Attn_minus_Base_DTree"),
            ]:
                for d_lbl, ids_d, gtm_d, pdict, sels_d, iou_t in [
                    ("RGB_eval200", r_ev_ids, r_ev_gt, rgb_preds_ind, rgb_sels, 0.50),
                    ("IR_val600", i_va_ids, i_va_gt, ir_preds_ind, ir_sels, 0.50),
                ]:
                    ta, fa, _, ga = _per_image_counts_at_iou(ids_d, gtm_d, pdict[ma], float(sels_d[ma]["score_threshold"]), iou_t)
                    tb, fb, _, gb = _per_image_counts_at_iou(ids_d, gtm_d, pdict[mb], float(sels_d[mb]["score_threshold"]), iou_t)
                    boot_rows.append({"contrast": qlbl, "dataset": d_lbl, "metric": "R50", **_prb(ta, ga, tb, gb, num_resamples=args.bootstrap_resamples, seed=20261223)})
                    boot_rows.append({"contrast": qlbl, "dataset": d_lbl, "metric": "FP50_img", **_prb(fa, np.ones_like(fa), fb, np.ones_like(fb), num_resamples=args.bootstrap_resamples, seed=20261223)})
                # AOS MR-25 viewpoint-level paired bootstrap
                gt_vp_map = {v["vp_id"]: v["gts"] for v in vp_list}
                tva, fva, gva, tvb, fvb, gvb = [], [], [], [], [], []
                for v in pos_vps:
                    vid, sc = v["vp_id"], v["scene"]
                    ta, fa, _, ga = _per_image_counts_at_iou([vid], gt_vp_map, aos_preds_mr25[ma], aos_loso_thrs[ma][sc], 0.25)
                    tb, fb, _, gb = _per_image_counts_at_iou([vid], gt_vp_map, aos_preds_mr25[mb], aos_loso_thrs[mb][sc], 0.25)
                    tva.append(ta[0]); fva.append(fa[0]); gva.append(ga[0])
                    tvb.append(tb[0]); fvb.append(fb[0]); gvb.append(gb[0])
                boot_rows.append({"contrast": qlbl, "dataset": "AOS_MR25_LOSO_vp30", "metric": "R25", **_prb(tva, gva, tvb, gvb, num_resamples=args.bootstrap_resamples, seed=20261223)})
                boot_rows.append({"contrast": qlbl, "dataset": "AOS_MR25_LOSO_vp30", "metric": "FP25_img", **_prb(fva, np.ones(len(fva)), fvb, np.ones(len(fvb)), num_resamples=args.bootstrap_resamples, seed=20261223)})

            # 6. Native DINOvTree & SpatialQuery Attention Visualizations + Cumulative Workbook
            print("[6/7] Generating native & adapted attention visualizations + cumulative workbook...", flush=True)
            attn_panels = []
            # Panel 1: RGB eval200 sample
            rgb_idx = 0
            r_img = np.transpose(r_ev_i[rgb_idx], (1, 2, 0))
            rm = r_ev_meta[rgb_idx]; rsw, rsh = rm["source_size"]
            with torch.inference_mode():
                xr = torch.from_numpy(r_ev_i[rgb_idx:rgb_idx + 1]).to(device=device, dtype=torch.float32)
                g_dt_r = base_dt.extract_semantic_grids(xr)
                nat_r = native_probe(g_dt_r[3])
                # Run RGB arm A and D checkpoints briefly
                m_ra, _ = _make_arm(base_web.backbone, "base"); m_ra.load_trainable_state_dict(torch.load(out_dir / "checkpoints/rgb_vitb_web_base.pt", map_location="cpu", weights_only=False)["trainable_state"]); m_ra.to(device).eval()
                m_rd, _ = _make_arm(base_dt.backbone, "spatial_query"); m_rd.load_trainable_state_dict(torch.load(out_dir / "checkpoints/rgb_dinovtree_qt_attn.pt", map_location="cpu", weights_only=False)["trainable_state"]); m_rd.to(device).eval()
                p_ra = torch.sigmoid(m_ra(xr)).squeeze().cpu().numpy()
                ld_r, ad_r = m_rd.forward_from_semantic_grids_with_attention(xr, g_dt_r)
                p_rd = torch.sigmoid(ld_r).squeeze().cpu().numpy()
                attn_panels.append({
                    "title": f"RGB eval ({rm['folder'][:12]})",
                    "img": r_img,
                    "gt_boxes": [[g.box[0] * 320 / rsw, g.box[1] * 256 / rsh, g.box[2] * 320 / rsw, g.box[3] * 256 / rsh] for g in r_ev_gt[rm["image_id"]]],
                    "native_cls_attn": nat_r["attn_cls"].squeeze().cpu().numpy(),
                    "native_h_attn": nat_r["attn_height"].squeeze().cpu().numpy(),
                    "adapted_attn": ad_r["attn_scale4"].mean(dim=(1, 2)).squeeze().cpu().numpy(),
                    "prob_arm_a": p_ra, "prob_arm_d": p_rd,
                })
            # Panels 2-3: AOS O2 positive & F8 empty
            m_ia = ir_models_trained["vitb_web_base"].to(device).eval()
            m_id = ir_models_trained["dinovtree_qt_attn"].to(device).eval()
            for sc, lbl in [("O2", "AOS O2 (Pos)"), ("F8", "AOS F8 (Empty)")]:
                vx = next(v for v in vp_list if v["scene"] == sc)
                fk = f"{sc}:{vx['ref_idx']:04d}"
                u8 = np.asarray(Image.fromarray(frame_uint8[fk], mode="L").resize((320, 256), Image.Resampling.BILINEAR))
                gf = u8.astype(np.float32) / 255.0
                xt = torch.from_numpy(np.stack([gf, gf, gf], 0)).unsqueeze(0).to(device=device, dtype=torch.float32)
                with torch.inference_mode():
                    g_dt_a = base_dt.extract_semantic_grids(xt)
                    nat_a = native_probe(g_dt_a[3])
                    ld_a, ad_a = m_id.forward_from_semantic_grids_with_attention(xt, g_dt_a)
                    p_ia = aos_src_probs["vitb_web_base"][fk]
                    p_id = torch.sigmoid(ld_a).squeeze().cpu().numpy()
                attn_panels.append({
                    "title": lbl,
                    "img": np.stack([u8, u8, u8], axis=-1),
                    "gt_boxes": [[g.box[0] * 320 / 512, g.box[1] * 256 / 512, g.box[2] * 320 / 512, g.box[3] * 256 / 512] for g in vx["gts"]],
                    "native_cls_attn": nat_a["attn_cls"].squeeze().cpu().numpy(),
                    "native_h_attn": nat_a["attn_height"].squeeze().cpu().numpy(),
                    "adapted_attn": ad_a["attn_scale4"].mean(dim=(1, 2)).squeeze().cpu().numpy(),
                    "prob_arm_a": p_ia, "prob_arm_d": p_id,
                })

            fig_names = _generate_figures(
                out_dir / "figures", map_info["block_rel_l2_pct"],
                rgb_rows, ir_rows, aos_summary_rows, feat_rows, veg_rows, attn_panels, collapse_rows,
            )

            compat_rows = [
                {"component": "DINOv3 ViT-B/16 Backbone (12 blocks, 768-dim)", "dinovtree_status": "Full fine-tuned (1.66-2.96% QKV L2 drift)", "logxy_compatible": True, "transfer_mode": "Direct lossless Meta->HF tensor mapping (0 missing, max|k_bias|=0)"},
                {"component": "Patch Embeddings + CLS + 4 Register Tokens", "dinovtree_status": "Fine-tuned (0.94-2.43% L2 drift)", "logxy_compatible": True, "transfer_mode": "Direct lossless copy into HF DINOv3ViTModel"},
                {"component": "Task Head MLPs (mlp_cls, mlp_height)", "dinovtree_status": "Tree-species / height specific", "logxy_compatible": False, "transfer_mode": "Rejected for direct transfer; used only in frozen NativeAttentionProbe"},
                {"component": "Single-Query Cross-Attention (cls/height)", "dinovtree_status": "Collapses HxW to 1 global token", "logxy_compatible": False, "transfer_mode": "Replaced by spatial-preserving K=8 reverse cross-attention adapter"},
                {"component": "Species Classifier (14 cls) & Height Regressor", "dinovtree_status": "Quebec Trees label space", "logxy_compatible": False, "transfer_mode": "Excluded (never treated as person detector)"},
            ]

            n_sheets = _build_cumulative_wb(
                args.workbook_in, args.workbook_out,
                {
                    "S11_4_Ckpt_Audit": ckpt_inv,
                    "S11_4_Weight_Drift": map_info["block_rel_l2_pct"],
                    "S11_4_Compatibility": compat_rows,
                    "S11_4_RGB_4Arm": rgb_rows,
                    "S11_4_IR_4Arm": ir_rows + collapse_rows,
                    "S11_4_AOS_MR25": aos_summary_rows,
                    "S11_4_AOS_LOSO": aos_loso_rows,
                    "S11_4_Bootstrap": boot_rows,
                    "S11_4_Features_CKA": feat_rows + [{"dataset": "---CKA---"}] + cka_rows + [{"dataset": "---VEG_FP---"}] + veg_rows,
                },
            )
            wb114_sha = _cfsha(args.workbook_out)

            # 7. Export sanitized CSVs (Unix LF) + JSON + Online W&B tables
            print("[7/7] Exporting sanitized repo summaries & online W&B aggregate tables...", flush=True)
            _write_csv(repo_stage_dir / "checkpoint_transfer_inventory.csv", ckpt_inv)
            _write_csv(repo_stage_dir / "compatibility_matrix.csv", compat_rows)
            _write_csv(repo_stage_dir / "backbone_weight_drift.csv", map_info["block_rel_l2_pct"])
            _write_csv(repo_stage_dir / "training_history.csv", all_train_hist)
            _write_csv(repo_stage_dir / "rgb_4arm_results.csv", rgb_rows)
            _write_csv(repo_stage_dir / "ir_4arm_results.csv", ir_rows)
            _write_csv(repo_stage_dir / "ir_spatial_collapse_diagnostic.csv", collapse_rows)
            _write_csv(repo_stage_dir / "aos_4arm_mr25_summary.csv", aos_summary_rows)
            _write_csv(repo_stage_dir / "aos_4arm_loso.csv", aos_loso_rows)
            _write_csv(repo_stage_dir / "paired_bootstrap_ci.csv", boot_rows)
            _write_csv(repo_stage_dir / "feature_person_bg_separation.csv", feat_rows)
            _write_csv(repo_stage_dir / "feature_linear_cka.csv", cka_rows)
            _write_csv(repo_stage_dir / "empty_forest_vegetation_fp.csv", veg_rows)

            def _lt(nm: str, rs: list[dict[str, Any]]) -> Any:
                ks = list(rs[0].keys())
                return tracker.log_table(nm, columns=ks, rows=[[r.get(k) for k in ks] for r in rs])

            t_rgb = _lt("stage11_4_rgb_4arm", rgb_rows)
            t_ir = _lt("stage11_4_ir_4arm", [r for r in ir_rows if r["regime"] == "cal_hpo_0.425"])
            t_aos = _lt("stage11_4_aos_mr25", aos_summary_rows)
            _lt("stage11_4_paired_bootstrap", boot_rows)
            tracker.log_native_bar("s11_4_rgb_ap50", t_rgb, label="arm_id", value="AP50", title="Stage 11.4 RGB eval200 AP50")
            tracker.log_native_bar("s11_4_ir_ap75", t_ir, label="arm_id", value="AP75", title="Stage 11.4 IR val600 AP75")
            tracker.log_native_bar("s11_4_aos_froc25", t_aos, label="display_label", value="FROC25_0425", title="Stage 11.4 AOS MR-25 FROC25")

            total_sec = round(time.perf_counter() - t0, 2)
            summary = {
                "stage": "11.4",
                "experiment_id": "publication_stage_11_4_dinovtree_investigation",
                "status": "completed_awaiting_approval",
                "dinovtree_quebectrees_sha256": dt_sha,
                "vitb_web_safetensors_sha256": meta_web["safetensors_sha256"],
                "transferable_backbone_params": dt_audit["transferable_backbone_params"],
                "non_transferable_head_params": dt_audit["non_transferable_head_params"],
                "mapping_max_k_bias_abs": map_info["max_k_bias_abs"],
                "mapping_missing_non_rope": map_info["missing_non_rope"],
                "embedding_rel_l2_pct": map_info["embedding_rel_l2_pct"],
                "checkpoint_shas": ckpt_saved_shas,
                "protected_rgb_test_accessed": False,
                "protected_ir_test_accessed": False,
                "protected_aos_test_accessed": False,
                "stage_11_5_executed": False,
                "preserved_116sheet_workbook_sha256": wb116_sha,
                "preserved_stage11_2_workbook_sha256": wb112_sha,
                "preserved_stage11_3_workbook_sha256": wb113_sha,
                "cumulative_workbook_name": args.workbook_out.name,
                "cumulative_workbook_sheets": n_sheets,
                "cumulative_workbook_sha256": wb114_sha,
                "rgb_key_results": rgb_rows,
                "ir_key_results_cal0425": [r for r in ir_rows if r["regime"] == "cal_hpo_0.425"],
                "ir_spatial_collapse_diagnostic": collapse_rows,
                "aos_key_results": aos_summary_rows,
                "figures": fig_names,
                "runtime_seconds": total_sec,
                "wandb": {"run_id": tracker.run_id, "run_url": tracker.run_url},
            }
            (repo_stage_dir / "stage_11_4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            (out_dir / "aggregate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

            tracker.update_summary({
                "dinovtree_qt_sha256": dt_sha,
                "cumulative_workbook_sheets": n_sheets,
                "runtime_seconds": total_sec,
                "rgb/best_AP50": max(r["AP50"] for r in rgb_rows),
                "ir/best_AP75": max(r["AP75"] for r in ir_rows if r["regime"] == "cal_hpo_0.425"),
                "aos/best_dt_FROC25": max(r["FROC25_0425"] for r in aos_summary_rows if r["regime"] == "ir_cal0425_locked"),
            })
            print(f"[Stage 11.4] COMPLETE in {total_sec:.1f}s | wb={n_sheets} sheets ({wb114_sha[:12]}...) | W&B: {tracker.run_url}", flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
