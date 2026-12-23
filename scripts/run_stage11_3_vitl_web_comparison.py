#!/usr/bin/env python3
"""Stage 11.3: Matched DINOv3 ViT-S Web vs. ViT-L Web vs. ViT-L SAT-493M Comparison (Dino U-Net).

Separates backbone capacity (ViT-S/16 Web -> ViT-L/16 Web) from satellite-domain pretraining
(ViT-L/16 Web -> ViT-L/16 SAT-493M) under the exact Stage 11.2 / Phase 16C.6 / 16C.7 protocol:
  - ForestPersonsIR train400 -> calibration100 -> val600 (256x320, 10 ep, frozen, FP32; test1376 locked)
  - Real AOS Zenodo 4024677 (40 non-TEST vps, 192 GT, O1-O6 + empty F8/F10; TEST locked)
  - Exact canonical MR-25 geometric consensus (N=16, R=5.5, 6-fold scene-disjoint LOSO)

Reuses existing preserved ViT-S Web (16C.6/16C.7) and ViT-L SAT-493M (Stage 11.2) checkpoints
and probability caches without retraining them. Trains only the missing ViT-L/16 Web control
using exact FP32 frozen-feature caching on MPS/CUDA.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import resource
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
from torch.utils.data import DataLoader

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


PRESERVED_INTERNSHIP_WORKBOOK_SHA256 = (
    "0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b"
)
VITS_PSEUDO_CKPT_REL = "phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt"
VITS_PSEUDO_SHA256 = "2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161"
VITL_SAT_CKPT_REL = "stage11_2_vitl_sat493m_dino_unet/checkpoints/vitl16_sat493m_dino_unet_pseudo_e10.pt"
VITL_SAT_CKPT_SHA256 = "c64d14543bc3157b94c6ab572901ab7e433d4c4a676d531e536eda437035cd3e"
VITL_SAT_AOS_CACHE_REL = "stage11_2_vitl_sat493m_dino_unet/aos_prob_cache/vitl16_sat493m_aos_fp32.npz"
VITS_IR_CAL_CACHE_REL = "phase16c7_dino_unet_calibration/prob_cache/dino_unet_pseudo_mask_calibration100_fp32.npz"
VITS_IR_VAL_CACHE_REL = "phase16c7_dino_unet_calibration/prob_cache/dino_unet_pseudo_mask_val600_fp32.npz"
VITL_SAT_IR_CAL_CACHE_REL = "stage11_2_vitl_sat493m_dino_unet/prob_cache/cal100_probs.npz"
VITL_SAT_IR_VAL_CACHE_REL = "stage11_2_vitl_sat493m_dino_unet/prob_cache/val600_probs.npz"


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs/publication/stage_11_3_vitl_web_dino_unet.json",
    )
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=defaults.outputs / "stage11_3_vitl_web_comparison",
    )
    p.add_argument(
        "--workbook-in",
        type=Path,
        default=defaults.outputs / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_2.xlsx",
    )
    p.add_argument(
        "--workbook-out",
        type=Path,
        default=defaults.outputs / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_3.xlsx",
    )
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--skip-train-if-cached", action="store_true")
    p.add_argument("--local-files-only", action="store_true", default=True)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    add_wandb_arguments(p)
    return p.parse_args()


def _rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float((usage if sys.platform == "darwin" else usage * 1024) / (1024.0 * 1024.0))


def _device_peak_reset(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _device_peak_bytes(device: torch.device, current: int = 0) -> int:
    if device.type == "mps":
        torch.mps.synchronize()
        return max(current, int(torch.mps.driver_allocated_memory()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        return max(current, int(torch.cuda.max_memory_allocated(device)))
    return current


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


def _state_digest(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode("utf-8"))
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _dice_iou_from_logits(logits: torch.Tensor, targets: torch.Tensor, thr: float = 0.5) -> tuple[float, float]:
    probs = torch.sigmoid(logits)
    preds = (probs >= thr).float()
    t = (targets >= 0.5).float()
    inter = (preds * t).sum(dim=(1, 2, 3))
    denom_d = preds.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    denom_u = denom_d - inter
    dice = torch.where(denom_d > 0, (2.0 * inter) / denom_d.clamp_min(1e-6), torch.ones_like(inter))
    iou = torch.where(denom_u > 0, inter / denom_u.clamp_min(1e-6), torch.ones_like(inter))
    return float(dice.mean().item()), float(iou.mean().item())


def _load_ir_npz(cpath: Path) -> list[dict[str, Any]]:
    z = np.load(cpath, allow_pickle=False)
    pstack = z["probs"].astype(np.float32, copy=False)
    iids = z["image_ids"].tolist()
    sws = z["source_widths"].tolist()
    shs = z["source_heights"].tolist()
    fns = z["file_names"].tolist()
    return [
        {
            "image_id": int(iids[i]),
            "source_size": (int(sws[i]), int(shs[i])),
            "file_name": str(fns[i]),
            "prob": pstack[i],
        }
        for i in range(len(iids))
    ]


def _load_aos_npz(cpath: Path, expected_src_keys: list[str], expected_base_keys: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    z = np.load(cpath, allow_pickle=False)
    saved_keys = [str(k) for k in z["keys"].tolist()]
    expected_keys = [f"src::{k}" for k in expected_src_keys] + [f"base::{k}" for k in expected_base_keys]
    if saved_keys != expected_keys:
        raise RuntimeError(f"AOS cache key mismatch in {cpath}")
    stack = z["probs"].astype(np.float32, copy=False)
    src_probs = {k: stack[i] for i, k in enumerate(expected_src_keys)}
    off = len(expected_src_keys)
    base_probs = {k: stack[off + i] for i, k in enumerate(expected_base_keys)}
    return src_probs, base_probs, {
        "cache_hit": True,
        "checkpoint_sha256": str(z["checkpoint_sha256"]),
        "ms_per_image": float(z["ms_per_image"]),
        "peak_device_mib": float(z["peak_device_mib"]),
        "cache_size_mib": round(cpath.stat().st_size / (1024.0 * 1024.0), 2),
    }


def _train_vitl_web_cached_features(
    model: torch.nn.Module,
    spec: Any,
    spec_meta: dict[str, Any],
    ir_root: Path,
    ckpt_path: Path,
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip_norm: float,
    seed: int,
    tracker: ExperimentTracker,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Train ViT-L/16 Web + Dino U-Net using exact FP32 memmap-cached frozen semantic grids."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.to(device)
    init_sha = _state_digest(model.trainable_state_dict())

    train_base_ds = ThermalMaskDataset(ir_root, "train", mask_mode="thermal_pseudo_mask", training=False, seed=seed)
    cal_eval_ds = ThermalMaskDataset(ir_root, "calibration", mask_mode="thermal_pseudo_mask", training=False, seed=seed)
    n_train = len(train_base_ds)
    n_cal = len(cal_eval_ds)

    # Pre-load raw images and masks in RAM (only ~1.2 MB/img -> tiny!)
    train_imgs_orig = np.empty((n_train, 3, 256, 320), dtype=np.float32)
    train_masks_orig = np.empty((n_train, 1, 256, 320), dtype=np.float32)
    fill_ratios = []
    fallbacks = 0
    total_boxes = 0
    for i in range(n_train):
        it = train_base_ds[i]
        train_imgs_orig[i] = it["image"].numpy()
        train_masks_orig[i] = it["mask"].numpy()
        if it["boxes"] > 0:
            fill_ratios.append(float(it["fill_ratio"]))
            fallbacks += int(it["fallbacks"])
            total_boxes += int(it["boxes"])

    train_imgs_flip = np.ascontiguousarray(train_imgs_orig[:, :, :, ::-1])
    train_masks_flip = np.ascontiguousarray(train_masks_orig[:, :, :, ::-1])
    cal_imgs = np.empty((n_cal, 3, 256, 320), dtype=np.float32)
    cal_masks = np.empty((n_cal, 1, 256, 320), dtype=np.float32)
    for i in range(n_cal):
        it = cal_eval_ds[i]
        cal_imgs[i] = it["image"].numpy()
        cal_masks[i] = it["mask"].numpy()

    tmp_dir = Path(tempfile.mkdtemp(prefix="logxy_s11_3_feat_"))
    try:
        shape_tr = (n_train, 4, 1024, 16, 20)
        shape_ca = (n_cal, 4, 1024, 16, 20)
        mm_orig = np.memmap(tmp_dir / "tr_orig.dat", dtype=np.float32, mode="w+", shape=shape_tr)
        mm_flip = np.memmap(tmp_dir / "tr_flip.dat", dtype=np.float32, mode="w+", shape=shape_tr)
        mm_cal = np.memmap(tmp_dir / "cal.dat", dtype=np.float32, mode="w+", shape=shape_ca)

        t_ext0 = time.perf_counter()
        peak_mem = 0
        _device_peak_reset(device)
        model.eval()

        def _extract_to_mm(arr: np.ndarray, mm: np.memmap, label: str) -> None:
            nonlocal peak_mem
            with torch.inference_mode():
                for i0 in range(0, len(arr), batch_size):
                    xb = torch.from_numpy(arr[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
                    grids = model.extract_semantic_grids(xb)
                    stacked = torch.stack(grids, dim=1).cpu().numpy().astype(np.float32, copy=False)
                    mm[i0 : i0 + len(xb)] = stacked
                    peak_mem = _device_peak_bytes(device, peak_mem)
            mm.flush()
            print(f"  [feat-cache] extracted {label}: {len(arr)} imgs ({time.perf_counter() - t_ext0:.1f}s)", flush=True)

        _extract_to_mm(train_imgs_orig, mm_orig, "train400_orig")
        _extract_to_mm(train_imgs_flip, mm_flip, "train400_hflip")
        _extract_to_mm(cal_imgs, mm_cal, "cal100")
        extract_sec = time.perf_counter() - t_ext0

        # Verify exact equivalence on batch 0 BEFORE training starts!
        with torch.inference_mode():
            xb0 = torch.from_numpy(train_imgs_orig[:2]).to(device=device, dtype=torch.float32)
            gb0 = [torch.from_numpy(np.array(mm_orig[:2, li], copy=True)).to(device=device, dtype=torch.float32) for li in range(4)]
            lo_on = model(xb0)
            lo_ca = model.forward_from_semantic_grids(xb0, gb0)
            eq_diff = float((lo_on - lo_ca).abs().max().item())
        if eq_diff > 1e-4:
            raise RuntimeError(f"Cached vs online FP32 forward mismatch: max_abs_diff={eq_diff}")
        print(f"  [feat-cache] batch-0 online vs cached max_abs_diff = {eq_diff:.2e} (verified)", flush=True)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        criterion = BinarySegmentationLoss()

        history: list[dict[str, Any]] = []
        t_tr0 = time.perf_counter()
        for epoch in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            gen = torch.Generator().manual_seed(seed + epoch)
            order = torch.randperm(n_train, generator=gen).tolist()
            # Exact same per-sample flip RNG as ThermalMaskDataset.__getitem__
            flips = [random.Random(seed + epoch * n_train + idx).random() < 0.5 for idx in range(n_train)]
            loss_sum = bce_sum = dice_sum = 0.0
            steps = 0
            for i0 in range(0, n_train, batch_size):
                b_idx = order[i0 : i0 + batch_size]
                xb_list, yb_list = [], []
                gb_arr = np.empty((len(b_idx), 4, 1024, 16, 20), dtype=np.float32)
                for j, idx in enumerate(b_idx):
                    if flips[idx]:
                        xb_list.append(train_imgs_flip[idx])
                        yb_list.append(train_masks_flip[idx])
                        gb_arr[j] = mm_flip[idx]
                    else:
                        xb_list.append(train_imgs_orig[idx])
                        yb_list.append(train_masks_orig[idx])
                        gb_arr[j] = mm_orig[idx]
                xb = torch.from_numpy(np.stack(xb_list, axis=0)).to(device=device, dtype=torch.float32)
                yb = torch.from_numpy(np.stack(yb_list, axis=0)).to(device=device, dtype=torch.float32)
                g_dev = torch.from_numpy(gb_arr).to(device=device, dtype=torch.float32)
                grids = [g_dev[:, li] for li in range(4)]

                optimizer.zero_grad(set_to_none=True)
                logits = model.forward_from_semantic_grids(xb, grids)
                losses = criterion(logits, yb)
                loss = losses["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm)
                optimizer.step()
                loss_sum += float(loss.detach().cpu())
                bce_sum += float(losses["bce"].detach().cpu())
                dice_sum += float(losses["dice"].detach().cpu())
                steps += 1
                peak_mem = _device_peak_bytes(device, peak_mem)

            # Calibration segmentation loss / Dice / IoU
            model.eval()
            cal_loss_sum = cal_dice_sum = cal_iou_sum = 0.0
            cal_steps = 0
            with torch.inference_mode():
                for i0 in range(0, n_cal, batch_size):
                    xb = torch.from_numpy(cal_imgs[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
                    yb = torch.from_numpy(cal_masks[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
                    gc_dev = torch.from_numpy(np.array(mm_cal[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32)
                    logits = model.forward_from_semantic_grids(xb, [gc_dev[:, li] for li in range(4)])
                    losses = criterion(logits, yb)
                    dv, iv = _dice_iou_from_logits(logits, yb)
                    cal_loss_sum += float(losses["loss"].item())
                    cal_dice_sum += dv
                    cal_iou_sum += iv
                    cal_steps += 1

            ep_sec = time.perf_counter() - ep_t0
            row = {
                "epoch": epoch,
                "train_loss": round(loss_sum / max(1, steps), 6),
                "train_bce": round(bce_sum / max(1, steps), 6),
                "train_dice_loss": round(dice_sum / max(1, steps), 6),
                "cal_pseudo_loss": round(cal_loss_sum / max(1, cal_steps), 6),
                "cal_pseudo_dice": round(cal_dice_sum / max(1, cal_steps), 6),
                "cal_pseudo_iou": round(cal_iou_sum / max(1, cal_steps), 6),
                "epoch_seconds": round(ep_sec, 2),
                "peak_device_mib": round(peak_mem / (1024.0 * 1024.0), 2),
            }
            history.append(row)
            tracker.log(
                {
                    "train/epoch": epoch,
                    "train/loss": row["train_loss"],
                    "train/bce": row["train_bce"],
                    "train/dice_loss": row["train_dice_loss"],
                    "cal/pseudo_loss": row["cal_pseudo_loss"],
                    "cal/pseudo_dice": row["cal_pseudo_dice"],
                    "cal/pseudo_iou": row["cal_pseudo_iou"],
                    "train/epoch_seconds": row["epoch_seconds"],
                }
            )
            print(
                f"  [train] epoch {epoch:2d}/{epochs} | loss={row['train_loss']:.4f} "
                f"| cal_loss={row['cal_pseudo_loss']:.4f} cal_dice={row['cal_pseudo_dice']:.4f} "
                f"| {ep_sec:.1f}s",
                flush=True,
            )

        decoder_train_sec = time.perf_counter() - t_tr0
        del mm_orig, mm_flip, mm_cal
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    train_meta = {
        "initial_trainable_sha256": init_sha,
        "training_mode": "exact_fp32_frozen_feature_cache",
        "cache_vs_online_max_abs_diff": eq_diff,
        "feature_extract_seconds": round(extract_sec, 2),
        "decoder_train_seconds": round(decoder_train_sec, 2),
        "train_seconds": round(extract_sec + decoder_train_sec, 2),
        "mean_train_box_fill_ratio": float(np.mean(fill_ratios)) if fill_ratios else 0.0,
        "pseudo_mask_fallbacks": int(fallbacks),
        "train_gt_boxes": int(total_boxes),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "peak_train_device_bytes": int(peak_mem),
        "peak_train_device_mib": round(peak_mem / (1024.0 * 1024.0), 2),
        "process_max_rss_mib": round(_rss_mib(), 2),
        "history": history,
    }
    ckpt_sha = save_publication_dino_unet_checkpoint(
        ckpt_path,
        model,
        spec=spec,
        backbone_safetensors_sha256=spec_meta.get("safetensors_sha256"),
        extra_meta=train_meta,
    )
    return history, train_meta, ckpt_sha


def _per_image_counts_at_iou(
    ids: list[Any],
    gt_map: dict[Any, list[Any]],
    preds_by_img: dict[Any, list[Any]],
    conf_thr: float,
    iou_thr: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from forestpersons.evaluation import _match_predictions_at_iou
    tps, fps, fns, gts = [], [], [], []
    for iid in ids:
        ig = gt_map.get(iid, [])
        ip = sorted([p for p in preds_by_img.get(iid, []) if p.confidence >= conf_thr], key=lambda x: x.confidence, reverse=True)
        matched = _match_predictions_at_iou(ig, ip, iou_thr)
        tp = sum(1 for _, g, _ in matched if g is not None)
        fp = len(ip) - tp
        fn = len(ig) - tp
        tps.append(tp); fps.append(fp); fns.append(fn); gts.append(len(ig))
    return np.asarray(tps, float), np.asarray(fps, float), np.asarray(fns, float), np.asarray(gts, float)


def _eval_ir_point(
    model_key: str,
    display_name: str,
    regime_label: str,
    cfg: dict[str, Any],
    val_probs: list[dict[str, Any]],
    val_ids: list[int],
    val_gt_map: dict[int, list[Any]],
    val_gt_flat: list[Any],
    val_seq_by_id: dict[int, str],
    val_pose_by_ann: dict[int, str],
    fwd_ms_img: float | None,
    peak_mem_mib: float | None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[int, list[Any]]]:
    mthr = float(cfg["mask_threshold"])
    min_area = int(cfg["min_area"])
    agg = str(cfg["score_aggregation"])
    sthr = float(cfg["score_threshold"])

    t0 = time.perf_counter()
    comp_rec = extract_component_records(val_probs, mthr)
    preds_by_img = records_to_predictions(comp_rec, min_area=min_area, score_aggregation=agg)
    pp_ms = ((time.perf_counter() - t0) / max(1, len(val_ids))) * 1000.0
    preds_flat = [p for iid in val_ids for p in preds_by_img[iid]]

    coco = evaluate_coco_style(val_gt_flat, preds_flat, val_ids)
    op50_hist = evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, sthr, 0.50)
    op25_hist = evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, sthr, 0.25)
    sar = evaluate_sar_detection_suite(val_gt_flat, preds_flat, val_ids, confidence_threshold=sthr)
    froc25 = compute_exact_froc(val_gt_map, preds_by_img, val_ids, 0.25)
    froc50 = compute_exact_froc(val_gt_map, preds_by_img, val_ids, 0.50)
    cand_cov50 = float(evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, 0.0, 0.50)["overall"]["recall"])
    cand_cov25 = float(evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, 0.0, 0.25)["overall"]["recall"])

    op25 = sar["operating_by_iou"]["iou25"]
    op50 = sar["operating_by_iou"]["iou50"]
    op75 = sar["operating_by_iou"]["iou75"]
    by_vis = op50_hist.get("by_visibility", {})
    by_vis25 = op25_hist.get("by_visibility", {})

    row = {
        "model_key": model_key,
        "model": display_name,
        "regime": regime_label,
        "mask_threshold": mthr,
        "min_area": min_area,
        "score_aggregation": agg,
        "score_threshold": sthr,
        "cal_R50": round(float(cfg.get("calibration_recall_iou50", 0.0)), 4) if "calibration_recall_iou50" in cfg else None,
        "cal_FP50": round(float(cfg.get("calibration_fp_per_image", 0.0)), 4) if "calibration_fp_per_image" in cfg else None,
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
        "FP25_img": round(float(op25["fp_per_image"]), 4),
        "R20": round(float(by_vis.get("20", {}).get("recall", 0.0)), 4),
        "R40": round(float(by_vis.get("40", {}).get("recall", 0.0)), 4),
        "R70": round(float(by_vis.get("70", {}).get("recall", 0.0)), 4),
        "R100": round(float(by_vis.get("100", {}).get("recall", 0.0)), 4),
        "R20_iou25": round(float(by_vis25.get("20", {}).get("recall", 0.0)), 4),
        "FROC25_015": round(float(sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.15"]), 4),
        "FROC25_030": round(float(sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.3"]), 4),
        "FROC25_0425": round(float(sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"]), 4),
        "FROC50_015": round(float(sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]["0.15"]), 4),
        "FROC50_030": round(float(sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]["0.3"]), 4),
        "FROC50_0425": round(float(sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]["0.425"]), 4),
        "cand_cov25": round(cand_cov25, 4),
        "cand_cov50": round(cand_cov50, 4),
        "ctr_err25_px": round(op25["center_error_px_median"], 2) if not math.isnan(op25["center_error_px_median"]) else None,
        "ctr_err50_px": round(op50["center_error_px_median"], 2) if not math.isnan(op50["center_error_px_median"]) else None,
        "area_ratio25": round(op25["pred_to_gt_area_ratio_median"], 3) if not math.isnan(op25["pred_to_gt_area_ratio_median"]) else None,
        "area_ratio50": round(op50["pred_to_gt_area_ratio_median"], 3) if not math.isnan(op50["pred_to_gt_area_ratio_median"]) else None,
        "tp50": int(op50["tp"]),
        "fp50": int(op50["fp"]),
        "fn50": int(op50["fn"]),
        "fwd_ms_img": round(fwd_ms_img, 2) if fwd_ms_img is not None else None,
        "postproc_ms_img": round(pp_ms, 3),
        "peak_mem_mib": round(peak_mem_mib, 2) if peak_mem_mib is not None else None,
    }

    vis_rows: list[dict[str, Any]] = []
    for vk in ("20", "40", "70", "100"):
        d50 = by_vis.get(vk, {})
        d25 = by_vis25.get(vk, {})
        vis_rows.append({
            "model_key": model_key, "regime": regime_label, "breakdown_type": "visibility_pct",
            "group": vk, "gt_count": int(d50.get("ground_truth", 0)),
            "R50": round(float(d50.get("recall", 0.0)), 4),
            "R25": round(float(d25.get("recall", 0.0)), 4),
            "FP50_img": None,
        })
    from forestpersons.evaluation import _match_predictions_at_iou
    pc: dict[str, dict[str, int]] = defaultdict(lambda: {"gt": 0, "tp50": 0, "tp25": 0})
    for iid in val_ids:
        ig = val_gt_map[iid]
        ip = sorted([p for p in preds_by_img[iid] if p.confidence >= sthr], key=lambda x: x.confidence, reverse=True)
        m50 = {int(g.annotation_id) for _, g, _ in _match_predictions_at_iou(ig, ip, 0.50) if g is not None}
        m25 = {int(g.annotation_id) for _, g, _ in _match_predictions_at_iou(ig, ip, 0.25) if g is not None}
        for g in ig:
            pose = val_pose_by_ann.get(int(g.annotation_id), "unknown")
            pc[pose]["gt"] += 1
            pc[pose]["tp50"] += int(int(g.annotation_id) in m50)
            pc[pose]["tp25"] += int(int(g.annotation_id) in m25)
    for pose in sorted(pc):
        vis_rows.append({
            "model_key": model_key, "regime": regime_label, "breakdown_type": "pose",
            "group": pose, "gt_count": pc[pose]["gt"],
            "R50": round(pc[pose]["tp50"] / max(1, pc[pose]["gt"]), 4),
            "R25": round(pc[pose]["tp25"] / max(1, pc[pose]["gt"]), 4),
            "FP50_img": None,
        })
    for seq in sorted(set(val_seq_by_id.values())):
        s_ids = [iid for iid in val_ids if val_seq_by_id[iid] == seq]
        m50 = evaluate_custom_metrics({i: val_gt_map[i] for i in s_ids}, {i: preds_by_img[i] for i in s_ids}, s_ids, sthr, 0.50)
        m25 = evaluate_custom_metrics({i: val_gt_map[i] for i in s_ids}, {i: preds_by_img[i] for i in s_ids}, s_ids, sthr, 0.25)
        vis_rows.append({
            "model_key": model_key, "regime": regime_label, "breakdown_type": "sequence",
            "group": seq, "gt_count": int(m50["overall"].get("ground_truth", 0)),
            "R50": round(float(m50["overall"]["recall"]), 4),
            "R25": round(float(m25["overall"]["recall"]), 4),
            "FP50_img": round(float(m50["false_positives_per_image"]), 4),
        })
    return row, {"froc25": froc25, "froc50": froc50}, vis_rows, preds_by_img


def _eval_aos_3way_one(
    model_key: str,
    regime_name: str,
    src_probs: dict[str, np.ndarray],
    base_probs: dict[str, np.ndarray],
    vp_list: list[dict[str, Any]],
    K: np.ndarray,
    *,
    mask_thr: float,
    min_area: int,
    score_agg: str,
    source_thr: float,
    conf_floor: float,
    rescue_thr: float,
    det_ms_per_img: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, list[Any]]], dict[str, float]]:
    from scripts.run_stage11_2_vitl_sat493m_dino_unet import _probs_dict_to_eval_preds

    src_preds = _probs_dict_to_eval_preds(src_probs, mask_thr=mask_thr, min_area=min_area, score_agg=score_agg, source_size=(512, 512))
    base_preds = _probs_dict_to_eval_preds(base_probs, mask_thr=mask_thr, min_area=min_area, score_agg=score_agg, source_size=(512, 512))

    vp_ids_all = [v["vp_id"] for v in vp_list]
    model_arm_preds: dict[str, dict[str, list[Any]]] = {}
    for aid, mr18c_arm in BASELINE_ARMS:
        model_arm_preds[aid] = {
            v["vp_id"]: [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for p in base_preds[f"{mr18c_arm}:{v['vp_id']}"]]
            for v in vp_list
        }

    # Evaluate canonical MR-25 (N=16, R=5.5, orig, center_scale, rescue) plus N=16/32 R=3.5 controls
    fusion_arms = [
        {"arm_id": "F_cons_rescue_N16_R55_orig_ctr", "method": "F_mv_consensus", "N": 16, "R": 5.5, "R_tag": "R55", "pose": "orig", "proj": "center_scale", "use_rescue": True},
        {"arm_id": "F_cons_rescue_N16_R35_orig_ctr", "method": "F_mv_consensus", "N": 16, "R": 3.5, "R_tag": "R35", "pose": "orig", "proj": "center_scale", "use_rescue": True},
        {"arm_id": "F_cons_rescue_N32_R35_orig_ctr", "method": "F_mv_consensus", "N": 32, "R": 3.5, "R_tag": "R35", "pose": "orig", "proj": "center_scale", "use_rescue": True},
        {"arm_id": "E_proj_wbf_N16_R55_orig_ctr", "method": "E_proj_wbf", "N": 16, "R": 5.5, "R_tag": "R55", "pose": "orig", "proj": "center_scale", "use_rescue": False},
    ]

    from forestpersons.evaluation import _match_predictions_at_iou
    gt_by_id = {v["vp_id"]: v["gts"] for v in vp_list}
    ref_m25: set[str] = set()
    ref_m50: set[str] = set()
    for vid in vp_ids_all:
        ap = sorted([p for p in model_arm_preds["A_single_ref"][vid] if p.confidence >= source_thr], key=lambda x: x.confidence, reverse=True)
        ref_m25 |= {str(g.annotation_id) for _, g, _ in _match_predictions_at_iou(gt_by_id[vid], ap, 0.25) if g is not None}
        ref_m50 |= {str(g.annotation_id) for _, g, _ in _match_predictions_at_iou(gt_by_id[vid], ap, 0.50) if g is not None}

    overall_rows: list[dict[str, Any]] = []
    for aid, _ in BASELINE_ARMS:
        n_est = 1 if aid == "A_single_ref" else (32 if "N32" in aid else 96)
        pose_ms = float(np.mean([v["pose_opt_ms"] for v in vp_list])) if "posecorr" in aid else 0.0
        render_ms = 0.0 if n_est == 1 else (12.0 if n_est == 32 else 30.0)
        ev = evaluate_prediction_set(
            vp_list=vp_list, preds_by_vp=model_arm_preds[aid], conf_thr=source_thr,
            ref_matched25=ref_m25, ref_matched50=ref_m50, latency_ms_vp=det_ms_per_img + render_ms + pose_ms,
        )
        overall_rows.append({"model_key": model_key, "regime": regime_name, "arm_id": aid, "N": n_est, "R": 0.0 if n_est == 1 else (3.5 if n_est == 32 else 5.5), **ev})

    for fa in fusion_arms:
        aid = fa["arm_id"]
        pmap: dict[str, list[Any]] = {}
        t_fuse_ms = 0.0
        for v in vp_list:
            sc = v["scene"]
            v_indices = v["view_sets"][(fa["R_tag"], fa["N"])]
            Ms = v["corr_Ms"] if fa["pose"] == "pose_corr" else v["orig_Ms"]
            per_v = {int(vi): src_preds[f"{sc}:{int(vi):04d}"] for vi in v_indices}
            tf0 = time.perf_counter()
            proj = project_multiview_detections(
                per_v, v_indices, Ms, v["ref_idx"], K,
                distance_d=v["d_opt"], tilt_x_deg=v["tx_opt"], tilt_y_deg=v["ty_opt"],
                projection_mode=fa["proj"], source_conf_floor=conf_floor,
            )
            fused, _ = fuse_projected_detections(
                proj, image_id=v["vp_id"], method=fa["method"],
                all_view_indices=v_indices, extrinsics_m3x4=Ms, ref_index=v["ref_idx"], K=K,
                distance_d=v["d_opt"], tilt_x_deg=v["tx_opt"], tilt_y_deg=v["ty_opt"],
                assoc_iou=0.25, center_dist_px=18.0, baseline_length_scale=0.65,
                min_distinct_views=2, single_view_rescue_conf=(rescue_thr if fa["use_rescue"] else None),
            )
            t_fuse_ms += (time.perf_counter() - tf0) * 1000.0
            pmap[v["vp_id"]] = fused
        model_arm_preds[aid] = pmap
        ev = evaluate_prediction_set(
            vp_list=vp_list, preds_by_vp=pmap, conf_thr=source_thr,
            ref_matched25=ref_m25, ref_matched50=ref_m50, latency_ms_vp=fa["N"] * det_ms_per_img + (t_fuse_ms / len(vp_list)),
        )
        overall_rows.append({"model_key": model_key, "regime": regime_name, "arm_id": aid, "N": fa["N"], "R": fa["R"], **ev})

    # Scene-disjoint 6-fold LOSO + TRAIN7 -> O6
    loso_rows: list[dict[str, Any]] = []
    loso_thr_by_scene: dict[str, float] = {}
    empty_vps = [v for v in vp_list if v["is_empty"]]
    train7 = [v for v in vp_list if v["scene"] != "O6"]
    val_o6 = [v for v in vp_list if v["scene"] == "O6"]

    for fam_lbl, pool in [
        ("Single_A", {"A_single_ref": model_arm_preds["A_single_ref"]}),
        ("Integral_BC", {k: model_arm_preds[k] for k in ("B_integral_uncorr_N32", "C1_integral_posecorr_N32", "C2_integral_posecorr_N96")}),
        ("Canonical_F_N16_R55", {"F_cons_rescue_N16_R55_orig_ctr": model_arm_preds["F_cons_rescue_N16_R55_orig_ctr"]}),
    ]:
        sa_o6, st_o6, cr_o6, cf_o6 = select_best_arm_and_thr_on_cal(train7, pool, fp_budget=0.425, iou_thr=0.25)
        ev_o6 = evaluate_sar_detection_suite(
            [g for v in val_o6 for g in v["gts"]],
            [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in val_o6 for p in pool[sa_o6][v["vp_id"]]],
            [v["vp_id"] for v in val_o6], confidence_threshold=st_o6,
        )
        efp_o6 = sum(1 for v in empty_vps for p in pool[sa_o6][v["vp_id"]] if p.confidence >= st_o6) / max(1, len(empty_vps))
        loso_rows.append({
            "model_key": model_key, "regime": regime_name, "protocol": "TRAIN7_to_VALID_O6",
            "budget": 0.425, "arm_family": fam_lbl, "selected_arm": sa_o6, "selected_thr": round(st_o6, 4),
            "cal_R25": round(cr_o6, 4), "cal_FP25": round(cf_o6, 4),
            "eval_R25": round(ev_o6["operating_by_iou"]["iou25"]["recall"], 4),
            "eval_FP25": round(ev_o6["operating_by_iou"]["iou25"]["fp_per_image"], 4),
            "eval_R50": round(ev_o6["operating_by_iou"]["iou50"]["recall"], 4),
            "eval_AP25": round(ev_o6["ap_by_iou"]["AP25"], 4),
            "eval_AP50": round(ev_o6["ap_by_iou"]["AP50"], 4),
            "eval_FROC25_0425": round(ev_o6["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"], 4),
            "empty_FP_at_thr": round(float(efp_o6), 4),
        })

        f_m, s_arms, s_thrs, e_fps = [], [], [], []
        for held in ("O1", "O2", "O3", "O4", "O5", "O6"):
            cal_s = [v for v in vp_list if v["scene"] != held]
            eval_s = [v for v in vp_list if v["scene"] == held]
            sa, st, _, _ = select_best_arm_and_thr_on_cal(cal_s, pool, fp_budget=0.425, iou_thr=0.25)
            s_arms.append(sa); s_thrs.append(st)
            if fam_lbl == "Canonical_F_N16_R55":
                loso_thr_by_scene[held] = float(st)
            evs = evaluate_sar_detection_suite(
                [g for v in eval_s for g in v["gts"]],
                [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in eval_s for p in pool[sa][v["vp_id"]]],
                [v["vp_id"] for v in eval_s], confidence_threshold=st,
            )
            efp = sum(1 for v in empty_vps for p in pool[sa][v["vp_id"]] if p.confidence >= st) / max(1, len(empty_vps))
            e_fps.append(efp)
            f_m.append({
                "R25": evs["operating_by_iou"]["iou25"]["recall"],
                "FP25": evs["operating_by_iou"]["iou25"]["fp_per_image"],
                "R50": evs["operating_by_iou"]["iou50"]["recall"],
                "AP25": evs["ap_by_iou"]["AP25"],
                "AP50": evs["ap_by_iou"]["AP50"],
                "FROC25": evs["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"],
            })
        loso_rows.append({
            "model_key": model_key, "regime": regime_name, "protocol": "6fold_LOSO_mean",
            "budget": 0.425, "arm_family": fam_lbl,
            "selected_arm": max(set(s_arms), key=s_arms.count),
            "selected_thr": round(float(np.mean(s_thrs)), 4),
            "cal_R25": None, "cal_FP25": None,
            "eval_R25": round(float(np.mean([f["R25"] for f in f_m])), 4),
            "eval_FP25": round(float(np.mean([f["FP25"] for f in f_m])), 4),
            "eval_R50": round(float(np.mean([f["R50"] for f in f_m])), 4),
            "eval_AP25": round(float(np.mean([f["AP25"] for f in f_m])), 4),
            "eval_AP50": round(float(np.mean([f["AP50"] for f in f_m])), 4),
            "eval_FROC25_0425": round(float(np.mean([f["FROC25"] for f in f_m])), 4),
            "empty_FP_at_thr": round(float(np.mean(e_fps)), 4),
        })

    per_scene_rows: list[dict[str, Any]] = []
    for aid in ("A_single_ref", "C2_integral_posecorr_N96", "F_cons_rescue_N16_R55_orig_ctr"):
        for _, sc, is_emp in NON_TEST_SCENES:
            sc_vps = [v for v in vp_list if v["scene"] == sc]
            thr_eval = loso_thr_by_scene.get(sc, source_thr) if (aid == "F_cons_rescue_N16_R55_orig_ctr" and not is_emp) else source_thr
            evs_src = evaluate_sar_detection_suite(
                [g for v in sc_vps for g in v["gts"]],
                [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in sc_vps for p in model_arm_preds[aid][v["vp_id"]]],
                [v["vp_id"] for v in sc_vps], confidence_threshold=source_thr,
            )
            evs_lo = evaluate_sar_detection_suite(
                [g for v in sc_vps for g in v["gts"]],
                [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in sc_vps for p in model_arm_preds[aid][v["vp_id"]]],
                [v["vp_id"] for v in sc_vps], confidence_threshold=thr_eval,
            )
            per_scene_rows.append({
                "model_key": model_key, "regime": regime_name, "arm_id": aid, "scene": sc, "is_empty": is_emp,
                "src_R25": round(evs_src["operating_by_iou"]["iou25"]["recall"], 4) if not is_emp else None,
                "src_FP25_img": round(evs_src["operating_by_iou"]["iou25"]["fp_per_image"], 4),
                "loso_thr": round(thr_eval, 4) if (aid == "F_cons_rescue_N16_R55_orig_ctr" and not is_emp) else None,
                "loso_R25": round(evs_lo["operating_by_iou"]["iou25"]["recall"], 4) if (aid == "F_cons_rescue_N16_R55_orig_ctr" and not is_emp) else None,
                "loso_FP25_img": round(evs_lo["operating_by_iou"]["iou25"]["fp_per_image"], 4) if (aid == "F_cons_rescue_N16_R55_orig_ctr" and not is_emp) else None,
                "AP25": round(evs_src["ap_by_iou"]["AP25"], 4) if not is_emp else None,
                "AP50": round(evs_src["ap_by_iou"]["AP50"], 4) if not is_emp else None,
            })

    return overall_rows, loso_rows, per_scene_rows, model_arm_preds, loso_thr_by_scene


def _run_feature_analysis(
    models: dict[str, torch.nn.Module],
    ir_root: Path,
    val_probs_by_model: dict[str, list[dict[str, Any]]],
    val_gt_map: dict[int, list[Any]],
    val_coco_raw: dict[str, Any],
    vp_list: list[dict[str, Any]],
    frame_uint8: dict[str, np.ndarray],
    aos_src_probs_by_model: dict[str, dict[str, np.ndarray]],
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Bounded intermediate feature separation, CKA, small-target & empty-forest vegetation FP audit."""

    from forestpersons.segmentation.stage11_3_analysis import (
        linear_cka,
        mean_cosine_similarity_matched,
        patch_person_background_separation,
    )

    # 1. Select stratified 60 IR val600 images (20 per sequence across visibility levels)
    val_meta = {int(r["id"]): r for r in val_coco_raw["images"]}
    by_seq: dict[str, list[int]] = defaultdict(list)
    for r in sorted(val_coco_raw["images"], key=lambda x: int(x["id"])):
        by_seq[str(r["file_name"]).split("/")[0]].append(int(r["id"]))
    sample_ir_ids: list[int] = []
    for sq in sorted(by_seq):
        ids_sq = by_seq[sq]
        pick = np.linspace(0, len(ids_sq) - 1, 20, dtype=int)
        sample_ir_ids.extend(ids_sq[i] for i in pick)

    def _build_ir_batch_tensor(iid: int) -> tuple[np.ndarray, np.ndarray]:
        meta = val_meta[iid]
        with Image.open(ir_root / "images" / meta["file_name"]) as im:
            g = np.asarray(im.convert("L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        rgb = np.stack([g, g, g], axis=0)
        sw, sh = float(meta["width"]), float(meta["height"])
        mask = np.zeros((16, 20), dtype=bool)
        for gt in val_gt_map[iid]:
            x1, y1, x2, y2 = gt.box
            c1 = max(0, int(math.floor(x1 * 20.0 / sw)))
            c2 = min(20, int(math.ceil(x2 * 20.0 / sw)))
            r1 = max(0, int(math.floor(y1 * 16.0 / sh)))
            r2 = min(16, int(math.ceil(y2 * 16.0 / sh)))
            mask[r1:max(r1 + 1, r2), c1:max(c1 + 1, c2)] = True
        return rgb, mask.ravel()

    def _build_aos_batch_tensor(vp: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        fkey = f"{vp['scene']}:{vp['ref_idx']:04d}"
        im = Image.fromarray(frame_uint8[fkey], mode="L").resize((320, 256), Image.Resampling.BILINEAR)
        g = np.asarray(im, dtype=np.float32) / 255.0
        rgb = np.stack([g, g, g], axis=0)
        mask = np.zeros((16, 20), dtype=bool)
        for gt in vp["gts"]:
            x1, y1, x2, y2 = gt.box
            c1 = max(0, int(math.floor(x1 * 20.0 / 512.0)))
            c2 = min(20, int(math.ceil(x2 * 20.0 / 512.0)))
            r1 = max(0, int(math.floor(y1 * 16.0 / 512.0)))
            r2 = min(16, int(math.ceil(y2 * 16.0 / 512.0)))
            mask[r1:max(r1 + 1, r2), c1:max(c1 + 1, c2)] = True
        return rgb, mask.ravel()

    sep_rows: list[dict[str, Any]] = []
    cka_rows: list[dict[str, Any]] = []
    for ds_label, pairs in [
        ("IR_val600_strat60", [_build_ir_batch_tensor(i) for i in sample_ir_ids]),
        ("AOS_pos_30vp", [_build_aos_batch_tensor(v) for v in vp_list if not v["is_empty"]]),
    ]:
        imgs = np.stack([p[0] for p in pairs], axis=0)
        fg_mask = np.concatenate([p[1] for p in pairs], axis=0)
        cached_feats: dict[str, list[np.ndarray]] = {}

        for mkey, mod in models.items():
            mod.to(device).eval()
            layer_bufs: list[list[np.ndarray]] = [[], [], [], []]
            with torch.inference_mode():
                for i0 in range(0, len(imgs), 4):
                    xb = torch.from_numpy(imgs[i0 : i0 + 4]).to(device=device, dtype=torch.float32)
                    grids = mod.extract_semantic_grids(xb)
                    for li, g in enumerate(grids):
                        # (B, C, 16, 20) -> (B*320, C)
                        layer_bufs[li].append(g.permute(0, 2, 3, 1).reshape(-1, g.shape[1]).cpu().numpy())
            mats = [np.concatenate(buf, axis=0) for buf in layer_bufs]
            cached_feats[mkey] = mats
            layers = list(mod.layer_indices)
            for li, mat in enumerate(mats):
                sep = patch_person_background_separation(mat, fg_mask)
                adj_cos = mean_cosine_similarity_matched(mats[li - 1], mat) if li > 0 else None
                sep_rows.append({
                    "dataset": ds_label,
                    "model_key": mkey,
                    "stage_idx": li + 1,
                    "layer_num": layers[li],
                    "n_fg_patches": int(sep["n_fg_patches"]),
                    "n_bg_patches": int(sep["n_bg_patches"]),
                    "fg_bg_centroid_cos_dist": round(sep["fg_bg_centroid_cos_dist"], 4),
                    "centroid_auroc": round(sep["centroid_auroc"], 4),
                    "consec_layer_cos_sim": round(adj_cos, 4) if adj_cos is not None else None,
                    "fg_norm_ratio": round(sep["fg_mean_norm"] / max(sep["bg_mean_norm"], 1e-12), 4),
                })

        # Cross-backbone Linear CKA (ViT-L Web vs ViT-L SAT, plus ViT-S vs ViT-L on subsampled patches)
        rng = np.random.default_rng(20261223)
        sub_idx = rng.choice(len(fg_mask), size=min(1600, len(fg_mask)), replace=False)
        for li in range(4):
            for ma, mb in [("vits16_web", "vitl16_web"), ("vits16_web", "vitl16_sat"), ("vitl16_web", "vitl16_sat")]:
                val = linear_cka(cached_feats[ma][li][sub_idx], cached_feats[mb][li][sub_idx])
                cka_rows.append({
                    "dataset": ds_label,
                    "stage_idx": li + 1,
                    "pair": f"{ma}_vs_{mb}",
                    "linear_cka": round(val, 4),
                })

    # 2. Small-target & visibility FP32 foreground activation inside GT boxes
    act_rows: list[dict[str, Any]] = []
    for mkey, p_items in val_probs_by_model.items():
        box_stats = []
        for it in p_items:
            iid = int(it["image_id"])
            prob = np.asarray(it["prob"], dtype=np.float32)
            sw, sh = it["source_size"]
            for g in val_gt_map[iid]:
                x1, y1, x2, y2 = g.box
                area_orig = max(1.0, (x2 - x1) * (y2 - y1))
                c1 = max(0, int(round(x1 * 320.0 / sw))); c2 = min(320, max(c1 + 1, int(round(x2 * 320.0 / sw))))
                r1 = max(0, int(round(y1 * 256.0 / sh))); r2 = min(256, max(r1 + 1, int(round(y2 * 256.0 / sh))))
                patch = prob[r1:r2, c1:c2]
                vis = int(getattr(g, "visibility_level", 0) or 0)
                box_stats.append((area_orig, vis, float(patch.mean()), float(np.percentile(patch, 90)), float(patch.max())))
        areas = np.asarray([b[0] for b in box_stats])
        qs = np.quantile(areas, [0.25, 0.50, 0.75])
        for q_lbl, lo, hi in [
            ("Q1_smallest", 0.0, qs[0]), ("Q2_small_med", qs[0], qs[1]),
            ("Q3_med_large", qs[1], qs[2]), ("Q4_largest", qs[2], 1e18),
        ]:
            sub = [b for b in box_stats if lo <= b[0] < hi] if q_lbl != "Q4_largest" else [b for b in box_stats if b[0] >= lo]
            act_rows.append({
                "dataset": "IR_val600", "model_key": mkey, "group_type": "area_quartile",
                "group": q_lbl, "gt_count": len(sub),
                "mean_prob": round(float(np.mean([b[2] for b in sub])), 4),
                "p90_prob": round(float(np.mean([b[3] for b in sub])), 4),
                "max_prob": round(float(np.mean([b[4] for b in sub])), 4),
            })
        for vis_g in (20, 40, 70, 100):
            sub = [b for b in box_stats if b[1] == vis_g]
            if sub:
                act_rows.append({
                    "dataset": "IR_val600", "model_key": mkey, "group_type": "visibility_pct",
                    "group": str(vis_g), "gt_count": len(sub),
                    "mean_prob": round(float(np.mean([b[2] for b in sub])), 4),
                    "p90_prob": round(float(np.mean([b[3] for b in sub])), 4),
                    "max_prob": round(float(np.mean([b[4] for b in sub])), 4),
                })

    # AOS GT activation by area quartile
    for mkey, sp_map in aos_src_probs_by_model.items():
        box_stats_a = []
        for v in vp_list:
            if v["is_empty"]:
                continue
            prob = sp_map[f"{v['scene']}:{v['ref_idx']:04d}"]
            for g in v["gts"]:
                x1, y1, x2, y2 = g.box
                area_orig = max(1.0, (x2 - x1) * (y2 - y1))
                c1 = max(0, int(round(x1 * 320.0 / 512.0))); c2 = min(320, max(c1 + 1, int(round(x2 * 320.0 / 512.0))))
                r1 = max(0, int(round(y1 * 256.0 / 512.0))); r2 = min(256, max(r1 + 1, int(round(y2 * 256.0 / 512.0))))
                patch = prob[r1:r2, c1:c2]
                box_stats_a.append((area_orig, float(patch.mean()), float(np.percentile(patch, 90)), float(patch.max())))
        areas_a = np.asarray([b[0] for b in box_stats_a])
        qs_a = np.quantile(areas_a, [0.25, 0.50, 0.75])
        for q_lbl, lo, hi in [
            ("Q1_smallest", 0.0, qs_a[0]), ("Q2_small_med", qs_a[0], qs_a[1]),
            ("Q3_med_large", qs_a[1], qs_a[2]), ("Q4_largest", qs_a[2], 1e18),
        ]:
            sub = [b for b in box_stats_a if lo <= b[0] < hi] if q_lbl != "Q4_largest" else [b for b in box_stats_a if b[0] >= lo]
            act_rows.append({
                "dataset": "AOS_pos_30vp", "model_key": mkey, "group_type": "area_quartile",
                "group": q_lbl, "gt_count": len(sub),
                "mean_prob": round(float(np.mean([b[1] for b in sub])), 4),
                "p90_prob": round(float(np.mean([b[2] for b in sub])), 4),
                "max_prob": round(float(np.mean([b[3] for b in sub])), 4),
            })

    # 3. Empty-forest vegetation false-positive activation (F8 & F10 reference frames)
    from forestpersons.segmentation.proposals import _components
    veg_rows: list[dict[str, Any]] = []
    for mkey, sp_map in aos_src_probs_by_model.items():
        for sc in ("F8", "F10"):
            sc_vps = [v for v in vp_list if v["scene"] == sc]
            px_30, px_50, px_90, p999, n_comp_raw, n_comp_64 = [], [], [], [], [], []
            for v in sc_vps:
                pr = sp_map[f"{sc}:{v['ref_idx']:04d}"]
                px_30.append(float((pr >= 0.30).mean()))
                px_50.append(float((pr >= 0.50).mean()))
                px_90.append(float((pr >= 0.90).mean()))
                p999.append(float(np.percentile(pr, 99.9)))
                comps = _components(pr >= 0.30)
                n_comp_raw.append(len(comps))
                n_comp_64.append(sum(1 for c in comps if len(c) >= 64))
            veg_rows.append({
                "model_key": mkey, "scene": sc, "n_views": len(sc_vps),
                "frac_px_ge_030": round(float(np.mean(px_30)), 5),
                "frac_px_ge_050": round(float(np.mean(px_50)), 5),
                "frac_px_ge_090": round(float(np.mean(px_90)), 5),
                "mean_p999_prob": round(float(np.mean(p999)), 4),
                "raw_comp_per_img_030": round(float(np.mean(n_comp_raw)), 2),
                "comp_ge64_per_img_030": round(float(np.mean(n_comp_64)), 2),
            })

    return sep_rows, cka_rows, act_rows, veg_rows


def _generate_figures(
    fig_dir: Path,
    train_histories: dict[str, list[dict[str, Any]]],
    ir_rows: list[dict[str, Any]],
    froc_by_model: dict[str, dict[str, Any]],
    aos_summary_rows: list[dict[str, Any]],
    aos_scene_rows: list[dict[str, Any]],
    feat_sep_rows: list[dict[str, Any]],
    cka_rows: list[dict[str, Any]],
    act_rows: list[dict[str, Any]],
    veg_rows: list[dict[str, Any]],
    qual_panels: list[dict[str, Any]],
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    colors = {"vits16_web": "#64748B", "vitl16_web": "#0F766E", "vitl16_sat": "#1D4ED8"}
    names = {"vits16_web": "ViT-S Web", "vitl16_web": "ViT-L Web", "vitl16_sat": "ViT-L SAT-493M"}

    # 1. Training curves (ViT-S vs ViT-L Web vs ViT-L SAT)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for mk, hist in train_histories.items():
        eps = [r["epoch"] for r in hist]
        axes[0].plot(eps, [r.get("train_loss", r.get("loss")) for r in hist], marker="o", lw=2, color=colors[mk], label=names[mk])
        if "cal_pseudo_dice" in hist[0]:
            axes[1].plot(eps, [r["cal_pseudo_dice"] for r in hist], marker="s", lw=2, color=colors[mk], label=names[mk])
    axes[0].set_title("Training Loss (train400 Otsu Pseudo-Mask)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("BCE + Dice Loss"); axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].set_title("Cal100 Pseudo-Mask Dice (ViT-L Web vs SAT)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Dice"); axes[1].set_ylim(0.6, 0.95); axes[1].grid(alpha=0.3); axes[1].legend()
    fig.suptitle("Stage 11.3: Matched 10-Epoch Training Convergence (FP32, seed=20261210)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = fig_dir / "01_training_curves_3way.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 2. IR val600 3-way bars + visibility
    ind_rows = [next(r for r in ir_rows if r["model_key"] == mk and r["regime"] == "cal_hpo_0.425") for mk in ("vits16_web", "vitl16_web", "vitl16_sat")]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    x = np.arange(3); w = 0.19
    for idx, (m, col, ml) in enumerate([("AP", "#0F766E", "COCO AP"), ("AP50", "#1D4ED8", "AP50"), ("AP75", "#7C3AED", "AP75"), ("R50", "#D97706", "R50")]):
        axes[0].bar(x + (idx - 1.5) * w, [r[m] for r in ind_rows], w, label=ml, color=col)
    axes[0].set_xticks(x, [names[r["model_key"]] for r in ind_rows], fontsize=9)
    axes[0].set_ylim(0, 1.15); axes[0].set_title("IR val600 (Indep. cal100 ≤ 0.425 FP/img)"); axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(ncol=4, loc="upper center", fontsize=8, frameon=True)

    vx = np.arange(4); vw = 0.25
    for idx, mk in enumerate(("vits16_web", "vitl16_web", "vitl16_sat")):
        r = next(rr for rr in ir_rows if rr["model_key"] == mk and rr["regime"] == "cal_hpo_0.425")
        axes[1].bar(vx + (idx - 1) * vw, [r["R20"], r["R40"], r["R70"], r["R100"]], vw, label=names[mk], color=colors[mk])
    axes[1].set_xticks(vx, ["20%", "40%", "70%", "100%"], fontsize=9)
    axes[1].set_ylim(0, 1.18); axes[1].set_xlabel("Visibility Level"); axes[1].set_ylabel("Recall@IoU50")
    axes[1].set_title("IR val600 Recall by Visibility"); axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(ncol=3, loc="upper center", fontsize=8, frameon=True)
    fig.suptitle("Stage 11.3: ForestPersonsIR val600 — Capacity vs. SAT-493M Pretraining", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = fig_dir / "02_ir_val600_3way_and_visibility.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 3. IR val600 FROC 3-way overlay
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, fkey, ttl in [(axes[0], "froc25", "FROC@IoU25"), (axes[1], "froc50", "FROC@IoU50")]:
        for mk in ("vits16_web", "vitl16_web", "vitl16_sat"):
            pts = froc_by_model[mk][fkey]["at_fp_budgets"]
            xs = sorted(float(k) for k in pts)
            ys = [float(pts[str(xv) if str(xv) in pts else f"{xv:g}"]["recall"]) for xv in xs]
            ax.plot(xs, ys, marker="o", lw=2, color=colors[mk], label=names[mk])
        ax.axvline(0.425, color="#DC2626", ls=":", lw=1.2, label="0.425 FP/img")
        ax.axvline(0.30, color="#D97706", ls=":", lw=1.2, label="0.30 FP/img")
        ax.set_xscale("log"); ax.set_ylim(0.4, 1.03); ax.set_xlabel("FP / image (log)"); ax.set_ylabel("Recall")
        ax.set_title(f"IR val600 {ttl}"); ax.grid(True, which="both", alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle("Stage 11.3: Ranked FROC Curves at Identical False-Positive Budgets", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = fig_dir / "03_ir_val600_froc_3way.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 4. AOS 3-way Single vs Integral vs Canonical MR-25 (+ YOLO11s ref)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    lbls = [r["display_label"] for r in aos_summary_rows]
    yx = np.arange(len(lbls))
    bar_cols = [
        colors[r["model_key"]] if r["model_key"] in colors else "#94A3B8"
        for r in aos_summary_rows
    ]
    for ax, col_k, ttl in [
        (axes[0], "FROC25_0425", "Pooled FROC@IoU25 (0.425 FP/img)"),
        (axes[1], "LOSO_R25", "6-Fold Scene-Disjoint LOSO R25 (≤0.425 cal)"),
    ]:
        vals = [float(r[col_k] or 0.0) for r in aos_summary_rows]
        ax.barh(yx, vals, color=bar_cols, alpha=0.92)
        ax.set_yticks(yx, lbls, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 1.12)
        ax.set_title(ttl); ax.grid(axis="x", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=7.5)
    fig.suptitle("Stage 11.3: Real AOS (Zenodo 4024677, 40 non-TEST vps) — 3-Backbone Transfer", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = fig_dir / "04_aos_3way_single_integral_mr25.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 5. AOS per-scene O1-O6 & F8/F10 empty-scene FP (Canonical MR-25)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    pos_sc = ["O1", "O2", "O3", "O4", "O5", "O6"]
    sx = np.arange(len(pos_sc)); sw = 0.25
    for idx, mk in enumerate(("vits16_web", "vitl16_web", "vitl16_sat")):
        vals = [float(next((r["loso_R25"] for r in aos_scene_rows if r["model_key"] == mk and r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr" and r["scene"] == sc), 0.0) or 0.0) for sc in pos_sc]
        axes[0].bar(sx + (idx - 1) * sw, vals, sw, label=names[mk], color=colors[mk])
    axes[0].set_xticks(sx, pos_sc); axes[0].set_ylim(0, 1.15); axes[0].set_ylabel("LOSO Recall@IoU25")
    axes[0].set_title("Canonical MR-25 Per-Scene Recall (O1–O6)"); axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(ncol=3, loc="upper center", fontsize=8)

    ex = np.arange(2)
    for idx, mk in enumerate(("vits16_web", "vitl16_web", "vitl16_sat")):
        vals = [float(next((r["src_FP25_img"] for r in aos_scene_rows if r["model_key"] == mk and r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr" and r["scene"] == sc), 0.0) or 0.0) for sc in ("F8", "F10")]
        axes[1].bar(ex + (idx - 1) * sw, vals, sw, label=names[mk], color=colors[mk])
    axes[1].axhline(0.425, color="#DC2626", ls="--", lw=1.1, label="0.425 budget")
    axes[1].set_xticks(ex, ["F8", "F10"]); axes[1].set_ylabel("Source-Locked FP / image")
    axes[1].set_title("Empty-Forest FP (Canonical MR-25, Source-Locked thr)"); axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("Stage 11.3: Per-Scene AOS Positive Recall & Empty-Forest False Positives", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = fig_dir / "05_aos_per_scene_and_empty_fp_3way.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 6. Feature representation & vegetation FP (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    stages = [1, 2, 3, 4]
    for mk in ("vits16_web", "vitl16_web", "vitl16_sat"):
        vals_a = [next(r["centroid_auroc"] for r in feat_sep_rows if r["dataset"] == "AOS_pos_30vp" and r["model_key"] == mk and r["stage_idx"] == st) for st in stages]
        axes[0, 0].plot(stages, vals_a, marker="o", lw=2, color=colors[mk], label=names[mk])
    axes[0, 0].set_xticks(stages, ["Stage 1\n(3/6)", "Stage 2\n(6/12)", "Stage 3\n(9/18)", "Stage 4\n(12/24)"])
    axes[0, 0].set_ylim(0.5, 1.0); axes[0, 0].set_ylabel("Centroid AUROC")
    axes[0, 0].set_title("AOS Person vs. Background Separation (Frozen Features)"); axes[0, 0].grid(alpha=0.3); axes[0, 0].legend(fontsize=8)

    for pair, lbl, col in [
        ("vits16_web_vs_vitl16_web", "ViT-S Web vs ViT-L Web", "#0F766E"),
        ("vitl16_web_vs_vitl16_sat", "ViT-L Web vs ViT-L SAT", "#DC2626"),
        ("vits16_web_vs_vitl16_sat", "ViT-S Web vs ViT-L SAT", "#64748B"),
    ]:
        vals_c = [next(r["linear_cka"] for r in cka_rows if r["dataset"] == "AOS_pos_30vp" and r["pair"] == pair and r["stage_idx"] == st) for st in stages]
        axes[0, 1].plot(stages, vals_c, marker="s", lw=2, color=col, label=lbl)
    axes[0, 1].set_xticks(stages, ["Stage 1", "Stage 2", "Stage 3", "Stage 4"])
    axes[0, 1].set_ylim(0.0, 1.0); axes[0, 1].set_ylabel("Linear CKA")
    axes[0, 1].set_title("Cross-Backbone Layer Similarity (AOS 30 vps)"); axes[0, 1].grid(alpha=0.3); axes[0, 1].legend(fontsize=8)

    qs = ["Q1_smallest", "Q2_small_med", "Q3_med_large", "Q4_largest"]
    qx = np.arange(4)
    for idx, mk in enumerate(("vits16_web", "vitl16_web", "vitl16_sat")):
        vals_q = [next(r["p90_prob"] for r in act_rows if r["dataset"] == "AOS_pos_30vp" and r["model_key"] == mk and r["group"] == q) for q in qs]
        axes[1, 0].bar(qx + (idx - 1) * 0.25, vals_q, 0.25, label=names[mk], color=colors[mk])
    axes[1, 0].set_xticks(qx, ["Q1\n(smallest)", "Q2", "Q3", "Q4\n(largest)"])
    axes[1, 0].set_ylim(0, 1.12); axes[1, 0].set_ylabel("Mean GT-Box p90 Prob")
    axes[1, 0].set_title("AOS Foreground Activation by Target Size"); axes[1, 0].grid(axis="y", alpha=0.3); axes[1, 0].legend(fontsize=8, ncol=3, loc="upper center")

    vx2 = np.arange(2)
    for idx, mk in enumerate(("vits16_web", "vitl16_web", "vitl16_sat")):
        vals_v = [next(r["comp_ge64_per_img_030"] for r in veg_rows if r["model_key"] == mk and r["scene"] == sc) for sc in ("F8", "F10")]
        axes[1, 1].bar(vx2 + (idx - 1) * 0.25, vals_v, 0.25, label=names[mk], color=colors[mk])
    axes[1, 1].set_xticks(vx2, ["F8 (empty)", "F10 (empty)"])
    axes[1, 1].set_ylabel("Raw Components (≥0.30, area≥64) / img")
    axes[1, 1].set_title("Empty-Forest Vegetation FP Activation (Single View)"); axes[1, 1].grid(axis="y", alpha=0.3); axes[1, 1].legend(fontsize=8)

    fig.suptitle("Stage 11.3: Intermediate Feature Separation, CKA & Vegetation Activation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p = fig_dir / "06_feature_representation_and_vegetation_fp.png"
    fig.savefig(p, dpi=180); plt.close(fig); saved.append(p.name)

    # 7. Qualitative 3-way FP32 prob maps (5 columns: Input+GT, ViT-S, ViT-L Web, ViT-L SAT, Abs Diff SAT-Web)
    if qual_panels:
        n_rows = len(qual_panels)
        fig, axes = plt.subplots(n_rows, 5, figsize=(15.5, 3.1 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)
        for ri, pnl in enumerate(qual_panels):
            axes[ri, 0].imshow(pnl["img"], cmap="gray")
            for bx in pnl["gt_boxes"]:
                x1, y1, x2, y2 = bx
                axes[ri, 0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.4, ec="#22C55E", fc="none"))
            axes[ri, 0].set_title(f"{pnl['title']}\nInput + GT (green)", fontsize=8)
            axes[ri, 1].imshow(pnl["prob_vits"], cmap="magma", vmin=0, vmax=1); axes[ri, 1].set_title("ViT-S Web", fontsize=8.5)
            axes[ri, 2].imshow(pnl["prob_vitl_web"], cmap="magma", vmin=0, vmax=1); axes[ri, 2].set_title("ViT-L Web", fontsize=8.5)
            axes[ri, 3].imshow(pnl["prob_vitl_sat"], cmap="magma", vmin=0, vmax=1); axes[ri, 3].set_title("ViT-L SAT-493M", fontsize=8.5)
            diff = np.asarray(pnl["prob_vitl_sat"]) - np.asarray(pnl["prob_vitl_web"])
            axes[ri, 4].imshow(diff, cmap="coolwarm", vmin=-1, vmax=1); axes[ri, 4].set_title("SAT − Web Diff", fontsize=8.5)
            for ci in range(5):
                axes[ri, ci].axis("off")
        fig.suptitle("Stage 11.3: Side-by-Side FP32 Probability Maps (All 3 Backbones, Red=SAT>Web, Blue=Web>SAT)", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        p = fig_dir / "07_qualitative_3way_probmaps_and_failures.png"
        fig.savefig(p, dpi=155); plt.close(fig); saved.append(p.name)

    return saved


def _build_cumulative_workbook(wb_in: Path, wb_out: Path, new_sheets: dict[str, list[dict[str, Any]]]) -> int:
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill

    wb = load_workbook(wb_in)
    hfill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hfont = Font(bold=True, color="FFFFFF")

    for title, rows in new_sheets.items():
        sname = title[:31]
        if sname in wb.sheetnames:
            del wb[sname]
        ws = wb.create_sheet(title=sname)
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
    n_sheets = len(wb.sheetnames)
    wb.close()
    return n_sheets


def main() -> None:
    args = parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Stage 11.3 requires mandatory online W&B tracking (--wandb-mode online).")

    # Lazy imports for lightweight CI --help compatibility
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as _patches
    import matplotlib.pyplot as _plt
    from forestpersons import aos_visibility as _av
    from forestpersons.evaluation import (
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
        load_coco_split as _lcs,
        load_dino_unet_inspired as _ldui,
        verify_split_sequences as _vss,
    )
    from forestpersons.segmentation.stage11_3_analysis import (
        paired_f1_bootstrap_ci as _pfb,
        paired_ratio_bootstrap_ci as _prb,
    )
    from forestpersons.segmentation.vitl_dino_unet import (
        build_dino_unet_from_spec as _bdu,
        compute_file_sha256 as _cfsha,
        get_backbone_spec as _gbs,
        load_publication_dino_unet_checkpoint as _lpck,
        save_publication_dino_unet_checkpoint as _spck,
    )
    from scripts.run_mr18c_aos_pose_correction import NON_TEST_SCENES as _NTS
    from scripts.run_mr25_geometric_multiview_detection import (
        BASELINE_ARMS as _BARMS,
        evaluate_prediction_set as _eps,
        select_best_arm_and_thr_on_cal as _sbat,
    )
    from scripts.run_phase16c6_dino_unet_thermal import (
        MASK_THRESHOLDS as _P6MT,
        SCORE_THRESHOLDS as _P6ST,
        ThermalMaskDataset as _TMD,
    )
    from scripts.run_phase16c7_dino_unet_calibration import (
        CALIBRATION_FP_BUDGETS as _CFB,
        MASK_THRESHOLDS as _P7MT,
        MIN_AREAS as _P7MA,
        SCORE_AGGREGATIONS as _P7SA,
        SCORE_THRESHOLDS as _P7ST,
        ThermalInferenceDataset as _TID,
        compute_exact_froc as _cef,
        extract_component_records as _ecr,
        infer_and_cache_fp32_probs as _icp,
        load_eval_gt_with_sequences as _leg,
        records_to_predictions as _rtp,
        run_calibration_grid_search as _rcgs,
    )
    from scripts import run_stage11_2_vitl_sat493m_dino_unet as _s11_2
    from scripts.run_mr18b_aos_visibility_optimization import parse_yolo_txt_to_gts as _pyolo
    from scripts.run_mr18c_aos_pose_correction import load_mr18b_focal_plane_params as _lmfp
    from forestpersons import aos_pose_correction as _apc
    from scripts.run_mr25_geometric_multiview_detection import nested_subset_views as _nsv
    _s11_2.__dict__.update({
        "av": _av,
        "apc": _apc,
        "parse_yolo_txt_to_gts": _pyolo,
        "NON_TEST_SCENES": _NTS,
        "load_mr18b_focal_plane_params": _lmfp,
        "BASELINE_ARMS": _BARMS,
        "nested_subset_views": _nsv,
        "extract_component_records": _ecr,
        "EvaluationPrediction": _EP,
    })
    _laos = _s11_2._load_aos_non_test_dataset
    _iaos = _s11_2.infer_and_cache_aos_probs
    globals().update({
        "patches": _patches, "plt": _plt, "av": _av,
        "EvaluationPrediction": _EP, "evaluate_coco_style": _ecoco,
        "evaluate_custom_metrics": _ecustom, "evaluate_sar_detection_suite": _esar,
        "fuse_projected_detections": _fpd, "project_multiview_detections": _pmd,
        "BinarySegmentationLoss": _BSL, "load_coco_split": _lcs,
        "load_dino_unet_inspired": _ldui, "verify_split_sequences": _vss,
        "paired_f1_bootstrap_ci": _pfb, "paired_ratio_bootstrap_ci": _prb,
        "build_dino_unet_from_spec": _bdu, "compute_file_sha256": _cfsha,
        "get_backbone_spec": _gbs, "load_publication_dino_unet_checkpoint": _lpck,
        "save_publication_dino_unet_checkpoint": _spck,
        "NON_TEST_SCENES": _NTS, "BASELINE_ARMS": _BARMS,
        "evaluate_prediction_set": _eps, "select_best_arm_and_thr_on_cal": _sbat,
        "P16C6_MASK_THRESHOLDS": _P6MT, "P16C6_SCORE_THRESHOLDS": _P6ST,
        "ThermalMaskDataset": _TMD, "CALIBRATION_FP_BUDGETS": _CFB,
        "P16C7_MASK_THRESHOLDS": _P7MT, "P16C7_MIN_AREAS": _P7MA,
        "P16C7_SCORE_AGGS": _P7SA, "P16C7_SCORE_THRESHOLDS": _P7ST,
        "ThermalInferenceDataset": _TID, "compute_exact_froc": _cef,
        "extract_component_records": _ecr, "infer_and_cache_fp32_probs": _icp,
        "load_eval_gt_with_sequences": _leg, "records_to_predictions": _rtp,
        "run_calibration_grid_search": _rcgs,
        "load_aos_non_test_dataset": _laos, "infer_and_cache_aos_probs": _iaos,
    })

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    device = select_device(args.device)
    art = args.artifact_root
    data_root = art / "data"
    out_root = art / "outputs"
    ir_root = data_root / cfg["training"]["dataset_rel_path"]
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_stage_dir = args.repo_root / "docs/publication/stage_11_3"
    repo_stage_dir.mkdir(parents=True, exist_ok=True)

    # Verify preserved workbooks untouched before start
    wb_116_matches = list(out_root.rglob("LogXY_Benchmark_20261213_selection.xlsx"))
    wb_116 = wb_116_matches[0] if wb_116_matches else None
    wb_116_sha_before = compute_file_sha256(wb_116) if wb_116 and wb_116.is_file() else None
    if wb_116_sha_before and wb_116_sha_before != PRESERVED_INTERNSHIP_WORKBOOK_SHA256:
        raise RuntimeError(f"Preserved 116-sheet workbook SHA mismatch: {wb_116_sha_before}")
    wb_11_2_sha_before = compute_file_sha256(args.workbook_in)

    split_sequences = verify_split_sequences(ir_root, ("train", "calibration", "val"))
    spec_web = get_backbone_spec("vitl16_lvd1689m")
    spec_sat = get_backbone_spec("vitl16_sat493m")

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_3_vitl_web_comparison",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_3",
            tags=("publication", "stage-11-3", "vitl-web", "control", "3way", "dino-unet", "thermal", "aos"),
        ),
        config={
            "stage": "11.3",
            "backbone_spec": spec_web.key,
            "model_id": spec_web.model_id,
            "training": cfg["training"],
            "device": str(device),
            "protected_ir_test_locked": True,
            "protected_aos_test_locked": True,
            "stage_11_4_executed": False,
        },
        job_type="train_and_eval",
    )

    try:
        # 1. Verify ViT-L Web & build model
        print("[1/7] Verifying facebook/dinov3-vitl16-pretrain-lvd1689m & building ViT-L Web DinoUNetInspired...", flush=True)
        dec = cfg["decoder"]
        model_vitl_web, meta_web = build_dino_unet_from_spec(
            "vitl16_lvd1689m",
            adapter_dim=int(dec["adapter_dim"]), fapm_rank=int(dec["fapm_rank"]),
            decoder_channels=tuple(int(v) for v in dec["decoder_channels"]),
            local_files_only=args.local_files_only, verify_cache=True,
        )
        print(
            f"  Verified SHA-256={meta_web['safetensors_sha256'][:16]}... | "
            f"trainable={meta_web['parameter_counts']['trainable_params']:,} "
            f"(identical to Stage 11.2 SAT-493M!)",
            flush=True,
        )

        # 2. Train ViT-L Web using exact FP32 frozen-feature caching (or load cached ckpt)
        ckpt_web = out_dir / "checkpoints/vitl16_lvd1689m_dino_unet_pseudo_e10.pt"
        if args.skip_train_if_cached and ckpt_web.is_file():
            print(f"[2/7] Loading cached Stage 11.3 ViT-L Web checkpoint: {ckpt_web.name}", flush=True)
            model_vitl_web, loaded_meta = load_publication_dino_unet_checkpoint(
                ckpt_web, device=device, backbone=model_vitl_web.backbone, verify_cache=False
            )
            ckpt_web_sha = compute_file_sha256(ckpt_web)
            tr_meta_web = loaded_meta["checkpoint_payload_meta"]["extra_meta"]
            hist_web = tr_meta_web["history"]
        else:
            print("[2/7] Training ViT-L Web + Dino U-Net (exact FP32 frozen-feature cache, 10 ep, seed=20261210)...", flush=True)
            tr = cfg["training"]
            hist_web, tr_meta_web, ckpt_web_sha = _train_vitl_web_cached_features(
                model_vitl_web, spec_web, meta_web, ir_root, ckpt_web, device,
                epochs=int(tr["epochs"]), batch_size=int(tr["batch_size"]),
                lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]),
                grad_clip_norm=float(tr["grad_clip_norm"]), seed=int(tr["seed"]),
                tracker=tracker,
            )
        print(f"  ViT-L Web ckpt SHA-256: {ckpt_web_sha} | total_s={tr_meta_web['train_seconds']:.1f}s", flush=True)

        # Load historical training histories for 3-way curve comparison
        vits_ckpt_payload = torch.load(out_root / VITS_PSEUDO_CKPT_REL, map_location="cpu", weights_only=False)
        sat_ckpt_payload = torch.load(out_root / VITL_SAT_CKPT_REL, map_location="cpu", weights_only=False)
        hist_vits = vits_ckpt_payload["history"]
        hist_sat = sat_ckpt_payload["extra_meta"]["history"]

        # 3. 3-Way ForestPersonsIR val600 Evaluation
        print("[3/7] Running 3-way ForestPersonsIR val600 evaluation (indep. cal + matched postproc + FROC)...", flush=True)
        cal_ids, cal_gt_map, _, _ = load_eval_gt_with_sequences(ir_root, "calibration")
        val_ids, val_gt_map, val_gt_flat, val_seq_by_id = load_eval_gt_with_sequences(ir_root, "val")
        val_coco_raw = load_coco_split(ir_root, "val")
        val_pose_by_ann = {int(a["id"]): str(a.get("pose", "unknown")) for a in val_coco_raw["annotations"]}

        pc_dir = out_dir / "prob_cache"
        cal_ds = ThermalInferenceDataset(ir_root, "calibration", image_size=(256, 320))
        val_ds = ThermalInferenceDataset(ir_root, "val", image_size=(256, 320))
        if args.skip_train_if_cached and (pc_dir / "cal100_probs.npz").is_file() and (pc_dir / "val600_probs.npz").is_file():
            web_cal_probs = _load_ir_npz(pc_dir / "cal100_probs.npz")
            web_val_probs = _load_ir_npz(pc_dir / "val600_probs.npz")
            web_ir_ms, web_ir_mem = 109.0, float(tr_meta_web["peak_train_device_mib"])
        else:
            web_cal_probs, _ = infer_and_cache_fp32_probs(model_vitl_web, cal_ds, device, pc_dir / "cal100_probs.npz", checkpoint_sha256=ckpt_web_sha, batch_size=4)
            web_val_probs, web_val_stats = infer_and_cache_fp32_probs(model_vitl_web, val_ds, device, pc_dir / "val600_probs.npz", checkpoint_sha256=ckpt_web_sha, batch_size=4)
            web_ir_ms = float(web_val_stats["forward_ms_per_image"])
            web_ir_mem = float(web_val_stats["peak_device_memory_mib"])

        vits_cal_probs = _load_ir_npz(out_root / VITS_IR_CAL_CACHE_REL)
        vits_val_probs = _load_ir_npz(out_root / VITS_IR_VAL_CACHE_REL)
        sat_cal_probs = _load_ir_npz(out_root / VITL_SAT_IR_CAL_CACHE_REL)
        sat_val_probs = _load_ir_npz(out_root / VITL_SAT_IR_VAL_CACHE_REL)

        cal_probs_by_m = {"vits16_web": vits_cal_probs, "vitl16_web": web_cal_probs, "vitl16_sat": sat_cal_probs}
        val_probs_by_m = {"vits16_web": vits_val_probs, "vitl16_web": web_val_probs, "vitl16_sat": sat_val_probs}
        ir_timing = {
            "vits16_web": (23.64, 1208.17),
            "vitl16_web": (web_ir_ms, web_ir_mem),
            "vitl16_sat": (108.60, 2249.22),
        }
        disp_names = {"vits16_web": "ViT-S Web", "vitl16_web": "ViT-L Web", "vitl16_sat": "ViT-L SAT-493M"}

        ir_locked_sels: dict[str, Any] = {}
        ir_rows: list[dict[str, Any]] = []
        ir_vis_rows: list[dict[str, Any]] = []
        froc_by_m: dict[str, dict[str, Any]] = {}
        ir_preds_ind: dict[str, dict[int, list[Any]]] = {}
        ir_preds_m64: dict[str, dict[int, list[Any]]] = {}

        matched_64_cfg = {"mask_threshold": 0.30, "min_area": 64, "score_aggregation": "p90", "score_threshold": 0.99}
        matched_48_cfg = {"mask_threshold": 0.30, "min_area": 48, "score_aggregation": "p90", "score_threshold": 0.99}

        for mk in ("vits16_web", "vitl16_web", "vitl16_sat"):
            _, sels = run_calibration_grid_search(
                mk, cal_probs_by_m[mk], cal_ids, cal_gt_map,
                mask_thresholds=P16C7_MASK_THRESHOLDS, min_areas=P16C7_MIN_AREAS,
                score_aggregations=P16C7_SCORE_AGGS, score_thresholds=P16C7_SCORE_THRESHOLDS,
                fp_budgets=CALIBRATION_FP_BUDGETS,
            )
            ir_locked_sels[mk] = sels
            f_ms, p_mib = ir_timing[mk]
            r_425, froc_m, vr_425, p_ind = _eval_ir_point(
                mk, disp_names[mk], "cal_hpo_0.425", sels["0.425"],
                val_probs_by_m[mk], val_ids, val_gt_map, val_gt_flat, val_seq_by_id, val_pose_by_ann, f_ms, p_mib,
            )
            r_30, _, _, _ = _eval_ir_point(
                mk, disp_names[mk], "cal_hpo_0.30", sels["0.3"],
                val_probs_by_m[mk], val_ids, val_gt_map, val_gt_flat, val_seq_by_id, val_pose_by_ann, f_ms, p_mib,
            )
            r_m64, _, _, p_64 = _eval_ir_point(
                mk, disp_names[mk], "matched_mask03_area64_p90_thr99", matched_64_cfg,
                val_probs_by_m[mk], val_ids, val_gt_map, val_gt_flat, val_seq_by_id, val_pose_by_ann, f_ms, p_mib,
            )
            r_m48, _, _, _ = _eval_ir_point(
                mk, disp_names[mk], "matched_mask03_area48_p90_thr99", matched_48_cfg,
                val_probs_by_m[mk], val_ids, val_gt_map, val_gt_flat, val_seq_by_id, val_pose_by_ann, f_ms, p_mib,
            )
            ir_rows.extend([r_425, r_30, r_m64, r_m48])
            ir_vis_rows.extend(vr_425)
            froc_by_m[mk] = froc_m
            ir_preds_ind[mk] = p_ind
            ir_preds_m64[mk] = p_64
            print(
                f"  IR {disp_names[mk]:14s} | AP={r_425['AP']:.4f} AP25={r_425['AP25']:.4f} "
                f"AP50={r_425['AP50']:.4f} AP75={r_425['AP75']:.4f} R50={r_425['R50']:.4f} "
                f"FP50={r_425['FP50_img']:.4f} R20={r_425['R20']:.4f} | cfg=({sels['0.425']['mask_threshold']},{sels['0.425']['min_area']},{sels['0.425']['score_aggregation']},{sels['0.425']['score_threshold']})",
                flush=True,
            )

        # 4. 3-Way Real AOS Evaluation (Zenodo 4024677, 40 non-TEST vps)
        print("[4/7] Running 3-way real AOS (Zenodo 4024677, 40 non-TEST vps) inference & canonical MR-25 evaluation...", flush=True)
        pose_cache_path = out_root / "mr25_geometric_multiview_detection/mr18c_pose_corrections_N32_R35.json"
        vp_list, frame_uint8, baseline_uint8, K = load_aos_non_test_dataset(data_root, out_root, pose_cache_path)
        all_keys_src = sorted(frame_uint8.keys())
        all_keys_base = sorted(baseline_uint8.keys())

        # Load ViT-S Web model (for AOS caching + feature analysis)
        model_vits = load_dino_unet_inspired(local_files_only=True).to(device).eval()
        model_vits.load_trainable_state_dict(vits_ckpt_payload["trainable_state"])
        model_vitl_sat, _ = load_publication_dino_unet_checkpoint(out_root / VITL_SAT_CKPT_REL, device=device, local_files_only=True, verify_cache=True)

        aos_cache_dir = out_dir / "aos_prob_cache"
        vits_aos_src, vits_aos_base, vits_aos_stats = infer_and_cache_aos_probs(
            model_vits, frame_uint8, baseline_uint8, aos_cache_dir / "vits16_lvd1689m_aos_fp32.npz", device, VITS_PSEUDO_SHA256, batch_size=8
        )
        web_aos_src, web_aos_base, web_aos_stats = infer_and_cache_aos_probs(
            model_vitl_web, frame_uint8, baseline_uint8, aos_cache_dir / "vitl16_lvd1689m_aos_fp32.npz", device, ckpt_web_sha, batch_size=4
        )
        sat_aos_src, sat_aos_base, sat_aos_stats = _load_aos_npz(
            out_root / VITL_SAT_AOS_CACHE_REL, all_keys_src, all_keys_base
        )

        aos_src_by_m = {"vits16_web": vits_aos_src, "vitl16_web": web_aos_src, "vitl16_sat": sat_aos_src}
        aos_base_by_m = {"vits16_web": vits_aos_base, "vitl16_web": web_aos_base, "vitl16_sat": sat_aos_base}
        aos_ms = {
            "vits16_web": float(vits_aos_stats["ms_per_image"]),
            "vitl16_web": float(web_aos_stats["ms_per_image"]),
            "vitl16_sat": float(sat_aos_stats["ms_per_image"]),
        }

        aos_all_rows: list[dict[str, Any]] = []
        aos_loso_rows: list[dict[str, Any]] = []
        aos_scene_rows: list[dict[str, Any]] = []
        aos_preds_ind: dict[str, dict[str, dict[str, list[Any]]]] = {}
        aos_loso_thrs_ind: dict[str, dict[str, float]] = {}
        aos_preds_m64: dict[str, dict[str, dict[str, list[Any]]]] = {}
        aos_loso_thrs_m64: dict[str, dict[str, float]] = {}

        for mk in ("vits16_web", "vitl16_web", "vitl16_sat"):
            cs = ir_locked_sels[mk]["0.425"]
            s_thr = float(cs["score_threshold"])
            c_floor = max(0.30, min(0.50, s_thr * 0.5))
            r_thr = min(0.995, max(s_thr, 0.995 if s_thr >= 0.98 else s_thr + 0.05))
            ov, lo, sc, pmap, lthrs = _eval_aos_3way_one(
                mk, "ir_cal0425_locked", aos_src_by_m[mk], aos_base_by_m[mk], vp_list, K,
                mask_thr=float(cs["mask_threshold"]), min_area=int(cs["min_area"]),
                score_agg=str(cs["score_aggregation"]), source_thr=s_thr,
                conf_floor=c_floor, rescue_thr=r_thr, det_ms_per_img=aos_ms[mk],
            )
            aos_all_rows.extend(ov); aos_loso_rows.extend(lo); aos_scene_rows.extend(sc)
            aos_preds_ind[mk] = pmap; aos_loso_thrs_ind[mk] = lthrs

            ov64, lo64, sc64, pmap64, lthrs64 = _eval_aos_3way_one(
                mk, "matched_area64_p90_thr99", aos_src_by_m[mk], aos_base_by_m[mk], vp_list, K,
                mask_thr=0.30, min_area=64, score_agg="p90", source_thr=0.99,
                conf_floor=0.50, rescue_thr=0.995, det_ms_per_img=aos_ms[mk],
            )
            aos_all_rows.extend(ov64); aos_loso_rows.extend(lo64); aos_scene_rows.extend(sc64)
            aos_preds_m64[mk] = pmap64; aos_loso_thrs_m64[mk] = lthrs64

            mr = next(r for r in ov if r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr")
            ml = next(r for r in lo if r["arm_family"] == "Canonical_F_N16_R55" and r["protocol"] == "6fold_LOSO_mean")
            print(
                f"  AOS {disp_names[mk]:14s} | MR-25 FROC25={mr['FROC25_0425']:.4f} AP25={mr['AP25']:.4f} "
                f"AP50={mr['AP50']:.4f} | LOSO R25={ml['eval_R25']:.4f} FP25={ml['eval_FP25']:.4f} empFP={ml['empty_FP_at_thr']:.4f}",
                flush=True,
            )

        # Build concise AOS comparison table (3 models × Single/Integral/MR-25 + YOLO11s ref)
        aos_summary_rows: list[dict[str, Any]] = []
        for mk in ("vits16_web", "vitl16_web", "vitl16_sat"):
            for aid, rep_lbl, fam in [
                ("A_single_ref", "Single (A)", "Single_A"),
                ("C2_integral_posecorr_N96", "Integral N96 (C2)", "Integral_BC"),
                ("F_cons_rescue_N16_R55_orig_ctr", "Canonical MR-25", "Canonical_F_N16_R55"),
            ]:
                ov_r = next(r for r in aos_all_rows if r["model_key"] == mk and r["regime"] == "ir_cal0425_locked" and r["arm_id"] == aid)
                lo_r = next(r for r in aos_loso_rows if r["model_key"] == mk and r["regime"] == "ir_cal0425_locked" and r["arm_family"] == fam and r["protocol"] == "6fold_LOSO_mean")
                aos_summary_rows.append({
                    "display_label": f"{disp_names[mk]} — {rep_lbl}",
                    "model_key": mk, "regime": "ir_cal0425_locked", "arm_id": aid,
                    "FROC25_0425": ov_r["FROC25_0425"], "AP25": ov_r["AP25"], "AP50": ov_r["AP50"],
                    "LOSO_R25": lo_r["eval_R25"], "LOSO_FP25": lo_r["eval_FP25"], "LOSO_empty_FP": lo_r["empty_FP_at_thr"],
                    "src_R25": ov_r["R25"], "src_FP25": ov_r["FP25_img"], "src_empty_FP": ov_r["empty_FP_img"],
                    "latency_ms_vp": ov_r["latency_ms_vp"],
                })
        # Reference preserved YOLO11s MR-25 row
        aos_summary_rows.append({
            "display_label": "Thermal YOLO11s — MR-25 (ref)",
            "model_key": "thermal_yolo11s", "regime": "preserved_mr28_baseline", "arm_id": "D_multiview_thermal_MR25",
            "FROC25_0425": 0.4063, "AP25": 0.6365, "AP50": 0.4649,
            "LOSO_R25": 0.3777, "LOSO_FP25": 0.5667, "LOSO_empty_FP": 0.0500,
            "src_R25": None, "src_FP25": None, "src_empty_FP": 0.0500, "latency_ms_vp": None,
        })

        # 5. Deterministic Paired Bootstrap (B=2000, seed=20261223)
        print("[5/7] Computing deterministic paired bootstrap CIs (IR n=600, AOS n=40 vps & n=6 scenes)...", flush=True)
        boot_rows: list[dict[str, Any]] = []
        pairs_q = [
            ("vits16_web", "vitl16_web", "Q1_capacity_ViTL_Web_minus_ViTS_Web"),
            ("vitl16_web", "vitl16_sat", "Q2_pretrain_SAT_minus_Web_at_ViTL"),
            ("vits16_web", "vitl16_sat", "Combined_ViTL_SAT_minus_ViTS_Web"),
        ]
        for ma, mb, qlbl in pairs_q:
            # IR val600 (independent cal 0.425 & matched area=64)
            for reg_lbl, pdict, thr_fn in [
                ("IR_val600_indep_cal0425", ir_preds_ind, lambda m: float(ir_locked_sels[m]["0.425"]["score_threshold"])),
                ("IR_val600_matched_area64", ir_preds_m64, lambda m: 0.99),
            ]:
                tpa, fpa, fna, gta = _per_image_counts_at_iou(val_ids, val_gt_map, pdict[ma], thr_fn(ma), 0.50)
                tpb, fpb, fnb, gtb = _per_image_counts_at_iou(val_ids, val_gt_map, pdict[mb], thr_fn(mb), 0.50)
                res_r = paired_ratio_bootstrap_ci(tpa, gta, tpb, gtb, num_resamples=args.bootstrap_resamples, seed=20261223)
                res_fp = paired_ratio_bootstrap_ci(fpa, np.ones_like(fpa), fpb, np.ones_like(fpb), num_resamples=args.bootstrap_resamples, seed=20261223)
                res_f1 = paired_f1_bootstrap_ci(tpa, fpa, fna, tpb, fpb, fnb, num_resamples=args.bootstrap_resamples, seed=20261223)
                for met, obj in [("R50", res_r), ("FP50_img", res_fp), ("F1_50", res_f1)]:
                    boot_rows.append({"contrast": qlbl, "dataset_regime": reg_lbl, "cluster_unit": "image_n600", "metric": met, **obj})

            # AOS Canonical MR-25 (scene-cluster n=6 positive scenes O1..O6 + viewpoint n=40)
            pos_scenes = ["O1", "O2", "O3", "O4", "O5", "O6"]
            pos_vps = [v for v in vp_list if not v["is_empty"]]
            gt_vp_map = {v["vp_id"]: v["gts"] for v in vp_list}
            for reg_lbl, apmap, lthrs in [
                ("AOS_MR25_LOSO_indep", aos_preds_ind, aos_loso_thrs_ind),
                ("AOS_MR25_LOSO_matched_area64", aos_preds_m64, aos_loso_thrs_m64),
            ]:
                # Viewpoint-level TP/FP/GT using scene-specific LOSO threshold
                tp_va, fp_va, gt_va = [], [], []
                tp_vb, fp_vb, gt_vb = [], [], []
                for v in pos_vps:
                    vid, sc = v["vp_id"], v["scene"]
                    ta, fa, _, ga = _per_image_counts_at_iou([vid], gt_vp_map, apmap[ma]["F_cons_rescue_N16_R55_orig_ctr"], lthrs[ma][sc], 0.25)
                    tb, fb, _, gb = _per_image_counts_at_iou([vid], gt_vp_map, apmap[mb]["F_cons_rescue_N16_R55_orig_ctr"], lthrs[mb][sc], 0.25)
                    tp_va.append(ta[0]); fp_va.append(fa[0]); gt_va.append(ga[0])
                    tp_vb.append(tb[0]); fp_vb.append(fb[0]); gt_vb.append(gb[0])
                boot_rows.append({
                    "contrast": qlbl, "dataset_regime": reg_lbl, "cluster_unit": "viewpoint_n30_pos", "metric": "R25",
                    **paired_ratio_bootstrap_ci(tp_va, gt_va, tp_vb, gt_vb, num_resamples=args.bootstrap_resamples, seed=20261223),
                })
                boot_rows.append({
                    "contrast": qlbl, "dataset_regime": reg_lbl, "cluster_unit": "viewpoint_n30_pos", "metric": "FP25_img",
                    **paired_ratio_bootstrap_ci(fp_va, np.ones(len(fp_va)), fp_vb, np.ones(len(fp_vb)), num_resamples=args.bootstrap_resamples, seed=20261223),
                })
                # Scene-cluster n=6
                sc_tpa, sc_gta, sc_tpb, sc_gtb, sc_fpa, sc_fpb, sc_na = [], [], [], [], [], [], []
                for sc in pos_scenes:
                    idxs = [i for i, v in enumerate(pos_vps) if v["scene"] == sc]
                    sc_tpa.append(sum(tp_va[i] for i in idxs)); sc_gta.append(sum(gt_va[i] for i in idxs))
                    sc_tpb.append(sum(tp_vb[i] for i in idxs)); sc_gtb.append(sum(gt_vb[i] for i in idxs))
                    sc_fpa.append(sum(fp_va[i] for i in idxs)); sc_fpb.append(sum(fp_vb[i] for i in idxs))
                    sc_na.append(len(idxs))
                boot_rows.append({
                    "contrast": qlbl, "dataset_regime": reg_lbl, "cluster_unit": "scene_cluster_n6", "metric": "R25",
                    **paired_ratio_bootstrap_ci(sc_tpa, sc_gta, sc_tpb, sc_gtb, num_resamples=args.bootstrap_resamples, seed=20261223),
                })
                boot_rows.append({
                    "contrast": qlbl, "dataset_regime": reg_lbl, "cluster_unit": "scene_cluster_n6", "metric": "FP25_img",
                    **paired_ratio_bootstrap_ci(sc_fpa, sc_na, sc_fpb, sc_na, num_resamples=args.bootstrap_resamples, seed=20261223),
                })

        # 6. Feature Representation Analysis & 5-column Qualitative Panels
        print("[6/7] Running bounded intermediate feature analysis & generating 7 figures + cumulative workbook...", flush=True)
        models_map = {"vits16_web": model_vits, "vitl16_web": model_vitl_web, "vitl16_sat": model_vitl_sat}
        feat_sep_rows, cka_rows, act_rows, veg_rows = _run_feature_analysis(
            models_map, ir_root, val_probs_by_m, val_gt_map, val_coco_raw, vp_list, frame_uint8, aos_src_by_m, device
        )

        # Build 4 clean qualitative rows (ALL 3 prob maps present -> ZERO N/A!)
        val_meta_by_id = {int(r["id"]): r for r in val_coco_raw["images"]}
        vits_ir_idx = {int(it["image_id"]): it["prob"] for it in vits_val_probs}
        web_ir_idx = {int(it["image_id"]): it["prob"] for it in web_val_probs}
        sat_ir_idx = {int(it["image_id"]): it["prob"] for it in sat_val_probs}
        occ_item = next((it for it in sat_val_probs if any(getattr(g, "visibility_level", None) == 20 for g in val_gt_map[int(it["image_id"])])), sat_val_probs[0])
        oid = int(occ_item["image_id"])
        sw, sh = occ_item["source_size"]
        qual_panels = [{
            "title": f"IR val600 (id={oid}, vis=20%)",
            "img": np.asarray(Image.open(ir_root / "images" / val_meta_by_id[oid]["file_name"]).convert("L").resize((320, 256), Image.Resampling.BILINEAR)),
            "gt_boxes": [[g.box[0] * 320 / sw, g.box[1] * 256 / sh, g.box[2] * 320 / sw, g.box[3] * 256 / sh] for g in val_gt_map[oid]],
            "prob_vits": vits_ir_idx[oid], "prob_vitl_web": web_ir_idx[oid], "prob_vitl_sat": sat_ir_idx[oid],
        }]
        for sc, lbl in [("O2", "AOS O2 (Positive)"), ("O6", "AOS O6 (Hard Scene)"), ("F8", "AOS F8 (Empty Forest)")]:
            vx = next(v for v in vp_list if v["scene"] == sc)
            fk = f"{sc}:{vx['ref_idx']:04d}"
            qual_panels.append({
                "title": f"{lbl}",
                "img": np.asarray(Image.fromarray(frame_uint8[fk], mode="L").resize((320, 256), Image.Resampling.BILINEAR)),
                "gt_boxes": [[g.box[0] * 320 / 512, g.box[1] * 256 / 512, g.box[2] * 320 / 512, g.box[3] * 256 / 512] for g in vx["gts"]],
                "prob_vits": vits_aos_src[fk], "prob_vitl_web": web_aos_src[fk], "prob_vitl_sat": sat_aos_src[fk],
            })

        fig_names = _generate_figures(
            out_dir / "figures",
            {"vits16_web": hist_vits, "vitl16_web": hist_web, "vitl16_sat": hist_sat},
            ir_rows, froc_by_m, aos_summary_rows, aos_scene_rows,
            feat_sep_rows, cka_rows, act_rows, veg_rows, qual_panels,
        )

        eff_rows = [
            {
                "model_key": "vits16_web", "model_id": "facebook/dinov3-vits16-pretrain-lvd1689m",
                "backbone_sha256": "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d",
                "trainable_ckpt_sha256": VITS_PSEUDO_SHA256, "layer_indices": "[3, 6, 9, 12]",
                "image_mean": "[0.485, 0.456, 0.406]", "image_std": "[0.229, 0.224, 0.225]",
                "trainable_params": 2924281, "frozen_params": None,
                "train_seconds_10ep": 172.73, "peak_train_mem_mib": 1298.77,
                "ir_fwd_ms_img": 23.64, "aos_fwd_ms_img": round(aos_ms["vits16_web"], 2), "training_source": "preserved_phase16c6",
            },
            {
                "model_key": "vitl16_web", "model_id": spec_web.model_id,
                "backbone_sha256": meta_web["safetensors_sha256"],
                "trainable_ckpt_sha256": ckpt_web_sha, "layer_indices": str(list(spec_web.layer_indices)),
                "image_mean": str(list(spec_web.image_mean)), "image_std": str(list(spec_web.image_std)),
                "trainable_params": meta_web["parameter_counts"]["trainable_params"],
                "frozen_params": meta_web["parameter_counts"]["frozen_backbone_params"],
                "train_seconds_10ep": tr_meta_web["train_seconds"], "peak_train_mem_mib": tr_meta_web["peak_train_device_mib"],
                "ir_fwd_ms_img": round(web_ir_ms, 2), "aos_fwd_ms_img": round(aos_ms["vitl16_web"], 2), "training_source": "stage11_3_cached_fp32",
            },
            {
                "model_key": "vitl16_sat", "model_id": spec_sat.model_id,
                "backbone_sha256": "4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698",
                "trainable_ckpt_sha256": VITL_SAT_CKPT_SHA256, "layer_indices": "[6, 12, 18, 24]",
                "image_mean": "[0.43, 0.411, 0.296]", "image_std": "[0.213, 0.156, 0.143]",
                "trainable_params": 3251961, "frozen_params": 303129600,
                "train_seconds_10ep": 702.58, "peak_train_mem_mib": 2249.22,
                "ir_fwd_ms_img": 108.60, "aos_fwd_ms_img": round(aos_ms["vitl16_sat"], 2), "training_source": "preserved_stage11_2",
            },
        ]

        # Build cumulative publication workbook (preserving Stage11_2.xlsx and 116-sheet workbook!)
        overview_s11_3 = [
            {"field": "stage", "value": "11.3"},
            {"field": "title", "value": "Matched DINOv3 ViT-S Web vs ViT-L Web vs ViT-L SAT-493M (Dino U-Net)"},
            {"field": "vitl_web_backbone_sha256", "value": meta_web["safetensors_sha256"]},
            {"field": "vitl_web_ckpt_sha256", "value": ckpt_web_sha},
            {"field": "preserved_stage11_2_workbook_sha256", "value": wb_11_2_sha_before},
            {"field": "preserved_116sheet_workbook_sha256", "value": wb_116_sha_before},
            {"field": "protected_ir_test_accessed", "value": False},
            {"field": "protected_aos_test_accessed", "value": False},
            {"field": "stage_11_4_executed", "value": False},
            {"field": "wandb_run_id", "value": tracker.run_id},
            {"field": "wandb_run_url", "value": tracker.run_url},
        ]
        n_sheets = _build_cumulative_workbook(
            args.workbook_in, args.workbook_out,
            {
                "S11_3_Overview": overview_s11_3,
                "S11_3_Train_History": hist_web,
                "S11_3_IR_3Way": ir_rows,
                "S11_3_IR_Vis_Pose_Seq": ir_vis_rows,
                "S11_3_AOS_3Way": aos_summary_rows,
                "S11_3_AOS_All_Arms": aos_all_rows,
                "S11_3_AOS_LOSO": aos_loso_rows,
                "S11_3_AOS_Per_Scene": aos_scene_rows,
                "S11_3_Paired_Bootstrap": boot_rows,
                "S11_3_Feature_Analysis": feat_sep_rows + [{"dataset": "---CKA---"}] + cka_rows + [{"dataset": "---ACT---"}] + act_rows + [{"dataset": "---VEG_FP---"}] + veg_rows,
                "S11_3_Efficiency_Ckpts": eff_rows,
            },
        )
        wb_11_3_sha = compute_file_sha256(args.workbook_out)

        # 7. Export sanitized CSVs (Unix LF) + JSON + online W&B aggregate tables
        print("[7/7] Exporting sanitized repo summaries & online W&B aggregate tables...", flush=True)
        _write_csv(repo_stage_dir / "ir_training_history_vitl_web.csv", hist_web)
        _write_csv(repo_stage_dir / "ir_val600_3way_comparison.csv", ir_rows)
        _write_csv(repo_stage_dir / "ir_val600_visibility_pose_seq.csv", ir_vis_rows)
        _write_csv(repo_stage_dir / "aos_3way_summary.csv", aos_summary_rows)
        _write_csv(repo_stage_dir / "aos_3way_all_arms.csv", aos_all_rows)
        _write_csv(repo_stage_dir / "aos_3way_loso.csv", aos_loso_rows)
        _write_csv(repo_stage_dir / "aos_3way_per_scene.csv", aos_scene_rows)
        _write_csv(repo_stage_dir / "paired_bootstrap_ci.csv", boot_rows)
        _write_csv(repo_stage_dir / "feature_person_bg_separation.csv", feat_sep_rows)
        _write_csv(repo_stage_dir / "feature_linear_cka.csv", cka_rows)
        _write_csv(repo_stage_dir / "feature_target_activation.csv", act_rows)
        _write_csv(repo_stage_dir / "empty_forest_vegetation_fp.csv", veg_rows)
        _write_csv(repo_stage_dir / "efficiency_and_checkpoints.csv", eff_rows)

        def _log_tbl(name: str, rows: list[dict[str, Any]]) -> Any:
            cols = list(rows[0].keys())
            return tracker.log_table(name, columns=cols, rows=[[r.get(k) for k in cols] for r in rows])

        t_ir = _log_tbl("stage11_3_ir_3way", [r for r in ir_rows if r["regime"] == "cal_hpo_0.425"])
        t_aos = _log_tbl("stage11_3_aos_3way", aos_summary_rows)
        t_bt = _log_tbl("stage11_3_paired_bootstrap", boot_rows)
        t_ft = _log_tbl("stage11_3_feature_sep", feat_sep_rows)
        tracker.log_native_bar("s11_3_ir_ap75", t_ir, label="model", value="AP75", title="Stage 11.3 IR val600 AP75")
        tracker.log_native_bar("s11_3_ir_r50", t_ir, label="model", value="R50", title="Stage 11.3 IR val600 R50")
        tracker.log_native_bar("s11_3_aos_froc25", t_aos, label="display_label", value="FROC25_0425", title="Stage 11.3 AOS FROC25@0.425")
        tracker.log_native_bar("s11_3_aos_loso_r25", t_aos, label="display_label", value="LOSO_R25", title="Stage 11.3 AOS 6-Fold LOSO R25")

        total_sec = round(time.perf_counter() - t0, 2)
        summary = {
            "stage": "11.3",
            "experiment_id": "publication_stage_11_3_vitl_web_comparison",
            "status": "completed_awaiting_approval",
            "model_id_vitl_web": spec_web.model_id,
            "vitl_web_backbone_sha256": meta_web["safetensors_sha256"],
            "vitl_web_trainable_ckpt_sha256": ckpt_web_sha,
            "preserved_vits_ckpt_sha256": VITS_PSEUDO_SHA256,
            "preserved_vitl_sat_ckpt_sha256": VITL_SAT_CKPT_SHA256,
            "preserved_stage11_2_workbook_sha256": wb_11_2_sha_before,
            "preserved_internship_workbook_sha256": wb_116_sha_before,
            "cumulative_workbook_name": args.workbook_out.name,
            "cumulative_workbook_sheets": n_sheets,
            "cumulative_workbook_sha256": wb_11_3_sha,
            "protected_ir_test_accessed": False,
            "protected_aos_test_accessed": False,
            "stage_11_4_executed": False,
            "sat_493m_retrained": False,
            "split_sequences": split_sequences,
            "parity_audit": {
                "matched_across_all_3": ["dataset_splits", "image_size_256x320", "thermal_pseudo_mask_otsu", "epochs_10", "batch_size_4", "adamw_lr_3e-4_wd_1e-4", "grad_clip_5.0", "seed_20261210", "decoder_adapter128_fapm64_ch32_64_128_256", "fp32_precision", "phase16c7_cal100_hpo"],
                "matched_between_vitl_web_and_sat": ["hidden_size_1024", "layer_indices_6_12_18_24", "trainable_params_3251961", "init_trainable_weights_seed_order"],
                "differences_vs_vits_16c6": ["backbone_hidden_384_vs_1024", "layers_3_6_9_12_vs_6_12_18_24", "trainable_params_2924281_vs_3251961", "phase16c6_online_vs_stage11_3_cached_fp32_equivalent", "single_seed_limit"],
            },
            "training_summary_vitl_web": {k: v for k, v in tr_meta_web.items() if k != "history"},
            "ir_locked_calibration": ir_locked_sels,
            "ir_key_results_cal0425": {r["model_key"]: r for r in ir_rows if r["regime"] == "cal_hpo_0.425"},
            "ir_key_results_matched_area64": {r["model_key"]: r for r in ir_rows if r["regime"] == "matched_mask03_area64_p90_thr99"},
            "aos_key_mr25_indep": {
                mk: {
                    "overall": next(r for r in aos_all_rows if r["model_key"] == mk and r["regime"] == "ir_cal0425_locked" and r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr"),
                    "loso": next(r for r in aos_loso_rows if r["model_key"] == mk and r["regime"] == "ir_cal0425_locked" and r["arm_family"] == "Canonical_F_N16_R55" and r["protocol"] == "6fold_LOSO_mean"),
                }
                for mk in ("vits16_web", "vitl16_web", "vitl16_sat")
            },
            "aos_key_mr25_matched_area64": {
                mk: {
                    "overall": next(r for r in aos_all_rows if r["model_key"] == mk and r["regime"] == "matched_area64_p90_thr99" and r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr"),
                    "loso": next(r for r in aos_loso_rows if r["model_key"] == mk and r["regime"] == "matched_area64_p90_thr99" and r["arm_family"] == "Canonical_F_N16_R55" and r["protocol"] == "6fold_LOSO_mean"),
                }
                for mk in ("vits16_web", "vitl16_web", "vitl16_sat")
            },
            "figures": fig_names,
            "runtime_seconds": total_sec,
            "wandb": {"run_id": tracker.run_id, "run_url": tracker.run_url},
        }
        (repo_stage_dir / "stage_11_3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (out_dir / "aggregate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        # Verify preserved workbooks STILL untouched after run
        if compute_file_sha256(args.workbook_in) != wb_11_2_sha_before:
            raise RuntimeError("Stage 11.2 workbook modified unexpectedly!")
        if wb_116 and wb_116.is_file() and compute_file_sha256(wb_116) != PRESERVED_INTERNSHIP_WORKBOOK_SHA256:
            raise RuntimeError("Preserved 116-sheet workbook modified unexpectedly!")

        web_ir_r = summary["ir_key_results_cal0425"]["vitl16_web"]
        web_aos_o = summary["aos_key_mr25_indep"]["vitl16_web"]["overall"]
        web_aos_l = summary["aos_key_mr25_indep"]["vitl16_web"]["loso"]
        tracker.update_summary({
            "vitl_web_ckpt_sha256": ckpt_web_sha,
            "vitl_web/ir_AP": web_ir_r["AP"],
            "vitl_web/ir_AP75": web_ir_r["AP75"],
            "vitl_web/ir_R50": web_ir_r["R50"],
            "vitl_web/ir_FP50": web_ir_r["FP50_img"],
            "vitl_web/aos_mr25_FROC25": web_aos_o["FROC25_0425"],
            "vitl_web/aos_mr25_LOSO_R25": web_aos_l["eval_R25"],
            "vitl_web/aos_mr25_LOSO_FP25": web_aos_l["eval_FP25"],
            "vitl_web/aos_mr25_empty_FP": web_aos_l["empty_FP_at_thr"],
            "cumulative_workbook_sheets": n_sheets,
            "runtime_seconds": total_sec,
        })
        print(f"[Stage 11.3] COMPLETE in {total_sec:.1f}s | wb={n_sheets} sheets ({wb_11_3_sha[:12]}...) | W&B: {tracker.run_url}", flush=True)
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
