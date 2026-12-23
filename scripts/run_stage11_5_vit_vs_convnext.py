#!/usr/bin/env python3
"""Stage 11.5: Matched DINOv3 ViT-S/16 Web vs. ConvNeXt-Tiny Web (Dino U-Net).

Strictly controlled LVD-1689M Web-pretrained architectural comparison:
  - Arm A (Control): facebook/dinov3-vits16-pretrain-lvd1689m + DinoUNetInspired (reuses
    verified Phase 16C.6/16C.7 checkpoint & FP32 caches; verifies exact numeric parity)
  - Arm B: facebook/dinov3-convnext-tiny-pretrain-lvd1689m + DinoUNetConvNeXtInspired
    (hierarchical stages stride 4/8/16/32, channels 96/192/384/768 -> 128 adapter_dim,
    exact same SpatialPriorPyramid, CAF, FAPM, U-Net decoder, losses, seed, & schedule)

Protected splits (ForestPersonsIR test1376 and AOS TEST F0-F7/F9/F11) remain strictly locked.
All heavy/optional dependencies (openpyxl, matplotlib, transformers) are lazy-imported so
``--help`` runs cleanly in lightweight CPU CI environments.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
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

PRESERVED_WB_116_SHA256 = "0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b"
PRESERVED_WB_112_SHA256 = "8d1543c83a0ed57b9d3ecc851d80974bb4aa51d32d17bca9eb2cd5554d1d8991"
PRESERVED_WB_113_SHA256 = "e1de0e686121360f379138b76e6d2f200afb0b1cd56bbe84ebb5e631d697bc16"
PRESERVED_WB_114_SHA256 = "a23421c9b9ec400562a69e97158288938855b50695cfa1f8d4b9334bb3479a9c"

EXPECTED_VITS_WEB_SHA256 = "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d"
EXPECTED_CONVNEXT_SHA256 = "bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2"


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/publication/stage_11_5_convnext_tiny_dino_unet.json")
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
        for k in r.keys():
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def _sync_device(device: Any) -> None:
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _peak_device_mib(device: Any) -> float:
    import torch
    try:
        if device.type == "cuda":
            return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        if device.type == "mps":
            return round(float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def _reset_peak(device: Any) -> None:
    import torch
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _save_ir_npz(cpath: Path, records: list[dict[str, Any]], ckpt_sha: str) -> float:
    cpath.parent.mkdir(parents=True, exist_ok=True)
    probs = np.stack([r["prob"].astype(np.float32, copy=False) for r in records], axis=0)
    np.savez(
        cpath,
        probs=probs,
        image_ids=np.asarray([int(r["image_id"]) for r in records], dtype=np.int64),
        source_widths=np.asarray([int(r["source_size"][0]) for r in records], dtype=np.int32),
        source_heights=np.asarray([int(r["source_size"][1]) for r in records], dtype=np.int32),
        file_names=np.asarray([str(r["file_name"]) for r in records]),
        checkpoint_sha256=np.asarray(ckpt_sha),
    )
    return round(cpath.stat().st_size / (1024.0 * 1024.0), 2)


def _load_ir_arrays(ir_root: Path, split: str, mask_mode: str, *, seed: int) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    ds = ThermalMaskDataset(ir_root, split, mask_mode=mask_mode, training=False, seed=seed)
    n = len(ds)
    imgs = np.empty((n, 3, 256, 320), dtype=np.float32)
    masks = np.empty((n, 1, 256, 320), dtype=np.float32)
    metas: list[dict[str, Any]] = []
    for i in range(n):
        it = ds[i]
        imgs[i] = it["image"].numpy()
        masks[i] = it["mask"].numpy()
        metas.append({
            "image_id": int(it["image_id"]),
            "file_name": str(it["file_name"]),
            "source_size": (int(it["source_width"]), int(it["source_height"])),
        })
    return imgs, masks, metas


def _extract_convnext_stages_to_mms(
    model: Any,
    imgs_np: np.ndarray,
    mm_dir: Path,
    prefix: str,
    device: Any,
    *,
    batch_size: int = 8,
    label: str = "",
) -> tuple[list[np.memmap], float]:
    import torch
    n = len(imgs_np)
    shapes = [(n, 96, 64, 80), (n, 192, 32, 40), (n, 384, 16, 20), (n, 768, 8, 10)]
    mms = [np.memmap(mm_dir / f"{prefix}_s{s}.dat", dtype=np.float32, mode="w+", shape=sh) for s, sh in enumerate(shapes, 1)]
    model.to(device).eval()
    _sync_device(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i0 in range(0, n, batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            grids = model.extract_semantic_grids(xb)
            for mm, g in zip(mms, grids):
                mm[i0 : i0 + len(xb)] = g.cpu().numpy().astype(np.float32, copy=False)
    _sync_device(device)
    dt = time.perf_counter() - t0
    for mm in mms:
        mm.flush()
    if label:
        print(f"    [feat] {label}: {n} imgs in {dt:.1f}s ({(dt / max(1, n)) * 1000:.1f} ms/img)", flush=True)
    return mms, dt


def _train_convnext_on_cached(
    model: Any,
    tr_imgs_o: np.ndarray,
    tr_masks_o: np.ndarray,
    tr_imgs_f: np.ndarray,
    tr_masks_f: np.ndarray,
    mms_o: list[np.memmap],
    mms_f: list[np.memmap],
    ca_imgs: np.ndarray,
    ca_masks: np.ndarray,
    mms_c: list[np.memmap],
    device: Any,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    tracker: ExperimentTracker | None = None,
) -> tuple[list[dict[str, Any]], float, float]:
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    criterion = BinarySegmentationLoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    model.to(device)
    _reset_peak(device)

    # Exact online-vs-cached numerical parity check on 2 images
    model.eval()
    with torch.inference_mode():
        xb = torch.from_numpy(ca_imgs[:2]).to(device=device, dtype=torch.float32)
        gb = [torch.from_numpy(np.array(mm[:2], copy=True)).to(device=device, dtype=torch.float32) for mm in mms_c]
        y_on = model(xb)
        y_ca = model.forward_from_semantic_grids(xb, gb)
        eq_diff = float((y_on - y_ca).abs().max().item())
    if eq_diff > 1e-5:
        raise RuntimeError(f"ConvNeXt cached vs online mismatch: max_abs_diff={eq_diff:.3e}")

    n_tr = len(tr_imgs_o)
    rng = np.random.default_rng(seed)
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = rng.permutation(n_tr)
        flips = rng.random(n_tr) < 0.5
        loss_sum = 0.0
        steps = 0
        for i0 in range(0, n_tr, batch_size):
            idxs = order[i0 : i0 + batch_size]
            fl = flips[i0 : i0 + batch_size]
            xb_np = np.empty((len(idxs), 3, 256, 320), dtype=np.float32)
            yb_np = np.empty((len(idxs), 1, 256, 320), dtype=np.float32)
            gb_np = [np.empty((len(idxs), mm.shape[1], mm.shape[2], mm.shape[3]), dtype=np.float32) for mm in mms_o]
            for j, (idx, is_f) in enumerate(zip(idxs, fl)):
                xb_np[j] = tr_imgs_f[idx] if is_f else tr_imgs_o[idx]
                yb_np[j] = tr_masks_f[idx] if is_f else tr_masks_o[idx]
                src = mms_f if is_f else mms_o
                for s in range(4):
                    gb_np[s][j] = src[s][idx]
            xb = torch.from_numpy(xb_np).to(device=device, dtype=torch.float32)
            yb = torch.from_numpy(yb_np).to(device=device, dtype=torch.float32)
            gb = [torch.from_numpy(arr).to(device=device, dtype=torch.float32) for arr in gb_np]
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_from_semantic_grids(xb, gb)
            loss_dict = criterion(logits, yb)
            loss = loss_dict["loss"] if isinstance(loss_dict, dict) else loss_dict
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            loss_sum += float(loss.detach().cpu().item())
            steps += 1

        # Evaluate calibration pseudo-mask Dice/IoU/loss
        model.eval()
        c_loss, c_inter, c_pred, c_tgt, c_steps = 0.0, 0.0, 0.0, 0.0, 0
        with torch.inference_mode():
            for i0 in range(0, len(ca_imgs), 8):
                xb = torch.from_numpy(ca_imgs[i0 : i0 + 8]).to(device=device, dtype=torch.float32)
                yb = torch.from_numpy(ca_masks[i0 : i0 + 8]).to(device=device, dtype=torch.float32)
                gb = [torch.from_numpy(np.array(mm[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32) for mm in mms_c]
                logits = model.forward_from_semantic_grids(xb, gb)
                cld = criterion(logits, yb)
                c_loss += float((cld["loss"] if isinstance(cld, dict) else cld).cpu().item())
                pr = (torch.sigmoid(logits) >= 0.5).float()
                c_inter += float((pr * yb).sum().cpu().item())
                c_pred += float(pr.sum().cpu().item())
                c_tgt += float(yb.sum().cpu().item())
                c_steps += 1
        dice = (2.0 * c_inter + 1e-6) / (c_pred + c_tgt + 1e-6)
        iou = (c_inter + 1e-6) / (c_pred + c_tgt - c_inter + 1e-6)
        row = {
            "model_key": "convnext_tiny_web",
            "epoch": ep,
            "train_loss": round(loss_sum / max(1, steps), 6),
            "cal_pseudo_loss": round(c_loss / max(1, c_steps), 6),
            "cal_pseudo_dice": round(dice, 6),
            "cal_pseudo_iou": round(iou, 6),
            "epoch_seconds": round(time.perf_counter() - t_ep, 2),
        }
        history.append(row)
        print(
            f"    [train ep {ep:2d}/{epochs}] loss={row['train_loss']:.4f} "
            f"cal_loss={row['cal_pseudo_loss']:.4f} cal_dice={row['cal_pseudo_dice']:.4f} "
            f"cal_iou={row['cal_pseudo_iou']:.4f} ({row['epoch_seconds']:.1f}s)",
            flush=True,
        )
        if tracker is not None:
            tracker.log({
                "train/loss": row["train_loss"],
                "cal/pseudo_loss": row["cal_pseudo_loss"],
                "cal/pseudo_dice": row["cal_pseudo_dice"],
                "cal/pseudo_iou": row["cal_pseudo_iou"],
            }, step=ep)

    _sync_device(device)
    elapsed = time.perf_counter() - t_start
    print(f"    [train done] ConvNeXt-Tiny 10 ep in {elapsed:.1f}s | eq_max_abs_diff={eq_diff:.2e}", flush=True)
    return history, elapsed, eq_diff


def _infer_probs_convnext_cached(
    model: Any,
    imgs_np: np.ndarray,
    mms: list[np.memmap],
    metas: list[dict[str, Any]],
    device: Any,
    *,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    import torch
    model.to(device).eval()
    out: list[dict[str, Any]] = []
    with torch.inference_mode():
        for i0 in range(0, len(imgs_np), batch_size):
            xb = torch.from_numpy(imgs_np[i0 : i0 + batch_size]).to(device=device, dtype=torch.float32)
            gb = [torch.from_numpy(np.array(mm[i0 : i0 + len(xb)], copy=True)).to(device=device, dtype=torch.float32) for mm in mms]
            probs = torch.sigmoid(model.forward_from_semantic_grids(xb, gb)).squeeze(1).cpu().numpy().astype(np.float32)
            for j, p_arr in enumerate(probs):
                m = metas[i0 + j]
                out.append({"image_id": m["image_id"], "source_size": m["source_size"], "file_name": m["file_name"], "prob": p_arr})
    return out


def _benchmark_forward_latency(model: Any, device: Any, *, batch_size: int = 1, warmup: int = 5, iters: int = 25) -> dict[str, float]:
    import torch
    model.to(device).eval()
    x = torch.rand(batch_size, 3, 256, 320, device=device, dtype=torch.float32)
    _reset_peak(device)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        _sync_device(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        _sync_device(device)
    dt = time.perf_counter() - t0
    return {
        "ms_per_img": round((dt / (iters * batch_size)) * 1000.0, 2),
        "fps": round((iters * batch_size) / max(1e-9, dt), 2),
        "peak_device_mib": _peak_device_mib(device),
    }


def _eval_ir_full(
    model_key: str,
    display: str,
    regime: str,
    sel_cfg: dict[str, Any],
    val_probs: list[dict[str, Any]],
    val_ids: list[int],
    val_gt_map: dict[int, list[Any]],
    val_gt_flat: list[Any],
    val_seq_by_id: dict[int, str],
    val_pose_by_ann: dict[int, str],
    size_edges: tuple[float, float, float],
    trainable_params: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[int, list[Any]], dict[str, Any]]:
    from forestpersons.evaluation import _match_predictions_at_iou
    mthr = float(sel_cfg["mask_threshold"])
    min_area = int(sel_cfg["min_area"])
    agg = str(sel_cfg["score_aggregation"])
    sthr = float(sel_cfg["score_threshold"])

    t0 = time.perf_counter()
    comp_rec = extract_component_records(val_probs, mthr)
    preds_by_img = records_to_predictions(comp_rec, min_area=min_area, score_aggregation=agg)
    pp_ms = ((time.perf_counter() - t0) / max(1, len(val_ids))) * 1000.0
    preds_flat = [p for iid in val_ids for p in preds_by_img.get(iid, [])]
    sel_flat = [p for p in preds_flat if p.confidence >= sthr]

    custom = evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, sthr, 0.5)
    sar = evaluate_sar_detection_suite(
        val_gt_flat, preds_flat, image_ids=val_ids,
        confidence_threshold=sthr, fp_budgets=(0.15, 0.25, 0.30, 0.35, 0.425),
    )
    froc25 = sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    froc50 = sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]
    s25 = sar["operating_by_iou"]["iou25"]
    s50 = sar["operating_by_iou"]["iou50"]
    s75 = sar["operating_by_iou"]["iou75"]

    # Build exact dense FROC curves (IoU 0.25 & 0.50) for visualization
    def _froc_curve_pts(iou_t: float) -> list[dict[str, float]]:
        recs_all = []
        for iid in val_ids:
            ig = val_gt_map.get(iid, [])
            ip = sorted(preds_by_img.get(iid, []), key=lambda x: x.confidence, reverse=True)
            for p, g, _ in _match_predictions_at_iou(ig, ip, iou_t):
                recs_all.append((float(p.confidence), 1 if g is not None else 0))
        recs_all.sort(key=lambda t: t[0], reverse=True)
        tp_c, fp_c = 0, 0
        pts = [{"fp_per_image": 0.0, "recall": 0.0}]
        n_im = max(1, len(val_ids)); n_gt = max(1, len(val_gt_flat))
        for _, is_tp in recs_all:
            if is_tp:
                tp_c += 1
            else:
                fp_c += 1
            fpi = fp_c / n_im
            pts.append({"fp_per_image": fpi, "recall": tp_c / n_gt})
            if fpi > 1.25:
                break
        return pts

    # Candidate coverage (unthresholded component pool)
    cov25_hit, cov50_hit, gt_tot = 0, 0, len(val_gt_flat)
    for iid in val_ids:
        ig = val_gt_map.get(iid, [])
        ip = sorted(preds_by_img.get(iid, []), key=lambda x: x.confidence, reverse=True)
        cov25_hit += sum(1 for _, g, _ in _match_predictions_at_iou(ig, ip, 0.25) if g is not None)
        cov50_hit += sum(1 for _, g, _ in _match_predictions_at_iou(ig, ip, 0.50) if g is not None)

    vis_raw = custom["by_visibility"]
    def _vr(k: str) -> float:
        entry = vis_raw.get(k) or vis_raw.get(f"{k}%") or {}
        return float(entry.get("recall", 0.0))
    row = {
        "model_key": model_key, "display": display, "regime": regime,
        "trainable_params": trainable_params,
        "mask_thr": mthr, "min_area": min_area, "score_agg": agg, "score_thr": sthr,
        "AP": round(float(sar["coco_standard"]["AP"]), 4), "AP25": round(float(sar["ap_by_iou"]["AP25"]), 4),
        "AP50": round(float(sar["coco_standard"]["AP50"]), 4), "AP75": round(float(sar["coco_standard"]["AP75"]), 4),
        "AR100": round(float(sar["coco_standard"]["AR@100"]), 4),
        "R25": round(float(s25["recall"]), 4), "R50": round(float(s50["recall"]), 4), "R75": round(float(s75["recall"]), 4),
        "P50": round(float(s50["precision"]), 4), "F1_50": round(float(s50["f1"]), 4),
        "FP25_img": round(float(s25["fp_per_image"]), 4),
        "FP50_img": round(float(s50["fp_per_image"]), 4),
        "R20": round(_vr("20"), 4), "R40": round(_vr("40"), 4),
        "R70": round(_vr("70"), 4), "R100": round(_vr("100"), 4),
        "FROC25_015": round(float(froc25["0.15"]), 4),
        "FROC25_025": round(float(froc25["0.25"]), 4),
        "FROC25_030": round(float(froc25["0.3"]), 4),
        "FROC25_0425": round(float(froc25["0.425"]), 4),
        "FROC50_015": round(float(froc50["0.15"]), 4),
        "FROC50_025": round(float(froc50["0.25"]), 4),
        "FROC50_030": round(float(froc50["0.3"]), 4),
        "FROC50_0425": round(float(froc50["0.425"]), 4),
        "cand_cov25": round(cov25_hit / max(1, gt_tot), 4),
        "cand_cov50": round(cov50_hit / max(1, gt_tot), 4),
        "ctr_err50_px": round(float(s50["center_error_px_mean"] or 0.0), 2),
        "area_ratio50": round(float(s50["pred_to_gt_area_ratio_mean"] or 0.0), 3),
        "pp_ms_per_img": round(pp_ms, 2),
    }

    # Detailed breakdowns: visibility, pose, sequence
    break_rows: list[dict[str, Any]] = []
    for vk in ("20", "40", "70", "100"):
        break_rows.append({"model_key": model_key, "regime": regime, "group_type": "visibility", "group_value": f"{vk}%", "n_gt": sum(1 for g in val_gt_flat if str(g.visibility_level).rstrip("%") == vk), "R50": round(_vr(vk), 4), "R25": ""})

    # Per-GT matched lookup at IoU 0.25 and 0.50 (operating threshold)
    gt_hit25: dict[int, bool] = {}
    gt_hit50: dict[int, bool] = {}
    for iid in val_ids:
        ig = val_gt_map.get(iid, [])
        ip = sorted([p for p in preds_by_img.get(iid, []) if p.confidence >= sthr], key=lambda x: x.confidence, reverse=True)
        for p, g, _ in _match_predictions_at_iou(ig, ip, 0.25):
            if g is not None:
                gt_hit25[int(g.annotation_id)] = True
        for p, g, _ in _match_predictions_at_iou(ig, ip, 0.50):
            if g is not None:
                gt_hit50[int(g.annotation_id)] = True

    pose_buckets: dict[str, list[Any]] = defaultdict(list)
    seq_buckets: dict[str, list[Any]] = defaultdict(list)
    for g in val_gt_flat:
        pose_buckets[val_pose_by_ann.get(int(g.annotation_id), "unknown")].append(g)
        seq_buckets[val_seq_by_id.get(int(g.image_id), "unknown")].append(g)

    for grp_t, buckets in (("pose", pose_buckets), ("sequence", seq_buckets)):
        for k in sorted(buckets.keys()):
            gs = buckets[k]
            r25 = sum(1 for g in gs if gt_hit25.get(int(g.annotation_id), False)) / max(1, len(gs))
            r50 = sum(1 for g in gs if gt_hit50.get(int(g.annotation_id), False)) / max(1, len(gs))
            break_rows.append({"model_key": model_key, "regime": regime, "group_type": grp_t, "group_value": k, "n_gt": len(gs), "R50": round(r50, 4), "R25": round(r25, 4)})

    # Small-target / box-area quartile breakdown (Q1 smallest .. Q4 largest)
    q1, q2, q3 = size_edges
    size_rows: list[dict[str, Any]] = []
    q_labels = [("Q1_smallest", lambda a: a <= q1), ("Q2_small_med", lambda a: q1 < a <= q2), ("Q3_med_large", lambda a: q2 < a <= q3), ("Q4_largest", lambda a: a > q3)]
    for ql, pred in q_labels:
        gs = [g for g in val_gt_flat if pred(max(1.0, (g.box[2] - g.box[0]) * (g.box[3] - g.box[1])))]
        areas = [(g.box[2] - g.box[0]) * (g.box[3] - g.box[1]) for g in gs]
        r25 = sum(1 for g in gs if gt_hit25.get(int(g.annotation_id), False)) / max(1, len(gs))
        r50 = sum(1 for g in gs if gt_hit50.get(int(g.annotation_id), False)) / max(1, len(gs))
        # Also compute unthresholded candidate coverage inside quartile
        ch50 = 0
        for iid in {int(g.image_id) for g in gs}:
            ig = [g for g in gs if int(g.image_id) == iid]
            ip = sorted(preds_by_img.get(iid, []), key=lambda x: x.confidence, reverse=True)
            ch50 += sum(1 for _, g, _ in _match_predictions_at_iou(ig, ip, 0.50) if g is not None)
        size_rows.append({
            "model_key": model_key, "regime": regime, "size_bucket": ql,
            "n_gt": len(gs),
            "area_min_px2": round(min(areas), 1) if areas else 0.0,
            "area_max_px2": round(max(areas), 1) if areas else 0.0,
            "R25": round(r25, 4), "R50": round(r50, 4),
            "cand_cov50": round(ch50 / max(1, len(gs)), 4),
        })

    # Per-image FP/FN summary for failure gallery
    froc_curves = {
        "iou_0.25": {"curve": _froc_curve_pts(0.25)},
        "iou_0.50": {"curve": _froc_curve_pts(0.50)},
    }
    return row, break_rows, size_rows, preds_by_img, {"gt_hit50": gt_hit50, "froc": froc_curves}


def _compute_gt_box_activation(prob_by_key: dict[str, np.ndarray], items: list[dict[str, Any]], model_key: str, dataset_label: str) -> list[dict[str, Any]]:
    """Measure mean/p90 FP32 probability inside GT boxes across target-size quartiles."""
    recs = []
    for it in items:
        pr = prob_by_key[it["key"]]
        sw, sh = it["source_size"]
        ph, pw = pr.shape
        for g in it["gts"]:
            x1, y1, x2, y2 = g.box
            area = max(1.0, (x2 - x1) * (y2 - y1))
            ix1 = max(0, min(pw - 1, int(math.floor(x1 * pw / sw))))
            iy1 = max(0, min(ph - 1, int(math.floor(y1 * ph / sh))))
            ix2 = max(ix1 + 1, min(pw, int(math.ceil(x2 * pw / sw))))
            iy2 = max(iy1 + 1, min(ph, int(math.ceil(y2 * ph / sh))))
            patch = pr[iy1:iy2, ix1:ix2]
            recs.append((area, float(patch.mean()), float(np.quantile(patch, 0.90)), float(patch.max())))
    areas = np.asarray([r[0] for r in recs], dtype=float)
    q1, q2, q3 = np.quantile(areas, [0.25, 0.50, 0.75])
    out = []
    for lbl, mask in [
        ("Q1_smallest", areas <= q1),
        ("Q2_small_med", (areas > q1) & (areas <= q2)),
        ("Q3_med_large", (areas > q2) & (areas <= q3)),
        ("Q4_largest", areas > q3),
    ]:
        sub = [recs[i] for i in range(len(recs)) if mask[i]]
        out.append({
            "dataset": dataset_label, "model_key": model_key, "size_quartile": lbl,
            "n_gt": len(sub),
            "box_mean_prob": round(float(np.mean([r[1] for r in sub])), 4),
            "box_p90_prob": round(float(np.mean([r[2] for r in sub])), 4),
            "box_max_prob": round(float(np.mean([r[3] for r in sub])), 4),
        })
    return out


def _generate_figures(
    fig_dir: Path,
    train_hist: list[dict[str, Any]],
    ir_rows: list[dict[str, Any]],
    ir_break: list[dict[str, Any]],
    ir_size: list[dict[str, Any]],
    froc_data: dict[str, Any],
    aos_summary: list[dict[str, Any]],
    aos_scene_rows: list[dict[str, Any]],
    veg_rows: list[dict[str, Any]],
    feat_rows: list[dict[str, Any]],
    cka_rows: list[dict[str, Any]],
    act_rows: list[dict[str, Any]],
    gallery_items: list[dict[str, Any]],
    failure_items: list[dict[str, Any]],
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    c_vit, c_cnx = "#475569", "#0D9488"

    # Fig 1: Side-by-side architecture diagram (ViT-S/16 vs ConvNeXt-Tiny)
    fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=160)
    ax.set_xlim(0, 12.5); ax.set_ylim(0, 5.2); ax.axis("off")
    ax.set_title("Stage 11.5: Controlled Architecture Comparison — DINOv3 ViT-S/16 Web vs. ConvNeXt-Tiny Web (LVD-1689M)", fontsize=11.5, fontweight="bold", pad=10)
    def _box(x, y, w, h, text, fc, ec="#1E293B", fs=8.0):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#0F172A", fontweight="medium")
    def _arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, color="#334155"))
    # Top row: Arm A ViT-S/16
    ax.text(0.2, 4.45, "Arm A — ViT-S/16 Web (Control · 21.6M frozen · 2.924M trainable)", fontsize=9.2, fontweight="bold", color=c_vit)
    _box(0.2, 3.05, 1.4, 1.0, "Thermal Input\n3×256×320\nImageNet norm", "#F1F5F9")
    _box(2.0, 2.85, 2.35, 1.4, "Frozen DINOv3 ViT-S/16\n(12 blocks, 384-dim)\n16×20 uniform patch tokens\nBlocks (3, 6, 9, 12)", "#E2E8F0", c_vit)
    _box(4.8, 3.05, 1.9, 1.0, "4× 1×1 Conv Proj\n384 → 128\n(197,120 params)", "#DBEAFE")
    _box(7.15, 2.95, 2.25, 1.2, "SpatialPrior (4/8/16/32)\n+ 4× CAF Fusion (128)\n+ FAPM (rank=64)", "#FEF3C7")
    _box(9.85, 3.05, 2.35, 1.0, "U-Net Decoder\n(256→128→64→32)\nFP32 Prob 256×320", "#DCFCE7")
    for xa, xb in [(1.62, 1.98), (4.37, 4.78), (6.72, 7.13), (9.42, 9.83)]:
        _arr(xa, 3.55, xb, 3.55)
    # Bottom row: Arm B ConvNeXt-Tiny
    ax.text(0.2, 2.15, "Arm B — ConvNeXt-Tiny Web (27.8M frozen · 2.912M trainable, −12.3K params)", fontsize=9.2, fontweight="bold", color=c_cnx)
    _box(0.2, 0.75, 1.4, 1.0, "Thermal Input\n3×256×320\nImageNet norm", "#F1F5F9")
    _box(2.0, 0.50, 2.35, 1.50, "Frozen DINOv3 ConvNeXt-T\ndepths [3,3,9,3]\nS1: 96 @ 64×80 (s4)\nS2: 192 @ 32×40 (s8)\nS3: 384 @ 16×20 (s16)\nS4: 768 @ 8×10 (s32)", "#CCFBF1", c_cnx, fs=7.5)
    _box(4.8, 0.75, 1.9, 1.0, "4× 1×1 Conv Proj\n[96,192,384,768]→128\n(184,832 params)", "#DBEAFE")
    _box(7.15, 0.65, 2.25, 1.2, "Identical SpatialPrior\n+ 4× CAF Fusion (128)\n+ FAPM (rank=64)", "#FEF3C7")
    _box(9.85, 0.75, 2.35, 1.0, "Identical U-Net Decoder\n(256→128→64→32)\nFP32 Prob 256×320", "#DCFCE7")
    for xa, xb in [(1.62, 1.98), (4.37, 4.78), (6.72, 7.13), (9.42, 9.83)]:
        _arr(xa, 1.25, xb, 1.25)
    ax.text(6.25, 0.14, "Shared protocol: LVD-1689M Web pretraining · Otsu thermal pseudo-mask · 10 ep · batch=4 · AdamW(3e-4, wd=1e-4) · seed 20261210 · FP32 · calibration100 HPO", ha="center", fontsize=7.6, color="#475569")
    fig.tight_layout()
    fn = "01_architecture_vit_vs_convnext.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 2: IR Training curve + key metrics comparison (matched area=64)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)
    eps = [r["epoch"] for r in train_hist]
    axes[0].plot(eps, [r["train_loss"] for r in train_hist], marker="o", lw=2, color=c_cnx, label="ConvNeXt-Tiny Train Loss")
    axes[0].plot(eps, [r["cal_pseudo_loss"] for r in train_hist], marker="s", lw=2, color="#F59E0B", label="ConvNeXt-Tiny Cal Loss")
    ax0r = axes[0].twinx()
    ax0r.plot(eps, [r["cal_pseudo_dice"] for r in train_hist], marker="^", ls="--", lw=1.8, color="#2563EB", label="Cal Pseudo Dice")
    ax0r.set_ylim(0.7, 0.95); ax0r.set_ylabel("Cal Pseudo Dice", color="#2563EB")
    axes[0].set_title("ConvNeXt-Tiny 10-Epoch Convergence (IR train400)"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].grid(axis="y", alpha=0.3)
    h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = ax0r.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")

    mkeys = ["AP", "AP25", "AP50", "AP75", "R25", "R50", "F1_50", "FP50_img"]
    mlbls = ["AP", "AP25", "AP50", "AP75", "R25", "R50", "F1@50", "FP50/img"]
    ra = next(r for r in ir_rows if r["model_key"] == "vits16_web" and r["regime"] == "cal_hpo_0.425")
    rb = next(r for r in ir_rows if r["model_key"] == "convnext_tiny_web" and r["regime"] == "cal_hpo_0.425")
    x = np.arange(len(mkeys)); w = 0.36
    b1 = axes[1].bar(x - w / 2, [ra[k] for k in mkeys], w, color=c_vit, label="ViT-S/16 Web (16C.7)")
    b2 = axes[1].bar(x + w / 2, [rb[k] for k in mkeys], w, color=c_cnx, label="ConvNeXt-Tiny Web (11.5)")
    for bars in (b1, b2):
        for bar in bars:
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    axes[1].set_xticks(x); axes[1].set_xticklabels(mlbls, fontsize=8); axes[1].set_ylim(0, 1.15)
    axes[1].set_title("ForestPersonsIR val600 (Indep. cal ≤ 0.425)"); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fn = "02_ir_training_and_metrics_comparison.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 3: IR FROC curves (IoU 0.25 & 0.50) + Visibility breakdown
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=160)
    for ax_i, (iou_k, title) in enumerate([("iou_0.25", "IR FROC @ IoU 0.25"), ("iou_0.50", "IR FROC @ IoU 0.50")]):
        for mk, lbl, col in [("vits16_web", "ViT-S/16 Web", c_vit), ("convnext_tiny_web", "ConvNeXt-Tiny Web", c_cnx)]:
            curve = froc_data[mk][iou_k].get("curve", [])
            if curve:
                axes[ax_i].plot([pt["fp_per_image"] for pt in curve], [pt["recall"] for pt in curve], lw=2, color=col, label=lbl)
        axes[ax_i].axvline(0.425, color="#DC2626", ls="--", lw=1.1, label="0.425 FP/img budget")
        axes[ax_i].set_xlim(0, 1.0); axes[ax_i].set_ylim(0.5, 1.02)
        axes[ax_i].set_xlabel("FP / image"); axes[ax_i].set_ylabel("Recall"); axes[ax_i].set_title(title)
        axes[ax_i].grid(alpha=0.3); axes[ax_i].legend(fontsize=7.5, loc="lower right")
    vis_levels = ["20%", "40%", "70%", "100%"]
    xv = np.arange(len(vis_levels))
    va = [next(r["R50"] for r in ir_break if r["model_key"] == "vits16_web" and r["regime"] == "cal_hpo_0.425" and r["group_type"] == "visibility" and r["group_value"] == v) for v in vis_levels]
    vb = [next(r["R50"] for r in ir_break if r["model_key"] == "convnext_tiny_web" and r["regime"] == "cal_hpo_0.425" and r["group_type"] == "visibility" and r["group_value"] == v) for v in vis_levels]
    axes[2].bar(xv - 0.18, va, 0.36, color=c_vit, label="ViT-S/16 Web")
    axes[2].bar(xv + 0.18, vb, 0.36, color=c_cnx, label="ConvNeXt-Tiny Web")
    axes[2].set_xticks(xv); axes[2].set_xticklabels(vis_levels); axes[2].set_ylim(0, 1.12)
    axes[2].set_title("IR Recall@IoU50 by Visibility"); axes[2].set_xlabel("Target Visibility"); axes[2].grid(axis="y", alpha=0.3); axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    fn = "03_ir_froc_and_visibility_breakdown.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 4: IR Small-target quartiles + Pose + Sequence breakdown
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=160)
    qls = ["Q1_smallest", "Q2_small_med", "Q3_med_large", "Q4_largest"]
    xq = np.arange(4)
    sa = [next(r["R50"] for r in ir_size if r["model_key"] == "vits16_web" and r["regime"] == "cal_hpo_0.425" and r["size_bucket"] == q) for q in qls]
    sb = [next(r["R50"] for r in ir_size if r["model_key"] == "convnext_tiny_web" and r["regime"] == "cal_hpo_0.425" and r["size_bucket"] == q) for q in qls]
    axes[0].bar(xq - 0.18, sa, 0.36, color=c_vit, label="ViT-S/16 Web")
    axes[0].bar(xq + 0.18, sb, 0.36, color=c_cnx, label="ConvNeXt-Tiny Web")
    axes[0].set_xticks(xq); axes[0].set_xticklabels(["Q1\n(small)", "Q2", "Q3", "Q4\n(large)"], fontsize=8); axes[0].set_ylim(0, 1.12)
    axes[0].set_title("IR R50 by Target Box-Area Quartile"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend(fontsize=7.5)

    poses = sorted({r["group_value"] for r in ir_break if r["group_type"] == "pose"})
    xp = np.arange(len(poses))
    pa = [next(r["R50"] for r in ir_break if r["model_key"] == "vits16_web" and r["regime"] == "cal_hpo_0.425" and r["group_type"] == "pose" and r["group_value"] == p) for p in poses]
    pb = [next(r["R50"] for r in ir_break if r["model_key"] == "convnext_tiny_web" and r["regime"] == "cal_hpo_0.425" and r["group_type"] == "pose" and r["group_value"] == p) for p in poses]
    axes[1].bar(xp - 0.18, pa, 0.36, color=c_vit, label="ViT-S/16 Web")
    axes[1].bar(xp + 0.18, pb, 0.36, color=c_cnx, label="ConvNeXt-Tiny Web")
    axes[1].set_xticks(xp); axes[1].set_xticklabels(poses, fontsize=7.5, rotation=20); axes[1].set_ylim(0, 1.12)
    axes[1].set_title("IR R50 by Pose"); axes[1].grid(axis="y", alpha=0.3)

    seqs = sorted({r["group_value"] for r in ir_break if r["group_type"] == "sequence"})
    xs = np.arange(len(seqs))
    sqa = [next(r["R50"] for r in ir_break if r["model_key"] == "vits16_web" and r["regime"] == "cal_hpo_0.425" and r["group_type"] == "sequence" and r["group_value"] == s) for s in seqs]
    sqb = [next(r["R50"] for r in ir_break if r["model_key"] == "convnext_tiny_web" and r["regime"] == "cal_hpo_0.425" and r["group_type"] == "sequence" and r["group_value"] == s) for s in seqs]
    axes[2].bar(xs - 0.18, sqa, 0.36, color=c_vit, label="ViT-S/16 Web")
    axes[2].bar(xs + 0.18, sqb, 0.36, color=c_cnx, label="ConvNeXt-Tiny Web")
    axes[2].set_xticks(xs); axes[2].set_xticklabels(seqs, fontsize=7, rotation=25); axes[2].set_ylim(0, 1.12)
    axes[2].set_title("IR R50 by Sequence"); axes[2].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fn = "04_ir_small_target_and_pose_breakdown.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 5: AOS MR-25 vs all preserved baselines
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=160, sharey=True)
    lbls = [r["display_label"] for r in aos_summary][::-1]
    cols = [c_cnx if r["model_key"] == "convnext_tiny_web" else (c_vit if r["model_key"] == "vits16_web" else "#94A3B8") for r in aos_summary][::-1]
    yy = np.arange(len(lbls))
    for ax_i, (k, ttl) in enumerate([("FROC25_0425", "Pooled FROC25@0.425"), ("LOSO_R25", "6-Fold LOSO R25 (≤0.425 cal)"), ("LOSO_FP25", "6-Fold LOSO FP25/img")]):
        vals = [r[k] for r in aos_summary][::-1]
        axes[ax_i].barh(yy, vals, color=cols, height=0.66)
        for y0, v0 in zip(yy, vals):
            axes[ax_i].text(v0 + 0.015, y0, f"{v0:.3f}", va="center", fontsize=7.3)
        axes[ax_i].set_title(ttl, fontsize=9.8); axes[ax_i].set_xlim(0, 1.15 if k != "LOSO_FP25" else 0.85)
        if k == "LOSO_FP25":
            axes[ax_i].axvline(0.425, color="#DC2626", ls="--", lw=1.1, label="0.425 budget")
            axes[ax_i].legend(fontsize=7.5, loc="lower right")
        axes[ax_i].grid(axis="x", alpha=0.3)
    axes[0].set_yticks(yy); axes[0].set_yticklabels(lbls, fontsize=8)
    fig.suptitle("Stage 11.5: Real AOS (Zenodo 4024677, 40 non-TEST vps) — ConvNeXt-Tiny vs. ViT-S & Baselines", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fn = "05_aos_mr25_vs_all_baselines.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 6: Per-scene AOS MR-25 R25/FP25 + empty-forest vegetation clutter
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), dpi=160)
    scenes = ["O1", "O2", "O3", "O4", "O5", "O6"]
    xsc = np.arange(len(scenes))
    for ax_i, (metric, ttl) in enumerate([("loso_R25", "AOS MR-25 Per-Scene Recall25"), ("loso_FP25_img", "AOS MR-25 Per-Scene FP25/img")]):
        va = [float(next((r[metric] for r in aos_scene_rows if r["model_key"] == "vits16_web" and r["regime"] == "ir_cal0425_locked" and r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr" and r["scene"] == s), 0.0) or 0.0) for s in scenes]
        vb = [float(next((r[metric] for r in aos_scene_rows if r["model_key"] == "convnext_tiny_web" and r["regime"] == "ir_cal0425_locked" and r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr" and r["scene"] == s), 0.0) or 0.0) for s in scenes]
        axes[ax_i].bar(xsc - 0.18, va, 0.36, color=c_vit, label="ViT-S/16 Web")
        axes[ax_i].bar(xsc + 0.18, vb, 0.36, color=c_cnx, label="ConvNeXt-Tiny Web")
        axes[ax_i].set_xticks(xsc); axes[ax_i].set_xticklabels(scenes); axes[ax_i].set_title(ttl); axes[ax_i].grid(axis="y", alpha=0.3)
        if ax_i == 0:
            axes[ax_i].set_ylim(0, 1.12); axes[ax_i].legend(fontsize=7.5)
        else:
            axes[ax_i].axhline(0.425, color="#DC2626", ls="--", lw=1.0)
    esc = ["F8", "F10"]; xe = np.arange(2)
    ea = [next(r["comp_ge64_per_img_030"] for r in veg_rows if r["model_key"] == "vits16_web" and r["scene"] == s) for s in esc]
    eb = [next(r["comp_ge64_per_img_030"] for r in veg_rows if r["model_key"] == "convnext_tiny_web" and r["scene"] == s) for s in esc]
    axes[2].bar(xe - 0.18, ea, 0.36, color=c_vit, label="ViT-S/16 Web")
    axes[2].bar(xe + 0.18, eb, 0.36, color=c_cnx, label="ConvNeXt-Tiny Web")
    axes[2].set_xticks(xe); axes[2].set_xticklabels(["F8 (empty)", "F10 (empty)"])
    axes[2].set_ylabel("Raw Comps (≥0.30, area≥64)/img"); axes[2].set_title("Single-View Vegetation Clutter"); axes[2].grid(axis="y", alpha=0.3); axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    fn = "06_aos_per_scene_and_empty_forest.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 7: Hierarchical feature separation (native vs pooled), CKA, and GT-box activation
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=160)
    for ds_k, ls, mk_sym in [("IR_val600_strat60", "-", "o"), ("AOS_pos_30vp", ":", "s")]:
        for bb_k, col, lbl in [("vits16_web", c_vit, f"ViT-S ({ds_k[:3].strip('_')})"), ("convnext_tiny_web", c_cnx, f"ConvNeXt-T ({ds_k[:3].strip('_')})")]:
            sub = sorted([r for r in feat_rows if r["dataset"] == ds_k and r["backbone"] == bb_k and r["grid_mode"] == "native"], key=lambda z: z["stage_idx"])
            axes[0].plot([r["stage_idx"] for r in sub], [r["centroid_auroc"] for r in sub], ls=ls, marker=mk_sym, lw=1.9, color=col, label=lbl)
    axes[0].set_xticks([1, 2, 3, 4]); axes[0].set_xticklabels(["S1", "S2", "S3", "S4"]); axes[0].set_ylim(0.5, 1.02)
    axes[0].set_ylabel("Person/Bg Centroid AUROC"); axes[0].set_title("Native-Res Feature Separation"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7)

    for ds_k, col in [("IR_val600_strat60", "#2563EB"), ("AOS_pos_30vp", "#F59E0B")]:
        sub = sorted([r for r in cka_rows if r["dataset"] == ds_k], key=lambda z: z["stage_idx"])
        axes[1].plot([r["stage_idx"] for r in sub], [r["linear_cka_16x20"] for r in sub], marker="o", lw=2, color=col, label=ds_k.replace("_strat60", ""))
    axes[1].set_xticks([1, 2, 3, 4]); axes[1].set_xticklabels(["S1", "S2", "S3", "S4"]); axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Linear CKA (pooled 16×20)"); axes[1].set_title("ViT-S vs. ConvNeXt-T CKA"); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=7.5)

    for mk_k, col, lbl in [("vits16_web", c_vit, "ViT-S/16 Web"), ("convnext_tiny_web", c_cnx, "ConvNeXt-Tiny Web")]:
        sub = [next(r["box_mean_prob"] for r in act_rows if r["dataset"] == "AOS_pos_30vp" and r["model_key"] == mk_k and r["size_quartile"] == q) for q in ["Q1_smallest", "Q2_small_med", "Q3_med_large", "Q4_largest"]]
        axes[2].plot([1, 2, 3, 4], sub, marker="s", lw=2, color=col, label=lbl)
    axes[2].set_xticks([1, 2, 3, 4]); axes[2].set_xticklabels(["Q1\n(small)", "Q2", "Q3", "Q4\n(large)"], fontsize=8); axes[2].set_ylim(0, 1.0)
    axes[2].set_ylabel("Mean FP32 Prob inside GT Box"); axes[2].set_title("AOS Target-Size Activation"); axes[2].grid(alpha=0.3); axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    fn = "07_hierarchical_features_cka_and_activation.png"; fig.savefig(fig_dir / fn, dpi=160); plt.close(fig); saved.append(fn)

    # Fig 8: Matched probability-map & failure-case gallery (2 positive + 2 failure/empty)
    rows_all = gallery_items + failure_items
    nr = len(rows_all)
    fig, axes = plt.subplots(nr, 4, figsize=(13.2, 2.75 * nr), dpi=150)
    if nr == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = ["Input + GT (green)", "ViT-S/16 Web Prob", "ConvNeXt-Tiny Web Prob", "Diff (ConvNeXt − ViT-S)"]
    for ri, item in enumerate(rows_all):
        axes[ri, 0].imshow(item["img"], cmap="gray", vmin=0, vmax=255)
        for bx in item["gt_boxes"]:
            axes[ri, 0].add_patch(mpatches.Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec="#22C55E", lw=1.2))
        axes[ri, 0].set_ylabel(item["title"], fontsize=8, fontweight="bold")
        axes[ri, 1].imshow(item["prob_vits"], cmap="inferno", vmin=0, vmax=1)
        axes[ri, 2].imshow(item["prob_cnx"], cmap="inferno", vmin=0, vmax=1)
        axes[ri, 3].imshow(item["prob_cnx"] - item["prob_vits"], cmap="RdBu_r", vmin=-0.8, vmax=0.8)
        for ci in range(4):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(col_titles[ci], fontsize=8.8, fontweight="bold")
    fig.suptitle("Stage 11.5: Matched FP32 Probability Maps & Failure/Empty-Forest Cases", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fn = "08_failure_cases_and_probmap_gallery.png"; fig.savefig(fig_dir / fn, dpi=150); plt.close(fig); saved.append(fn)

    return saved


def _build_cumulative_wb(wb_in: Path, wb_out: Path, sheets_dict: dict[str, list[dict[str, Any]]]) -> int:
    from openpyxl import load_workbook
    wb_out.parent.mkdir(parents=True, exist_ok=True)
    wb = load_workbook(wb_in)
    for title, rows in sheets_dict.items():
        if title in wb.sheetnames:
            del wb[title]
        ws = wb.create_sheet(title=title[:31])
        if not rows:
            ws.append(["(empty)"])
            continue
        keys: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    keys.append(k); seen.add(k)
        ws.append(keys)
        for r in rows:
            ws.append([r.get(k, "") for k in keys])
    wb.save(wb_out)
    return len(wb.sheetnames)


def _compute_file_sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    args = parse_args()
    # Heavy lazy imports kept inside main() so --help passes in CPU CI without openpyxl
    import matplotlib.pyplot as _plt
    import torch
    import torch.nn.functional as _F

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
    from forestpersons.segmentation import BinarySegmentationLoss as _BSL
    from forestpersons.segmentation.convnext_dino_unet import (
        build_convnext_dino_unet_from_spec as _bcnx,
        get_convnext_backbone_spec as _gcbs,
        load_convnext_dino_unet_checkpoint as _lcck,
        save_convnext_dino_unet_checkpoint as _scck,
    )
    from forestpersons.segmentation.proposals import _components as _comps
    from forestpersons.segmentation.stage11_3_analysis import (
        linear_cka as _lcka,
        paired_f1_bootstrap_ci as _pfb,
        paired_ratio_bootstrap_ci as _prb,
        patch_person_background_separation as _ppbs,
    )
    from forestpersons.segmentation.vitl_dino_unet import (
        build_dino_unet_from_spec as _bdu,
        get_backbone_spec as _gbs,
        verify_hf_backbone_cache as _vhbc,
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

    # Populate lazy globals on reused helpers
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
        "plt": _plt, "BinarySegmentationLoss": _BSL,
        "ThermalMaskDataset": _TMD, "extract_component_records": _ecr,
        "records_to_predictions": _rtp, "evaluate_coco_style": _ecoco,
        "evaluate_custom_metrics": _ecustom, "evaluate_sar_detection_suite": _esar,
    })

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    device = select_device(args.device)
    art = args.artifact_root
    data_root = art / "data"
    out_root = art / "outputs"
    out_dir = args.output_dir or (out_root / "stage11_5_vit_vs_convnext")
    args.workbook_in = args.workbook_in or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_4.xlsx")
    args.workbook_out = args.workbook_out or (out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_5.xlsx")
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_stage_dir = args.repo_root / "docs/publication/stage_11_5"
    repo_stage_dir.mkdir(parents=True, exist_ok=True)

    # Verify all 4 preserved workbooks byte-identically
    wb116 = out_root / "final_selection/LogXY_Benchmark_20261213_selection.xlsx"
    wb112 = out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_2.xlsx"
    wb113 = out_root / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_3.xlsx"
    wb114 = args.workbook_in
    wb116_sha = _compute_file_sha(wb116) if wb116.is_file() else None
    wb112_sha = _compute_file_sha(wb112) if wb112.is_file() else None
    wb113_sha = _compute_file_sha(wb113) if wb113.is_file() else None
    wb114_sha = _compute_file_sha(wb114)
    if wb116_sha and wb116_sha != PRESERVED_WB_116_SHA256:
        raise RuntimeError(f"116-sheet workbook changed: {wb116_sha}")
    if wb112_sha and wb112_sha != PRESERVED_WB_112_SHA256:
        raise RuntimeError(f"Stage 11.2 workbook changed: {wb112_sha}")
    if wb113_sha and wb113_sha != PRESERVED_WB_113_SHA256:
        raise RuntimeError(f"Stage 11.3 workbook changed: {wb113_sha}")
    if wb114_sha != PRESERVED_WB_114_SHA256:
        raise RuntimeError(f"Stage 11.4 workbook changed: {wb114_sha}")

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_5_vit_vs_convnext",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_5",
            tags=("publication", "stage-11-5", "convnext-tiny", "vits16", "lvd1689m", "thermal", "aos"),
        ),
        config={
            "stage": "11.5",
            "arm_a": cfg["arm_a_spec"],
            "arm_b": cfg["arm_b_spec"],
            "device": str(device),
            "protected_splits_locked": True,
            "stage_11_6_executed": False,
        },
        job_type="train_and_eval",
    )

    try:
        # [1/7] Verify backbones, specs, latency, and preserved Arm A caches
        print("[1/7] Verifying ViT-S/16 Web & ConvNeXt-Tiny Web checkpoints and building models...", flush=True)
        spec_vits = _gbs("vits16_lvd1689m")
        vits_cache = _vhbc(spec_vits, local_files_only=args.local_files_only)
        if vits_cache["safetensors_sha256"] != EXPECTED_VITS_WEB_SHA256:
            raise ValueError(f"ViT-S Web SHA-256 mismatch: {vits_cache['safetensors_sha256']}")
        vits_model, vits_meta = _bdu("vits16_lvd1689m", local_files_only=args.local_files_only, verify_cache=False)

        spec_cnx = _gcbs("convnext_tiny_lvd1689m")
        cnx_model, cnx_meta = _bcnx("convnext_tiny_lvd1689m", local_files_only=args.local_files_only, verify_cache=True)
        if cnx_meta["safetensors_sha256"] != EXPECTED_CONVNEXT_SHA256:
            raise ValueError(f"ConvNeXt-Tiny SHA-256 mismatch: {cnx_meta['safetensors_sha256']}")
        cnx_tp = int(cnx_meta["parameter_counts"]["trainable_params"])
        vits_tp = int(vits_meta["parameter_counts"]["trainable_params"])

        vits_ckpt_path = out_root / cfg["preserved_arm_a"]["checkpoint_rel"]
        vits_ckpt_sha = _compute_file_sha(vits_ckpt_path)
        vits_payload = torch.load(vits_ckpt_path, map_location="cpu", weights_only=False)
        vits_model.load_trainable_state_dict(vits_payload["trainable_state"] if "trainable_state" in vits_payload else vits_payload)

        # Matched MPS forward latency benchmark (batch=1)
        vits_lat = _benchmark_forward_latency(vits_model, device, batch_size=1)
        cnx_lat = _benchmark_forward_latency(cnx_model, device, batch_size=1)
        print(
            f"  ViT-S/16 Web: frozen={vits_meta['parameter_counts']['frozen_backbone_params']:,}, "
            f"trainable={vits_tp:,}, fwd={vits_lat['ms_per_img']:.2f} ms/img ({vits_lat['peak_device_mib']:.0f} MiB)\n"
            f"  ConvNeXt-Tiny: frozen={cnx_meta['parameter_counts']['frozen_backbone_params']:,}, "
            f"trainable={cnx_tp:,}, fwd={cnx_lat['ms_per_img']:.2f} ms/img ({cnx_lat['peak_device_mib']:.0f} MiB)",
            flush=True,
        )

        ir_root = art / cfg["datasets"]["ir_dataset_rel"]
        tr = cfg["training"]
        tmp_dir = Path(tempfile.mkdtemp(prefix="logxy_s11_5_"))
        try:
            # [2/7] Train or load Arm B (ConvNeXt-Tiny Web) on ForestPersonsIR train400
            print("[2/7] Loading ForestPersonsIR train400/cal100/val600 & training Arm B (ConvNeXt-Tiny)...", flush=True)
            i_tr_i, i_tr_m, _ = _load_ir_arrays(ir_root, "train", "thermal_pseudo_mask", seed=int(tr["seed"]))
            i_ca_i, i_ca_m, i_ca_meta = _load_ir_arrays(ir_root, "calibration", "thermal_pseudo_mask", seed=int(tr["seed"]))
            i_va_i, _, i_va_meta = _load_ir_arrays(ir_root, "val", "box_mask", seed=int(tr["seed"]))
            i_tr_if = np.ascontiguousarray(i_tr_i[:, :, :, ::-1])
            i_tr_mf = np.ascontiguousarray(i_tr_m[:, :, :, ::-1])
            i_ca_ids, i_ca_gt, _, _ = _leg(ir_root, "calibration")
            i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id = _leg(ir_root, "val")
            # Build annotation -> pose map from val annotations JSON
            val_ann_raw = json.loads((ir_root / "annotations/val.json").read_text(encoding="utf-8"))
            val_pose_by_ann = {int(a["id"]): str(a.get("pose") or (a.get("attributes") or {}).get("pose") or "unknown") for a in val_ann_raw["annotations"]}

            cnx_ckpt_path = out_dir / "checkpoints/convnext_tiny_lvd1689m_dino_unet_pseudo_e10.pt"
            cnx_cal_npz = out_dir / "prob_cache/cal100_probs.npz"
            cnx_val_npz = out_dir / "prob_cache/val600_probs.npz"
            train_hist: list[dict[str, Any]] = []
            train_sec = 0.0
            eq_diff = 0.0

            mms_v = None
            cnx_hist_json = out_dir / "checkpoints/train_history_convnext.json"
            if args.skip_cached and cnx_ckpt_path.is_file() and cnx_cal_npz.is_file() and cnx_val_npz.is_file():
                cnx_model, cnx_ld_meta = _lcck(cnx_ckpt_path, device=device, backbone=cnx_model.backbone, verify_cache=False)
                cnx_ckpt_sha = _compute_file_sha(cnx_ckpt_path)
                cnx_cal_probs = _s11_3._load_ir_npz(cnx_cal_npz)
                cnx_val_probs = _s11_3._load_ir_npz(cnx_val_npz)
                xm = cnx_ld_meta.get("checkpoint_payload_meta", {}).get("extra_meta", {})
                train_sec = float(xm.get("train_seconds", 0.0))
                eq_diff = float(xm.get("eq_max_abs_diff", 0.0))
                if cnx_hist_json.is_file():
                    train_hist = json.loads(cnx_hist_json.read_text(encoding="utf-8"))
                print(f"  [reuse] Loaded ConvNeXt-Tiny ckpt {cnx_ckpt_sha[:12]}... and IR NPZ caches", flush=True)
            else:
                mms_o, _ = _extract_convnext_stages_to_mms(cnx_model, i_tr_i, tmp_dir, "ir_tr_o", device, label="IR ConvNeXt tr_orig")
                mms_f, _ = _extract_convnext_stages_to_mms(cnx_model, i_tr_if, tmp_dir, "ir_tr_f", device, label="IR ConvNeXt tr_flip")
                mms_c, _ = _extract_convnext_stages_to_mms(cnx_model, i_ca_i, tmp_dir, "ir_ca", device, label="IR ConvNeXt cal100")
                mms_v, _ = _extract_convnext_stages_to_mms(cnx_model, i_va_i, tmp_dir, "ir_va", device, label="IR ConvNeXt val600")
                train_hist, train_sec, eq_diff = _train_convnext_on_cached(
                    cnx_model, i_tr_i, i_tr_m, i_tr_if, i_tr_mf, mms_o, mms_f,
                    i_ca_i, i_ca_m, mms_c, device,
                    epochs=int(tr["epochs"]), batch_size=int(tr["batch_size"]),
                    lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]),
                    grad_clip=float(tr["grad_clip_norm"]), seed=int(tr["seed"]),
                    tracker=tracker,
                )
                cnx_ckpt_sha = _scck(
                    cnx_ckpt_path, cnx_model, spec=spec_cnx,
                    backbone_safetensors_sha256=cnx_meta["safetensors_sha256"],
                    extra_meta={"train_seconds": round(train_sec, 2), "eq_max_abs_diff": eq_diff, "seed": int(tr["seed"])},
                )
                cnx_cal_probs = _infer_probs_convnext_cached(cnx_model, i_ca_i, mms_c, i_ca_meta, device)
                cnx_val_probs = _infer_probs_convnext_cached(cnx_model, i_va_i, mms_v, i_va_meta, device)
                _save_ir_npz(cnx_cal_npz, cnx_cal_probs, cnx_ckpt_sha)
                _save_ir_npz(cnx_val_npz, cnx_val_probs, cnx_ckpt_sha)
                cnx_hist_json.write_text(json.dumps(train_hist, indent=2) + "\n", encoding="utf-8")
                del mms_o, mms_f, mms_c
                for pfx in ("ir_tr_o", "ir_tr_f", "ir_ca"):
                    for s in range(1, 5):
                        (tmp_dir / f"{pfx}_s{s}.dat").unlink(missing_ok=True)

            # [3/7] ForestPersonsIR val600 Evaluation (Arm A vs Arm B)
            print("[3/7] Evaluating ForestPersonsIR val600 (Arm A ViT-S Web vs Arm B ConvNeXt-Tiny Web)...", flush=True)
            vits_cal_probs = _s11_3._load_ir_npz(out_root / cfg["preserved_arm_a"]["ir_cal_cache_rel"])
            vits_val_probs = _s11_3._load_ir_npz(out_root / cfg["preserved_arm_a"]["ir_val_cache_rel"])

            _, vits_sels = _rcgs("vits16_web", vits_cal_probs, i_ca_ids, i_ca_gt, mask_thresholds=_P7MT, min_areas=_P7MA, score_aggregations=_P7SA, score_thresholds=_P7ST, fp_budgets=_CFB)
            _, cnx_sels = _rcgs("convnext_tiny_web", cnx_cal_probs, i_ca_ids, i_ca_gt, mask_thresholds=_P7MT, min_areas=_P7MA, score_aggregations=_P7SA, score_thresholds=_P7ST, fp_budgets=_CFB)

            ir_areas = np.asarray([max(1.0, (g.box[2] - g.box[0]) * (g.box[3] - g.box[1])) for g in i_va_gt_flat], dtype=float)
            ir_size_edges = tuple(float(v) for v in np.quantile(ir_areas, [0.25, 0.50, 0.75]))
            matched_64 = {"mask_threshold": 0.30, "min_area": 64, "score_aggregation": "p90", "score_threshold": 0.99}

            ir_rows: list[dict[str, Any]] = []
            ir_break_rows: list[dict[str, Any]] = []
            ir_size_rows: list[dict[str, Any]] = []
            ir_preds_ind: dict[str, dict[int, list[Any]]] = {}
            ir_preds_m64: dict[str, dict[int, list[Any]]] = {}
            froc_data: dict[str, Any] = {}
            ir_hits50: dict[str, dict[int, bool]] = {}

            for mk, disp, sels, vprobs, tp in [
                ("vits16_web", "A: ViT-S/16 Web (16C.7 ref)", vits_sels, vits_val_probs, vits_tp),
                ("convnext_tiny_web", "B: ConvNeXt-Tiny Web (11.5)", cnx_sels, cnx_val_probs, cnx_tp),
            ]:
                r_ind, b_ind, sz_ind, p_ind, ex_ind = _eval_ir_full(mk, disp, "cal_hpo_0.425", sels["0.425"], vprobs, i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id, val_pose_by_ann, ir_size_edges, tp)
                r_m64, b_m64, sz_m64, p_m64, _ = _eval_ir_full(mk, disp, "matched_area64_p90_thr99", matched_64, vprobs, i_va_ids, i_va_gt, i_va_gt_flat, val_seq_by_id, val_pose_by_ann, ir_size_edges, tp)
                ir_rows.extend([r_ind, r_m64])
                ir_break_rows.extend(b_ind)
                ir_size_rows.extend(sz_ind)
                ir_preds_ind[mk] = p_ind
                ir_preds_m64[mk] = p_m64
                froc_data[mk] = ex_ind["froc"]
                ir_hits50[mk] = ex_ind["gt_hit50"]
                print(
                    f"  IR {disp:30s} | sel=({r_ind['mask_thr']},{r_ind['min_area']},{r_ind['score_agg']},{r_ind['score_thr']}) "
                    f"AP={r_ind['AP']:.4f} AP25={r_ind['AP25']:.4f} AP50={r_ind['AP50']:.4f} AP75={r_ind['AP75']:.4f} "
                    f"R50={r_ind['R50']:.4f} FP50={r_ind['FP50_img']:.4f} R20={r_ind['R20']:.4f}",
                    flush=True,
                )

            # Verify Arm A exact parity against 16C.7 reference
            ra_chk = next(r for r in ir_rows if r["model_key"] == "vits16_web" and r["regime"] == "cal_hpo_0.425")
            if abs(ra_chk["R50"] - 0.9550) > 1e-3 or abs(ra_chk["AP75"] - 0.7938) > 1e-3:
                raise RuntimeError(f"Arm A ViT-S IR parity failed: {ra_chk}")

            # [4/7] Real AOS Thermal Evaluation (Zenodo 4024677, 40 non-TEST vps, canonical MR-25)
            print("[4/7] Evaluating real AOS thermal (Zenodo 4024677, 40 non-TEST vps, canonical MR-25)...", flush=True)
            pose_cache_path = out_root / "mr25_geometric_multiview_detection/mr18c_pose_corrections_N32_R35.json"
            vp_list, frame_uint8, baseline_uint8, K = _s11_2._load_aos_non_test_dataset(data_root, out_root, pose_cache_path)
            src_keys = sorted(frame_uint8.keys())
            base_keys = sorted(baseline_uint8.keys())
            all_keys = [f"src::{k}" for k in src_keys] + [f"base::{k}" for k in base_keys]

            vits_aos_src, vits_aos_base, vits_aos_meta = _s11_3._load_aos_npz(
                out_root / cfg["preserved_arm_a"]["aos_cache_rel"], src_keys, base_keys
            )

            cnx_aos_npz = out_dir / "aos_prob_cache/convnext_tiny_lvd1689m_aos_fp32.npz"
            if args.skip_cached and cnx_aos_npz.is_file():
                cnx_aos_src, cnx_aos_base, cnx_aos_meta = _s11_3._load_aos_npz(cnx_aos_npz, src_keys, base_keys)
                print(f"  [reuse] Loaded ConvNeXt-Tiny AOS cache ({cnx_aos_meta['cache_size_mib']:.1f} MiB)", flush=True)
            else:
                cnx_aos_npz.parent.mkdir(parents=True, exist_ok=True)
                comb_u8 = [frame_uint8[k] for k in src_keys] + [baseline_uint8[k] for k in base_keys]
                comb_np = np.empty((len(comb_u8), 3, 256, 320), dtype=np.float32)
                for idx, u8 in enumerate(comb_u8):
                    g = np.asarray(Image.fromarray(u8, mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                    comb_np[idx] = np.stack([g, g, g], axis=0)
                cnx_model.to(device).eval()
                _reset_peak(device)
                _sync_device(device)
                t_aos = time.perf_counter()
                probs_stack = np.empty((len(comb_np), 256, 320), dtype=np.float32)
                with torch.inference_mode():
                    for i0 in range(0, len(comb_np), 8):
                        xb = torch.from_numpy(comb_np[i0 : i0 + 8]).to(device=device, dtype=torch.float32)
                        probs_stack[i0 : i0 + len(xb)] = torch.sigmoid(cnx_model(xb)).squeeze(1).cpu().numpy().astype(np.float32)
                _sync_device(device)
                dt_aos = time.perf_counter() - t_aos
                ms_aos = (dt_aos / len(comb_np)) * 1000.0
                pk_aos = _peak_device_mib(device)
                np.savez(
                    cnx_aos_npz,
                    keys=np.asarray(all_keys),
                    probs=probs_stack,
                    checkpoint_sha256=np.asarray(cnx_ckpt_sha),
                    ms_per_image=np.asarray(ms_aos, dtype=np.float64),
                    peak_device_mib=np.asarray(pk_aos, dtype=np.float64),
                )
                cnx_aos_src = {k: probs_stack[i] for i, k in enumerate(src_keys)}
                cnx_aos_base = {k: probs_stack[len(src_keys) + i] for i, k in enumerate(base_keys)}
                cnx_aos_meta = {"cache_hit": False, "ms_per_image": round(ms_aos, 2), "peak_device_mib": pk_aos, "cache_size_mib": round(cnx_aos_npz.stat().st_size / (1024 * 1024), 2)}
                print(f"  [infer] ConvNeXt-Tiny AOS {len(comb_np)} frames in {dt_aos:.1f}s ({ms_aos:.2f} ms/img, {pk_aos:.0f} MiB)", flush=True)

            aos_all_rows: list[dict[str, Any]] = []
            aos_loso_rows: list[dict[str, Any]] = []
            aos_scene_rows: list[dict[str, Any]] = []
            aos_summary_rows: list[dict[str, Any]] = []
            aos_preds_mr25: dict[str, dict[str, list[Any]]] = {}
            aos_loso_thrs: dict[str, dict[str, float]] = {}

            for mk, disp, sp_map, bp_map, sels, det_ms in [
                ("vits16_web", "A: ViT-S/16 Web (MR-25)", vits_aos_src, vits_aos_base, vits_sels, vits_aos_meta["ms_per_image"]),
                ("convnext_tiny_web", "B: ConvNeXt-Tiny Web (MR-25)", cnx_aos_src, cnx_aos_base, cnx_sels, cnx_aos_meta["ms_per_image"]),
            ]:
                cs = sels["0.425"]
                s_thr = float(cs["score_threshold"])
                ov, lo, sc, pmap, lthrs = _s11_3._eval_aos_3way_one(
                    mk, "ir_cal0425_locked", sp_map, bp_map, vp_list, K,
                    mask_thr=float(cs["mask_threshold"]), min_area=int(cs["min_area"]),
                    score_agg=str(cs["score_aggregation"]), source_thr=s_thr,
                    conf_floor=max(0.30, min(0.50, s_thr * 0.5)),
                    rescue_thr=min(0.995, max(s_thr, 0.995 if s_thr >= 0.98 else s_thr + 0.05)),
                    det_ms_per_img=float(det_ms),
                )
                aos_all_rows.extend(ov); aos_loso_rows.extend(lo); aos_scene_rows.extend(sc)
                aos_preds_mr25[mk] = pmap["F_cons_rescue_N16_R55_orig_ctr"]
                aos_loso_thrs[mk] = lthrs
                mr = next(r for r in ov if r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr")
                ml = next(r for r in lo if r["arm_family"] == "Canonical_F_N16_R55" and r["protocol"] == "6fold_LOSO_mean")
                aos_summary_rows.append({
                    "display_label": disp, "model_key": mk, "regime": "ir_cal0425_locked",
                    "arm_id": "F_cons_rescue_N16_R55_orig_ctr",
                    "FROC25_0425": mr["FROC25_0425"], "AP25": mr["AP25"], "AP50": mr["AP50"],
                    "LOSO_R25": ml["eval_R25"], "LOSO_FP25": ml["eval_FP25"], "LOSO_empty_FP": ml["empty_FP_at_thr"],
                    "src_locked_R25": mr["R25"], "src_locked_FP25": mr["FP25_img"], "src_locked_empty_FP": mr["empty_FP_img"],
                })
                print(
                    f"  AOS {disp:30s} | FROC25={mr['FROC25_0425']:.4f} AP25={mr['AP25']:.4f} AP50={mr['AP50']:.4f} "
                    f"| LOSO R25={ml['eval_R25']:.4f} FP25={ml['eval_FP25']:.4f} emp={ml['empty_FP_at_thr']:.4f}",
                    flush=True,
                )

                # Also run matched (0.30, 64, p90, 0.99) on ConvNeXt if its cal100 differed
                if mk == "convnext_tiny_web" and (float(cs["mask_threshold"]) != 0.30 or int(cs["min_area"]) != 64 or str(cs["score_aggregation"]) != "p90" or s_thr != 0.99):
                    ov_m, lo_m, sc_m, _, _ = _s11_3._eval_aos_3way_one(
                        mk, "matched_area64_p90_thr99", sp_map, bp_map, vp_list, K,
                        mask_thr=0.30, min_area=64, score_agg="p90", source_thr=0.99,
                        conf_floor=0.495, rescue_thr=0.995, det_ms_per_img=float(det_ms),
                    )
                    aos_all_rows.extend(ov_m); aos_loso_rows.extend(lo_m); aos_scene_rows.extend(sc_m)
                    mr_m = next(r for r in ov_m if r["arm_id"] == "F_cons_rescue_N16_R55_orig_ctr")
                    ml_m = next(r for r in lo_m if r["arm_family"] == "Canonical_F_N16_R55" and r["protocol"] == "6fold_LOSO_mean")
                    aos_summary_rows.append({
                        "display_label": "B: ConvNeXt-T (matched a64)", "model_key": "convnext_tiny_web_m64", "regime": "matched_area64_p90_thr99",
                        "arm_id": "F_cons_rescue_N16_R55_orig_ctr",
                        "FROC25_0425": mr_m["FROC25_0425"], "AP25": mr_m["AP25"], "AP50": mr_m["AP50"],
                        "LOSO_R25": ml_m["eval_R25"], "LOSO_FP25": ml_m["eval_FP25"], "LOSO_empty_FP": ml_m["empty_FP_at_thr"],
                        "src_locked_R25": mr_m["R25"], "src_locked_FP25": mr_m["FP25_img"], "src_locked_empty_FP": mr_m["empty_FP_img"],
                    })

            # Preserved baseline references (exact verified values)
            for lbl, mk, fr, ap25, ap50, lr25, lfp25, lemp in [
                ("ViT-L SAT-493M — MR-25 (11.2 ref)", "vitl16_sat_ref", 0.9688, 0.9603, 0.3223, 0.9250, 0.4667, 0.0000),
                ("ViT-L Web — MR-25 (11.3 ref)", "vitl16_web_ref", 0.9427, 0.9288, 0.0568, 0.9297, 0.6333, 0.0000),
                ("DINOvTree-B QT — MR-25 (11.4 ref)", "dinovtree_qt_ref", 0.9635, 0.9723, 0.1572, 0.9355, 0.5000, 0.2167),
                ("Thermal YOLO11s — MR-25 (ref)", "yolo11s_ref", 0.4063, 0.6365, 0.4649, 0.3777, 0.5667, 0.0500),
            ]:
                aos_summary_rows.append({
                    "display_label": lbl, "model_key": mk, "regime": "preserved_baseline", "arm_id": "preserved",
                    "FROC25_0425": fr, "AP25": ap25, "AP50": ap50,
                    "LOSO_R25": lr25, "LOSO_FP25": lfp25, "LOSO_empty_FP": lemp,
                    "src_locked_R25": None, "src_locked_FP25": None, "src_locked_empty_FP": None,
                })

            # [5/7] Scientific Feature Analysis & Paired Bootstrap (B=2,000)
            print("[5/7] Running hierarchical feature analysis, CKA, activation & paired bootstrap...", flush=True)
            boot_rows: list[dict[str, Any]] = []
            for reg_lbl, pdict, sa_thr, sb_thr in [
                ("indep_cal0425", ir_preds_ind, float(vits_sels["0.425"]["score_threshold"]), float(cnx_sels["0.425"]["score_threshold"])),
                ("matched_a64", ir_preds_m64, 0.99, 0.99),
            ]:
                for iou_t, tag in [(0.25, "R25"), (0.50, "R50"), (0.75, "R75")]:
                    ta, fa, fna, ga = _s11_3._per_image_counts_at_iou(i_va_ids, i_va_gt, pdict["vits16_web"], sa_thr, iou_t)
                    tb, fb, fnb, gb = _s11_3._per_image_counts_at_iou(i_va_ids, i_va_gt, pdict["convnext_tiny_web"], sb_thr, iou_t)
                    boot_rows.append({"dataset": f"IR_val600_{reg_lbl}", "unit": "image_600", "metric": tag, **_prb(ta, ga, tb, gb, num_resamples=args.bootstrap_resamples, seed=20261223)})
                    if iou_t == 0.50:
                        boot_rows.append({"dataset": f"IR_val600_{reg_lbl}", "unit": "image_600", "metric": "FP50_img", **_prb(fa, np.ones_like(fa), fb, np.ones_like(fb), num_resamples=args.bootstrap_resamples, seed=20261223)})
                        boot_rows.append({"dataset": f"IR_val600_{reg_lbl}", "unit": "image_600", "metric": "F1_50", **_pfb(ta, fa, fna, tb, fb, fnb, num_resamples=args.bootstrap_resamples, seed=20261223)})
            # Small-target Q1 recall bootstrap
            q1_edge = ir_size_edges[0]
            q1_gt_map = {iid: [g for g in i_va_gt[iid] if max(1.0, (g.box[2] - g.box[0]) * (g.box[3] - g.box[1])) <= q1_edge] for iid in i_va_ids}
            q1_ids = [iid for iid in i_va_ids if q1_gt_map[iid]]
            ta_q, _, _, ga_q = _s11_3._per_image_counts_at_iou(q1_ids, q1_gt_map, ir_preds_ind["vits16_web"], float(vits_sels["0.425"]["score_threshold"]), 0.50)
            tb_q, _, _, gb_q = _s11_3._per_image_counts_at_iou(q1_ids, q1_gt_map, ir_preds_ind["convnext_tiny_web"], float(cnx_sels["0.425"]["score_threshold"]), 0.50)
            boot_rows.append({"dataset": "IR_val600_Q1_smallest", "unit": f"image_{len(q1_ids)}", "metric": "R50_Q1", **_prb(ta_q, ga_q, tb_q, gb_q, num_resamples=args.bootstrap_resamples, seed=20261223)})

            # AOS MR-25 LOSO bootstrap (both n=30 viewpoint & n=6 scene-cluster)
            pos_vps = [v for v in vp_list if not v["is_empty"]]
            gt_vp_map = {v["vp_id"]: v["gts"] for v in vp_list}
            tva, fva, gva, tvb, fvb, gvb = [], [], [], [], [], []
            sc_map_a: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
            sc_map_b: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
            for v in pos_vps:
                vid, sc = v["vp_id"], v["scene"]
                ta, fa, _, ga = _s11_3._per_image_counts_at_iou([vid], gt_vp_map, aos_preds_mr25["vits16_web"], aos_loso_thrs["vits16_web"][sc], 0.25)
                tb, fb, _, gb = _s11_3._per_image_counts_at_iou([vid], gt_vp_map, aos_preds_mr25["convnext_tiny_web"], aos_loso_thrs["convnext_tiny_web"][sc], 0.25)
                tva.append(ta[0]); fva.append(fa[0]); gva.append(ga[0])
                tvb.append(tb[0]); fvb.append(fb[0]); gvb.append(gb[0])
                sc_map_a[sc][0] += ta[0]; sc_map_a[sc][1] += fa[0]; sc_map_a[sc][2] += ga[0]; sc_map_a[sc][3] += 1.0
                sc_map_b[sc][0] += tb[0]; sc_map_b[sc][1] += fb[0]; sc_map_b[sc][2] += gb[0]; sc_map_b[sc][3] += 1.0
            boot_rows.append({"dataset": "AOS_MR25_LOSO", "unit": "vp_30", "metric": "R25", **_prb(tva, gva, tvb, gvb, num_resamples=args.bootstrap_resamples, seed=20261223)})
            boot_rows.append({"dataset": "AOS_MR25_LOSO", "unit": "vp_30", "metric": "FP25_img", **_prb(fva, np.ones(len(fva)), fvb, np.ones(len(fvb)), num_resamples=args.bootstrap_resamples, seed=20261223)})
            scs = sorted(sc_map_a.keys())
            boot_rows.append({"dataset": "AOS_MR25_LOSO", "unit": "scene_6", "metric": "R25", **_prb([sc_map_a[s][0] for s in scs], [sc_map_a[s][2] for s in scs], [sc_map_b[s][0] for s in scs], [sc_map_b[s][2] for s in scs], num_resamples=args.bootstrap_resamples, seed=20261223)})
            boot_rows.append({"dataset": "AOS_MR25_LOSO", "unit": "scene_6", "metric": "FP25_img", **_prb([sc_map_a[s][1] for s in scs], [sc_map_a[s][3] for s in scs], [sc_map_b[s][1] for s in scs], [sc_map_b[s][3] for s in scs], num_resamples=args.bootstrap_resamples, seed=20261223)})

            # Hierarchical feature analysis (IR 60 strat + AOS 30 pos vps)
            feat_rows: list[dict[str, Any]] = []
            cka_rows: list[dict[str, Any]] = []
            vits_model.to(device).eval()
            cnx_model.to(device).eval()

            def _build_fg_mask(gts: list[Any], sw: int, sh: int, gh: int, gw: int) -> np.ndarray:
                mk = np.zeros((gh, gw), dtype=bool)
                for g in gts:
                    x1, y1, x2, y2 = g.box
                    mk[max(0, int(y1 * gh // sh)):min(gh, max(1, int(math.ceil(y2 * gh / sh)))), max(0, int(x1 * gw // sw)):min(gw, max(1, int(math.ceil(x2 * gw / sw))))] = True
                return mk.ravel()

            s_idx_ir = np.linspace(0, len(i_va_i) - 1, 60, dtype=int)
            ir_sub_imgs = i_va_i[s_idx_ir]
            ir_sub_items = [{"gts": i_va_gt[i_va_meta[i]["image_id"]], "sw": i_va_meta[i]["source_size"][0], "sh": i_va_meta[i]["source_size"][1]} for i in s_idx_ir]

            aos_sub_imgs = np.empty((len(pos_vps), 3, 256, 320), dtype=np.float32)
            for idx, v in enumerate(pos_vps):
                u8 = frame_uint8[f"{v['scene']}:{v['ref_idx']:04d}"]
                g = np.asarray(Image.fromarray(u8, mode="L").resize((320, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                aos_sub_imgs[idx] = np.stack([g, g, g], axis=0)
            aos_sub_items = [{"gts": v["gts"], "sw": 512, "sh": 512} for v in pos_vps]

            rng_cka = np.random.default_rng(20261223)
            for ds_lbl, sub_imgs, sub_items in [("IR_val600_strat60", ir_sub_imgs, ir_sub_items), ("AOS_pos_30vp", aos_sub_imgs, aos_sub_items)]:
                vg_list: list[list[torch.Tensor]] = [[], [], [], []]
                cg_list: list[list[torch.Tensor]] = [[], [], [], []]
                with torch.inference_mode():
                    for i0 in range(0, len(sub_imgs), 8):
                        xb = torch.from_numpy(sub_imgs[i0 : i0 + 8]).to(device=device, dtype=torch.float32)
                        gv = vits_model.extract_semantic_grids(xb)
                        gcx = cnx_model.extract_semantic_grids(xb)
                        for s in range(4):
                            vg_list[s].append(gv[s].cpu())
                            cg_list[s].append(gcx[s].cpu())
                fg_16 = np.concatenate([_build_fg_mask(it["gts"], it["sw"], it["sh"], 16, 20) for it in sub_items])
                s_cka = rng_cka.choice(len(fg_16), size=min(1600, len(fg_16)), replace=False)
                for s in range(4):
                    tv = torch.cat(vg_list[s], dim=0)
                    tc = torch.cat(cg_list[s], dim=0)
                    gh_c, gw_c = int(tc.shape[-2]), int(tc.shape[-1])
                    fg_nat_c = np.concatenate([_build_fg_mask(it["gts"], it["sw"], it["sh"], gh_c, gw_c) for it in sub_items])
                    # Native separation
                    fm_v = tv.permute(0, 2, 3, 1).reshape(-1, tv.shape[1]).numpy()
                    fm_c_nat = tc.permute(0, 2, 3, 1).reshape(-1, tc.shape[1]).numpy()
                    sv = _ppbs(fm_v, fg_16)
                    sc_nat = _ppbs(fm_c_nat, fg_nat_c)
                    feat_rows.append({"dataset": ds_lbl, "backbone": "vits16_web", "stage_idx": s + 1, "grid_mode": "native", "grid_hw": "16x20", "channels": int(tv.shape[1]), "centroid_auroc": round(sv["centroid_auroc"], 4), "fg_bg_cos_dist": round(sv["fg_bg_centroid_cos_dist"], 4)})
                    feat_rows.append({"dataset": ds_lbl, "backbone": "convnext_tiny_web", "stage_idx": s + 1, "grid_mode": "native", "grid_hw": f"{gh_c}x{gw_c}", "channels": int(tc.shape[1]), "centroid_auroc": round(sc_nat["centroid_auroc"], 4), "fg_bg_cos_dist": round(sc_nat["fg_bg_centroid_cos_dist"], 4)})
                    # Pooled 16x20 comparison + Linear CKA
                    tc_16 = _F.interpolate(tc, size=(16, 20), mode="bilinear", align_corners=False) if (gh_c, gw_c) != (16, 20) else tc
                    fm_c_16 = tc_16.permute(0, 2, 3, 1).reshape(-1, tc_16.shape[1]).numpy()
                    sc_16 = _ppbs(fm_c_16, fg_16)
                    feat_rows.append({"dataset": ds_lbl, "backbone": "convnext_tiny_web", "stage_idx": s + 1, "grid_mode": "pooled_16x20", "grid_hw": "16x20", "channels": int(tc_16.shape[1]), "centroid_auroc": round(sc_16["centroid_auroc"], 4), "fg_bg_cos_dist": round(sc_16["fg_bg_centroid_cos_dist"], 4)})
                    cka_rows.append({"dataset": ds_lbl, "stage_idx": s + 1, "linear_cka_16x20": round(_lcka(fm_v[s_cka], fm_c_16[s_cka]), 4)})

            # Target-size GT-box probability activation (IR val600 + AOS pos_30vp)
            ir_act_items = [{"key": str(m["image_id"]), "gts": i_va_gt[m["image_id"]], "source_size": m["source_size"]} for m in i_va_meta]
            aos_act_items = [{"key": f"{v['scene']}:{v['ref_idx']:04d}", "gts": v["gts"], "source_size": (512, 512)} for v in pos_vps]
            act_rows = (
                _compute_gt_box_activation({str(r["image_id"]): r["prob"] for r in vits_val_probs}, ir_act_items, "vits16_web", "IR_val600")
                + _compute_gt_box_activation({str(r["image_id"]): r["prob"] for r in cnx_val_probs}, ir_act_items, "convnext_tiny_web", "IR_val600")
                + _compute_gt_box_activation(vits_aos_src, aos_act_items, "vits16_web", "AOS_pos_30vp")
                + _compute_gt_box_activation(cnx_aos_src, aos_act_items, "convnext_tiny_web", "AOS_pos_30vp")
            )

            # Empty-forest vegetation clutter (F8, F10 single-view)
            veg_rows: list[dict[str, Any]] = []
            for mk, sp_map in [("vits16_web", vits_aos_src), ("convnext_tiny_web", cnx_aos_src)]:
                for sc in ("F8", "F10"):
                    svps = [v for v in vp_list if v["scene"] == sc]
                    px30, c64, c32 = [], [], []
                    for v in svps:
                        pr = sp_map[f"{sc}:{v['ref_idx']:04d}"]
                        px30.append(float((pr >= 0.30).mean()))
                        comps = _comps(pr >= 0.30)
                        c64.append(sum(1 for c in comps if len(c) >= 64))
                        c32.append(sum(1 for c in comps if len(c) >= 32))
                    veg_rows.append({
                        "model_key": mk, "scene": sc,
                        "frac_px_ge_030": round(float(np.mean(px30)), 5),
                        "comp_ge64_per_img_030": round(float(np.mean(c64)), 2),
                        "comp_ge32_per_img_030": round(float(np.mean(c32)), 2),
                    })

            # [6/7] Figures & Cumulative 39-sheet Workbook
            print("[6/7] Generating 8 figures & cumulative 39-sheet publication workbook...", flush=True)
            gallery_items = []
            for sc, lbl in [("O2", "AOS O2 (Pos)"), ("O6", "AOS O6 (Hard Val)")]:
                vx = next(v for v in vp_list if v["scene"] == sc)
                fk = f"{sc}:{vx['ref_idx']:04d}"
                u8 = np.asarray(Image.fromarray(frame_uint8[fk], mode="L").resize((320, 256), Image.Resampling.BILINEAR))
                gallery_items.append({
                    "title": lbl, "img": u8,
                    "gt_boxes": [[g.box[0] * 320 / 512, g.box[1] * 256 / 512, g.box[2] * 320 / 512, g.box[3] * 256 / 512] for g in vx["gts"]],
                    "prob_vits": vits_aos_src[fk], "prob_cnx": cnx_aos_src[fk],
                })
            # Failure/empty items: 1 IR image where models disagree most + 1 AOS F8 empty scene
            disagree_idx, best_d = 0, -1.0
            for idx, m in enumerate(i_va_meta):
                d = float(np.abs(cnx_val_probs[idx]["prob"] - vits_val_probs[idx]["prob"]).mean())
                if d > best_d:
                    best_d, disagree_idx = d, idx
            dm = i_va_meta[disagree_idx]; dsw, dsh = dm["source_size"]
            ir_gray = (i_va_i[disagree_idx, 0] * 255.0).clip(0, 255).astype(np.uint8)
            vf8 = next(v for v in vp_list if v["scene"] == "F8")
            fk8 = f"F8:{vf8['ref_idx']:04d}"
            u8_f8 = np.asarray(Image.fromarray(frame_uint8[fk8], mode="L").resize((320, 256), Image.Resampling.BILINEAR))
            failure_items = [
                {
                    "title": f"IR Max-Diff\n(id={dm['image_id']})", "img": ir_gray,
                    "gt_boxes": [[g.box[0] * 320 / dsw, g.box[1] * 256 / dsh, g.box[2] * 320 / dsw, g.box[3] * 256 / dsh] for g in i_va_gt[dm["image_id"]]],
                    "prob_vits": vits_val_probs[disagree_idx]["prob"], "prob_cnx": cnx_val_probs[disagree_idx]["prob"],
                },
                {
                    "title": "AOS F8 (Empty)\nClutter Check", "img": u8_f8,
                    "gt_boxes": [], "prob_vits": vits_aos_src[fk8], "prob_cnx": cnx_aos_src[fk8],
                },
            ]

            fig_names = _generate_figures(
                out_dir / "figures",
                train_hist or [{"epoch": 1, "train_loss": 0.0, "cal_pseudo_loss": 0.0, "cal_pseudo_dice": 0.85}],
                ir_rows, ir_break_rows, ir_size_rows, froc_data,
                aos_summary_rows, aos_scene_rows, veg_rows,
                feat_rows, cka_rows, act_rows, gallery_items, failure_items,
            )

            eff_rows = [
                {
                    "model_key": "vits16_web", "model_id": spec_vits.model_id,
                    "pretraining": spec_vits.pretraining_corpus,
                    "backbone_sha256": vits_cache["safetensors_sha256"],
                    "trainable_ckpt_sha256": vits_ckpt_sha,
                    "frozen_params": vits_meta["parameter_counts"]["frozen_backbone_params"],
                    "trainable_params": vits_tp,
                    "semantic_proj_params": vits_meta["parameter_counts"]["semantic_projection_params"],
                    "mps_fwd_ms_img_b1": vits_lat["ms_per_img"], "mps_fwd_fps_b1": vits_lat["fps"],
                    "mps_peak_mib": vits_lat["peak_device_mib"],
                    "train_seconds_10ep": 172.73,
                    "aos_cache_ms_img": vits_aos_meta["ms_per_image"],
                },
                {
                    "model_key": "convnext_tiny_web", "model_id": spec_cnx.model_id,
                    "pretraining": spec_cnx.pretraining_corpus,
                    "backbone_sha256": cnx_meta["safetensors_sha256"],
                    "trainable_ckpt_sha256": cnx_ckpt_sha,
                    "frozen_params": cnx_meta["parameter_counts"]["frozen_backbone_params"],
                    "trainable_params": cnx_tp,
                    "semantic_proj_params": cnx_meta["parameter_counts"]["semantic_projection_params"],
                    "mps_fwd_ms_img_b1": cnx_lat["ms_per_img"], "mps_fwd_fps_b1": cnx_lat["fps"],
                    "mps_peak_mib": cnx_lat["peak_device_mib"],
                    "train_seconds_10ep": round(train_sec, 2),
                    "aos_cache_ms_img": cnx_aos_meta["ms_per_image"],
                },
            ]

            n_sheets = _build_cumulative_wb(
                args.workbook_in, args.workbook_out,
                {
                    "S11_5_Specs_Eff": eff_rows,
                    "S11_5_IR_Train": train_hist or [{"note": "reused_saved_checkpoint"}],
                    "S11_5_IR_Val600": ir_rows,
                    "S11_5_IR_Break": ir_break_rows,
                    "S11_5_IR_Small": ir_size_rows,
                    "S11_5_AOS_MR25": aos_summary_rows,
                    "S11_5_AOS_LOSO": aos_loso_rows,
                    "S11_5_AOS_Scene": aos_scene_rows,
                    "S11_5_Bootstrap": boot_rows,
                    "S11_5_Features": feat_rows + [{"dataset": "---CKA---"}] + cka_rows + [{"dataset": "---ACT---"}] + act_rows + [{"dataset": "---VEG---"}] + veg_rows,
                },
            )
            wb115_sha = _compute_file_sha(args.workbook_out)

            # [7/7] Export sanitized CSVs (Unix LF) + JSON + online W&B tables
            print("[7/7] Exporting sanitized repo summaries & online W&B tables...", flush=True)
            _write_csv(repo_stage_dir / "checkpoint_and_efficiency_inventory.csv", eff_rows)
            if train_hist:
                _write_csv(repo_stage_dir / "ir_training_history_convnext.csv", train_hist)
            _write_csv(repo_stage_dir / "ir_val600_comparison.csv", ir_rows)
            _write_csv(repo_stage_dir / "ir_val600_visibility_pose_seq.csv", ir_break_rows)
            _write_csv(repo_stage_dir / "ir_val600_small_target_quartiles.csv", ir_size_rows)
            _write_csv(repo_stage_dir / "aos_summary.csv", aos_summary_rows)
            _write_csv(repo_stage_dir / "aos_all_arms.csv", aos_all_rows)
            _write_csv(repo_stage_dir / "aos_loso.csv", aos_loso_rows)
            _write_csv(repo_stage_dir / "aos_per_scene.csv", aos_scene_rows)
            _write_csv(repo_stage_dir / "paired_bootstrap_ci.csv", boot_rows)
            _write_csv(repo_stage_dir / "feature_person_bg_separation.csv", feat_rows)
            _write_csv(repo_stage_dir / "feature_linear_cka.csv", cka_rows)
            _write_csv(repo_stage_dir / "feature_target_activation.csv", act_rows)
            _write_csv(repo_stage_dir / "empty_forest_vegetation_fp.csv", veg_rows)

            def _lt(nm: str, rs: list[dict[str, Any]]) -> Any:
                ks = list(rs[0].keys())
                return tracker.log_table(nm, columns=ks, rows=[[r.get(k) for k in ks] for r in rs])

            t_ir = _lt("stage11_5_ir_val600", ir_rows)
            t_aos = _lt("stage11_5_aos_summary", aos_summary_rows)
            _lt("stage11_5_paired_bootstrap", boot_rows)
            _lt("stage11_5_efficiency", eff_rows)
            tracker.log_native_bar("s11_5_ir_ap75", t_ir, label="display", value="AP75", title="Stage 11.5 IR val600 AP75")
            tracker.log_native_bar("s11_5_aos_froc25", t_aos, label="display_label", value="FROC25_0425", title="Stage 11.5 AOS MR-25 FROC25")

            total_sec = round(time.perf_counter() - t0, 2)
            ra_ir = next(r for r in ir_rows if r["model_key"] == "vits16_web" and r["regime"] == "cal_hpo_0.425")
            rb_ir = next(r for r in ir_rows if r["model_key"] == "convnext_tiny_web" and r["regime"] == "cal_hpo_0.425")
            ra_aos = next(r for r in aos_summary_rows if r["model_key"] == "vits16_web")
            rb_aos = next(r for r in aos_summary_rows if r["model_key"] == "convnext_tiny_web")

            summary = {
                "stage": "11.5",
                "experiment_id": "publication_stage_11_5_vit_vs_convnext",
                "status": "completed_awaiting_approval",
                "vits_web_backbone_sha256": vits_cache["safetensors_sha256"],
                "vits_web_ckpt_sha256": vits_ckpt_sha,
                "convnext_tiny_backbone_sha256": cnx_meta["safetensors_sha256"],
                "convnext_tiny_ckpt_sha256": cnx_ckpt_sha,
                "vits_trainable_params": vits_tp,
                "convnext_trainable_params": cnx_tp,
                "online_vs_cached_max_abs_diff": eq_diff,
                "protected_ir_test_accessed": False,
                "protected_aos_test_accessed": False,
                "stage_11_6_executed": False,
                "preserved_116sheet_workbook_sha256": wb116_sha,
                "preserved_stage11_2_workbook_sha256": wb112_sha,
                "preserved_stage11_3_workbook_sha256": wb113_sha,
                "preserved_stage11_4_workbook_sha256": wb114_sha,
                "cumulative_workbook_name": args.workbook_out.name,
                "cumulative_workbook_sheets": n_sheets,
                "cumulative_workbook_sha256": wb115_sha,
                "ir_key_results": {"vits16_web": ra_ir, "convnext_tiny_web": rb_ir},
                "aos_key_results": {"vits16_web": ra_aos, "convnext_tiny_web": rb_aos},
                "efficiency": eff_rows,
                "figures": fig_names,
                "runtime_seconds": total_sec,
                "wandb": {"run_id": tracker.run_id, "run_url": tracker.run_url},
            }
            (repo_stage_dir / "stage_11_5_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            (out_dir / "aggregate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

            tracker.update_summary({
                "convnext_tiny_ckpt_sha256": cnx_ckpt_sha,
                "cumulative_workbook_sheets": n_sheets,
                "ir/vits_AP75": ra_ir["AP75"],
                "ir/convnext_AP75": rb_ir["AP75"],
                "ir/vits_R50": ra_ir["R50"],
                "ir/convnext_R50": rb_ir["R50"],
                "aos/vits_FROC25": ra_aos["FROC25_0425"],
                "aos/convnext_FROC25": rb_aos["FROC25_0425"],
                "aos/vits_LOSO_R25": ra_aos["LOSO_R25"],
                "aos/convnext_LOSO_R25": rb_aos["LOSO_R25"],
                "runtime_seconds": total_sec,
            })
            print(f"[Stage 11.5] COMPLETE in {total_sec:.1f}s | wb={n_sheets} sheets ({wb115_sha[:12]}...) | W&B: {tracker.run_url}", flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    finally:
        gc.collect()
        tracker.finish()


if __name__ == "__main__":
    main()
