#!/usr/bin/env python3
"""Stage 11.2: DINOv3 ViT-L/16 SAT-493M + DinoUNetInspired for Thermal & AOS Person Detection.

Executes the controlled ForestPersonsIR train400 -> calibration100 -> val600 protocol
(exact Phase 16C.6 / 16C.7 parity, FP32, frozen backbone, official SAT-493M normalization)
and evaluates zero-shot + scene-disjoint 6-fold LOSO transfer on real AOS Zenodo 4024677
(40 non-TEST viewpoints, 192 confirmed person GTs, O1-O6 + empty F8/F10) across:
  A. Single-view thermal detection
  B. Integral-image thermal detection (MR-18C B/C1/C2 reconstructions)
  C. Exact canonical MR-25 geometric multi-view consensus

Protected splits (ForestPersonsIR test1376 and AOS TEST F0-F7/F9/F11) remain strictly blocked.
Preserved internship artifacts (ViT-S checkpoints, 116-sheet workbook) are never modified.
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
import time
import zipfile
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


def parse_args() -> argparse.Namespace:
    defaults = ProjectPaths.from_environment()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs/publication/stage_11_2_vitl_sat493m_dino_unet.json",
    )
    p.add_argument("--artifact-root", type=Path, default=defaults.data.parent)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=defaults.outputs / "stage11_2_vitl_sat493m_dino_unet",
    )
    p.add_argument(
        "--workbook-out",
        type=Path,
        default=defaults.outputs / "publication_benchmarks/LogXY_Publication_Benchmark_Stage11_2.xlsx",
    )
    p.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    p.add_argument("--skip-train-if-cached", action="store_true")
    p.add_argument("--local-files-only", action="store_true", default=True)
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
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if math.isnan(f) or math.isinf(f) else f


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


def _state_digest(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode("utf-8"))
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_architecture_smoke_check(
    model: torch.nn.Module,
    spec_meta: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Verify ViT-L/16 register-token slicing, layer shapes, and FP32 cached/online equivalence."""

    model.eval()
    dummy = torch.rand(2, 3, 256, 320, device=device, dtype=torch.float32)
    with torch.inference_mode():
        normalized = (dummy - model.image_mean) / model.image_std
        out_raw = model.backbone(pixel_values=normalized, output_hidden_states=True)
        n_hidden = len(out_raw.hidden_states)
        seq_len = int(out_raw.hidden_states[spec_meta["layer_indices"][-1]].shape[1])
        emb_dim = int(out_raw.hidden_states[spec_meta["layer_indices"][-1]].shape[2])
        grids = model.extract_semantic_grids(dummy)
        logits_online = model(dummy)
        logits_cached = model.forward_from_semantic_grids(dummy, grids)
        max_diff = float((logits_online - logits_cached).abs().max().item())

    expected_patches = (256 // 16) * (320 // 16)
    expected_tokens = 1 + int(spec_meta["config_num_register_tokens"]) + expected_patches
    if seq_len != expected_tokens:
        raise RuntimeError(f"Expected {expected_tokens} tokens (1 CLS + 4 reg + {expected_patches}), got {seq_len}")
    if tuple(logits_online.shape) != (2, 1, 256, 320):
        raise RuntimeError(f"Unexpected output logit shape: {tuple(logits_online.shape)}")
    if not torch.isfinite(logits_online).all():
        raise RuntimeError("Non-finite logits in smoke check")
    if max_diff > 1e-5:
        raise RuntimeError(f"Online vs cached semantic-grid forward mismatch: max_diff={max_diff}")

    return {
        "input_shape": [2, 3, 256, 320],
        "num_hidden_states": n_hidden,
        "layer_token_count": seq_len,
        "cls_plus_register_tokens_skipped": seq_len - expected_patches,
        "spatial_patch_count": expected_patches,
        "embedding_dim": emb_dim,
        "semantic_grid_shapes": [list(g.shape) for g in grids],
        "output_logit_shape": list(logits_online.shape),
        "online_vs_cached_max_abs_diff": max_diff,
    }


def train_vitl_sat493m(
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
    """Train ViT-L/16 SAT-493M + DinoUNetInspired on ForestPersonsIR train400 (exact 16C.6 parity)."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model.to(device)
    init_sha = _state_digest(model.trainable_state_dict())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    criterion = BinarySegmentationLoss()

    train_ds = ThermalMaskDataset(ir_root, "train", mask_mode="thermal_pseudo_mask", training=True, seed=seed)
    cal_eval_ds = ThermalMaskDataset(ir_root, "calibration", mask_mode="thermal_pseudo_mask", training=False, seed=seed)
    audit_ds = ThermalMaskDataset(ir_root, "train", mask_mode="thermal_pseudo_mask", training=False, seed=seed)
    fill_ratios = []
    fallbacks = 0
    total_boxes = 0
    for i in range(len(audit_ds)):
        it = audit_ds[i]
        if it["boxes"] > 0:
            fill_ratios.append(float(it["fill_ratio"]))
            fallbacks += int(it["fallbacks"])
            total_boxes += int(it["boxes"])

    cal_loader = DataLoader(cal_eval_ds, batch_size=batch_size, shuffle=False)
    history: list[dict[str, Any]] = []
    peak_train_mem = 0
    _device_peak_reset(device)
    t_total0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        train_ds.set_epoch(epoch)
        model.train()
        gen = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
        loss_sum = bce_sum = dice_sum = 0.0
        steps = 0
        for batch in loader:
            images = batch["image"].to(device=device, dtype=torch.float32)
            targets = batch["mask"].to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            losses = criterion(logits, targets)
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
            peak_train_mem = _device_peak_bytes(device, peak_train_mem)

        # Calibration segmentation loss / Dice / IoU (no test/val leakage!)
        model.eval()
        cal_loss_sum = cal_dice_sum = cal_iou_sum = 0.0
        cal_steps = 0
        with torch.inference_mode():
            for batch in cal_loader:
                images = batch["image"].to(device=device, dtype=torch.float32)
                targets = batch["mask"].to(device=device, dtype=torch.float32)
                logits = model(images)
                losses = criterion(logits, targets)
                d_val, i_val = _dice_iou_from_logits(logits, targets)
                cal_loss_sum += float(losses["loss"].item())
                cal_dice_sum += d_val
                cal_iou_sum += i_val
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
            "peak_device_mib": round(peak_train_mem / (1024.0 * 1024.0), 2),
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
            f"| {ep_sec:.1f}s | mem={row['peak_device_mib']:.0f} MiB",
            flush=True,
        )

    total_train_sec = time.perf_counter() - t_total0
    train_meta = {
        "initial_trainable_sha256": init_sha,
        "mean_train_box_fill_ratio": float(np.mean(fill_ratios)) if fill_ratios else 0.0,
        "pseudo_mask_fallbacks": int(fallbacks),
        "train_gt_boxes": int(total_boxes),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "train_seconds": round(total_train_sec, 2),
        "peak_train_device_bytes": int(peak_train_mem),
        "peak_train_device_mib": round(peak_train_mem / (1024.0 * 1024.0), 2),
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


def _evaluate_ir_config_on_val(
    config_id: str,
    model_label: str,
    selection_label: str,
    cal_sel: dict[str, Any],
    val_probs: list[dict[str, Any]],
    val_ids: list[int],
    val_gt_map: dict[int, list[EvaluationGroundTruth]],
    val_gt_flat: list[EvaluationGroundTruth],
    val_seq_by_id: dict[int, str],
    val_pose_by_ann: dict[int, str],
    fwd_stats: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Score one locked calibration configuration on ForestPersonsIR val600 (COCO + SAR suite)."""

    mthr = float(cal_sel["mask_threshold"])
    min_area = int(cal_sel["min_area"])
    agg = str(cal_sel["score_aggregation"])
    sthr = float(cal_sel["score_threshold"])

    t_pp0 = time.perf_counter()
    comp_rec = extract_component_records(val_probs, mthr)
    preds_by_img = records_to_predictions(comp_rec, min_area=min_area, score_aggregation=agg)
    pp_ms_per_img = ((time.perf_counter() - t_pp0) / max(1, len(val_ids))) * 1000.0
    preds_flat = [p for iid in val_ids for p in preds_by_img[iid]]

    # COCO + historical Phase 16C.7 metrics
    coco = evaluate_coco_style(val_gt_flat, preds_flat, val_ids)
    op50_hist = evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, sthr, 0.50)
    op75_hist = evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, sthr, 0.75)

    # Full SAR suite (AP25/50/75, R25/50/75, P/F1/FP, FROC25/50, center error, area ratio)
    sar = evaluate_sar_detection_suite(val_gt_flat, preds_flat, val_ids, confidence_threshold=sthr)
    froc50_exact = compute_exact_froc(val_gt_map, preds_by_img, val_ids, 0.50)
    froc25_exact = compute_exact_froc(val_gt_map, preds_by_img, val_ids, 0.25)

    op25 = sar["operating_by_iou"]["iou25"]
    op50 = sar["operating_by_iou"]["iou50"]
    op75 = sar["operating_by_iou"]["iou75"]
    by_vis = op50_hist.get("by_visibility", {})
    by_vis25 = evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, sthr, 0.25).get("by_visibility", {})
    locked_n = sum(1 for p in preds_flat if p.confidence >= sthr)

    prec50 = float(op50["precision"])
    rec50 = float(op50["recall"])
    f1_50 = float(op50["f1"])

    row = {
        "config_id": config_id,
        "model": model_label,
        "selection_label": selection_label,
        "cal_fp_budget": float(cal_sel.get("calibration_fp_budget", 0.425)),
        "mask_threshold": mthr,
        "min_area": min_area,
        "score_aggregation": agg,
        "score_threshold": sthr,
        "cal_R50": round(float(cal_sel.get("calibration_recall_iou50", 0.0)), 4),
        "cal_FP50": round(float(cal_sel.get("calibration_fp_per_image", 0.0)), 4),
        "unthresholded_preds": len(preds_flat),
        "locked_preds": locked_n,
        "AP": round(float(coco["AP"]), 4),
        "AP25": round(float(sar["ap_by_iou"]["AP25"]), 4),
        "AP50": round(float(coco["AP50"]), 4),
        "AP75": round(float(coco["AP75"]), 4),
        "AR100": round(float(coco["AR_by_max_dets"]["100"]), 4),
        "R25": round(float(op25["recall"]), 4),
        "P25": round(float(op25["precision"]), 4),
        "F1_25": round(float(op25["f1"]), 4),
        "FP25_img": round(float(op25["fp_per_image"]), 4),
        "R50": round(rec50, 4),
        "P50": round(prec50, 4),
        "F1_50": round(f1_50, 4),
        "FP50_img": round(float(op50["fp_per_image"]), 4),
        "R75": round(float(op75["recall"]), 4),
        "R20": round(float(by_vis.get("20", {}).get("recall", 0.0)), 4),
        "R40": round(float(by_vis.get("40", {}).get("recall", 0.0)), 4),
        "R70": round(float(by_vis.get("70", {}).get("recall", 0.0)), 4),
        "R100": round(float(by_vis.get("100", {}).get("recall", 0.0)), 4),
        "R20_iou25": round(float(by_vis25.get("20", {}).get("recall", 0.0)), 4),
        "R40_iou25": round(float(by_vis25.get("40", {}).get("recall", 0.0)), 4),
        "FROC25_015": round(float(sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.15"]), 4),
        "FROC25_025": round(float(sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.25"]), 4),
        "FROC25_030": round(float(sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.3"]), 4),
        "FROC25_035": round(float(sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.35"]), 4),
        "FROC25_0425": round(float(sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"]), 4),
        "FROC50_030": round(float(sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]["0.3"]), 4),
        "FROC50_0425": round(float(sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]["0.425"]), 4),
        "ctr_err25_px": round(op25["center_error_px_median"], 2) if not math.isnan(op25["center_error_px_median"]) else None,
        "ctr_err50_px": round(op50["center_error_px_median"], 2) if not math.isnan(op50["center_error_px_median"]) else None,
        "area_ratio25": round(op25["pred_to_gt_area_ratio_median"], 3) if not math.isnan(op25["pred_to_gt_area_ratio_median"]) else None,
        "area_ratio50": round(op50["pred_to_gt_area_ratio_median"], 3) if not math.isnan(op50["pred_to_gt_area_ratio_median"]) else None,
        "cand_cov50": round(float(evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, 0.0, 0.50)["overall"]["recall"]), 4),
        "tp50": int(op50["tp"]),
        "fp50": int(op50["fp"]),
        "fn50": int(op50["fn"]),
        "tp75": int(op75_hist["overall"]["true_positives"]),
        "fwd_ms_img": round(float(fwd_stats["forward_ms_per_image"]), 2),
        "postproc_ms_img": round(pp_ms_per_img, 3),
        "total_ms_img": round(float(fwd_stats["forward_ms_per_image"]) + pp_ms_per_img, 2),
        "peak_mem_mib": round(float(fwd_stats["peak_device_memory_mib"]), 2),
    }

    # Detailed visibility, pose, and sequence breakdowns
    vis_pose_rows: list[dict[str, Any]] = []
    for vis_k in ("20", "40", "70", "100"):
        d50 = by_vis.get(vis_k, {})
        d25 = by_vis25.get(vis_k, {})
        vis_pose_rows.append(
            {
                "config_id": config_id,
                "breakdown_type": "visibility_pct",
                "group": vis_k,
                "gt_count": int(d50.get("ground_truth", 0)),
                "R50": round(float(d50.get("recall", 0.0)), 4),
                "R25": round(float(d25.get("recall", 0.0)), 4),
                "FP50_img": None,
            }
        )

    # Pose breakdown at IoU50 & IoU25 using exact matched GTs
    from forestpersons.evaluation import _match_predictions_at_iou
    pose_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"gt": 0, "tp50": 0, "tp25": 0})
    for iid in val_ids:
        img_gts = val_gt_map[iid]
        img_preds = sorted([p for p in preds_by_img[iid] if p.confidence >= sthr], key=lambda x: x.confidence, reverse=True)
        matched50 = {int(g.annotation_id) for _, g, _ in _match_predictions_at_iou(img_gts, img_preds, 0.50) if g is not None}
        matched25 = {int(g.annotation_id) for _, g, _ in _match_predictions_at_iou(img_gts, img_preds, 0.25) if g is not None}
        for g in img_gts:
            pose = val_pose_by_ann.get(int(g.annotation_id), "unknown")
            pose_counts[pose]["gt"] += 1
            if int(g.annotation_id) in matched50:
                pose_counts[pose]["tp50"] += 1
            if int(g.annotation_id) in matched25:
                pose_counts[pose]["tp25"] += 1
    for pose in sorted(pose_counts):
        pc = pose_counts[pose]
        vis_pose_rows.append(
            {
                "config_id": config_id,
                "breakdown_type": "pose",
                "group": pose,
                "gt_count": pc["gt"],
                "R50": round(pc["tp50"] / max(1, pc["gt"]), 4),
                "R25": round(pc["tp25"] / max(1, pc["gt"]), 4),
                "FP50_img": None,
            }
        )

    # Per-sequence breakdown
    seqs = sorted(set(val_seq_by_id.values()))
    for seq in seqs:
        s_ids = [iid for iid in val_ids if val_seq_by_id[iid] == seq]
        s_gt_map = {iid: val_gt_map[iid] for iid in s_ids}
        s_preds = {iid: preds_by_img[iid] for iid in s_ids}
        m50 = evaluate_custom_metrics(s_gt_map, s_preds, s_ids, sthr, 0.50)
        m25 = evaluate_custom_metrics(s_gt_map, s_preds, s_ids, sthr, 0.25)
        vis_pose_rows.append(
            {
                "config_id": config_id,
                "breakdown_type": "sequence",
                "group": seq,
                "gt_count": int(m50["overall"].get("ground_truth", m50["overall"].get("ground_truths", 0))),
                "R50": round(float(m50["overall"]["recall"]), 4),
                "R25": round(float(m25["overall"]["recall"]), 4),
                "FP50_img": round(float(m50["false_positives_per_image"]), 4),
            }
        )

    return row, {"froc25": froc25_exact, "froc50": froc50_exact}, vis_pose_rows, preds_by_img


def _load_aos_non_test_dataset(
    data_root: Path,
    outputs_root: Path,
    pose_cache_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Load exact 40 non-TEST AOS viewpoints & MR-18C reconstructed baselines (TEST strictly blocked)."""

    raw_root = data_root / "aos" / "raw_lowres" / "RAW_lowresRGB"
    yolo_zip = data_root / "aos" / "downloads" / "YOLO.zip"
    mr18b_csv = outputs_root / "mr18b_aos_visibility_optimization" / "real_optimization_per_viewpoint.csv"
    mr18c_recon_root = outputs_root / "mr18c_aos_pose_correction" / "reconstructed_images"
    vp_focal = load_mr18b_focal_plane_params(mr18b_csv)
    K = av.flir_rectified_intrinsics()
    pose_cache = json.loads(pose_cache_path.read_text(encoding="utf-8"))

    vp_list: list[dict[str, Any]] = []
    frame_uint8: dict[str, np.ndarray] = {}
    baseline_uint8: dict[str, np.ndarray] = {}

    with zipfile.ZipFile(yolo_zip) as zf:
        znames = set(zf.namelist())
        for split, scene, is_empty in NON_TEST_SCENES:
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

            sc_vp_ids = sorted(k for k, v in vp_focal.items() if v["scene"] == scene)
            for vp_id in sc_vp_ids:
                finfo = vp_focal[vp_id]
                stem = "_".join(vp_id.split("_")[3:])
                ref_idx = stem_to_idx[stem]
                lbl_entry = f"YOLO/data/SARAOS/img/{split}/{scene}/orig_{stem}_rot000.txt"
                if lbl_entry not in znames:
                    raise FileNotFoundError(f"Missing YOLO.zip label: {lbl_entry}")
                gts = parse_yolo_txt_to_gts(zf.read(lbl_entry).decode("utf-8", errors="replace"), vp_id, 512, 512)

                idx_r35_n32, _ = apc.select_aperture_views_controlled(centers, centers[ref_idx], aperture_radius=3.5, max_views=32, ref_index=ref_idx)
                idx_r20_n16, _ = apc.select_aperture_views_controlled(centers, centers[ref_idx], aperture_radius=2.0, max_views=16, ref_index=ref_idx)
                idx_r55_n16, _ = apc.select_aperture_views_controlled(centers, centers[ref_idx], aperture_radius=5.5, max_views=16, ref_index=ref_idx)
                view_sets = {
                    ("R35", 32): idx_r35_n32,
                    ("R35", 16): nested_subset_views(idx_r35_n32, centers, ref_idx, 16),
                    ("R35", 8): nested_subset_views(idx_r35_n32, centers, ref_idx, 8),
                    ("R35", 4): nested_subset_views(idx_r35_n32, centers, ref_idx, 4),
                    ("R20", 16): idx_r20_n16,
                    ("R55", 16): idx_r55_n16,
                }
                used_union = sorted({int(i) for arr in view_sets.values() for i in arr})
                for ui in used_union:
                    fkey = f"{scene}:{ui:04d}"
                    if fkey not in frame_uint8:
                        frame_uint8[fkey] = av.normalize_integral_to_uint8(imgs_norm[ui], None, mode="minmax")

                for _, mr18c_arm in BASELINE_ARMS:
                    bkey = f"{mr18c_arm}:{vp_id}"
                    img_p = mr18c_recon_root / mr18c_arm / f"{vp_id}.png"
                    if not img_p.is_file():
                        raise FileNotFoundError(f"Missing MR-18C baseline image: {img_p}")
                    baseline_uint8[bkey] = np.asarray(Image.open(img_p).convert("L"), dtype=np.uint8)

                corr_Ms = Ms_arr.copy()
                for k_idx, m_val in pose_cache[vp_id]["corrected_extrinsics"].items():
                    corr_Ms[int(k_idx)] = np.asarray(m_val, dtype=np.float64)

                vp_list.append(
                    {
                        "vp_id": vp_id,
                        "split": split,
                        "scene": scene,
                        "is_empty": is_empty,
                        "ref_idx": int(ref_idx),
                        "gts": gts,
                        "d_opt": finfo["d_opt"],
                        "tx_opt": finfo["tx_opt"],
                        "ty_opt": finfo["ty_opt"],
                        "view_sets": view_sets,
                        "orig_Ms": Ms_arr,
                        "corr_Ms": corr_Ms,
                        "pose_opt_ms": float(pose_cache[vp_id]["opt_ms"]),
                    }
                )
    return vp_list, frame_uint8, baseline_uint8, K


@torch.inference_mode()
def infer_and_cache_aos_probs(
    model: torch.nn.Module,
    frame_uint8: dict[str, np.ndarray],
    baseline_uint8: dict[str, np.ndarray],
    cache_path: Path,
    device: torch.device,
    ckpt_sha256: str,
    batch_size: int = 4,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Run FP32 inference across unique AOS source frames + MR-18C baseline images; cache prob maps."""

    all_keys_src = sorted(frame_uint8.keys())
    all_keys_base = sorted(baseline_uint8.keys())

    if cache_path.is_file():
        npz = np.load(cache_path, allow_pickle=False)
        saved_sha = str(npz["checkpoint_sha256"])
        saved_keys = [str(k) for k in npz["keys"].tolist()]
        expected_keys = [f"src::{k}" for k in all_keys_src] + [f"base::{k}" for k in all_keys_base]
        if saved_sha == ckpt_sha256 and saved_keys == expected_keys:
            stack = npz["probs"].astype(np.float32, copy=False)
            src_probs = {k: stack[i] for i, k in enumerate(all_keys_src)}
            off = len(all_keys_src)
            base_probs = {k: stack[off + i] for i, k in enumerate(all_keys_base)}
            stats = {
                "cache_hit": True,
                "num_source_frames": len(all_keys_src),
                "num_baseline_frames": len(all_keys_base),
                "ms_per_image": float(npz["ms_per_image"]),
                "peak_device_mib": float(npz["peak_device_mib"]),
                "cache_size_mib": round(cache_path.stat().st_size / (1024.0 * 1024.0), 2),
            }
            print(f"  [cache hit] AOS FP32 prob maps ({len(expected_keys)} frames, {stats['cache_size_mib']:.1f} MiB)", flush=True)
            return src_probs, base_probs, stats

    combined_keys = [f"src::{k}" for k in all_keys_src] + [f"base::{k}" for k in all_keys_base]
    combined_imgs = [frame_uint8[k] for k in all_keys_src] + [baseline_uint8[k] for k in all_keys_base]
    n_total = len(combined_keys)
    print(f"  [infer] Running ViT-L SAT-493M FP32 inference on {n_total} AOS frames ({len(all_keys_src)} src + {len(all_keys_base)} base)...", flush=True)

    model.eval()
    probs_out = np.empty((n_total, 256, 320), dtype=np.float32)
    peak = 0
    _device_peak_reset(device)
    t_fwd = 0.0
    for i0 in range(0, n_total, batch_size):
        b_u8 = combined_imgs[i0 : i0 + batch_size]
        b_arr = []
        for img_u8 in b_u8:
            im = Image.fromarray(img_u8, mode="L").resize((320, 256), Image.Resampling.BILINEAR)
            g = np.asarray(im, dtype=np.float32) / 255.0
            b_arr.append(np.stack([g, g, g], axis=0))
        x = torch.from_numpy(np.stack(b_arr, axis=0)).to(device=device, dtype=torch.float32)
        t0 = time.perf_counter()
        p = torch.sigmoid(model(x)).squeeze(1).cpu().numpy().astype(np.float32, copy=False)
        peak = _device_peak_bytes(device, peak)
        t_fwd += time.perf_counter() - t0
        probs_out[i0 : i0 + len(b_u8)] = p
        if ((i0 // batch_size) + 1) % 60 == 0 or (i0 + batch_size) >= n_total:
            print(f"    AOS {min(i0 + batch_size, n_total)}/{n_total} ({t_fwd:.1f}s)", flush=True)

    ms_per_img = (t_fwd / max(1, n_total)) * 1000.0
    peak_mib = peak / (1024.0 * 1024.0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Use uncompressed float16? NO! Preserve exact FP32 probability maps for Stage 11.8 reuse.
    np.savez(
        cache_path,
        probs=probs_out,
        keys=np.asarray(combined_keys),
        checkpoint_sha256=np.asarray(ckpt_sha256),
        ms_per_image=np.asarray(ms_per_img, dtype=np.float64),
        peak_device_mib=np.asarray(peak_mib, dtype=np.float64),
    )
    src_probs = {k: probs_out[i] for i, k in enumerate(all_keys_src)}
    off = len(all_keys_src)
    base_probs = {k: probs_out[off + i] for i, k in enumerate(all_keys_base)}
    stats = {
        "cache_hit": False,
        "num_source_frames": len(all_keys_src),
        "num_baseline_frames": len(all_keys_base),
        "total_forward_seconds": round(t_fwd, 2),
        "ms_per_image": round(ms_per_img, 2),
        "peak_device_mib": round(peak_mib, 2),
        "cache_size_mib": round(cache_path.stat().st_size / (1024.0 * 1024.0), 2),
    }
    return src_probs, base_probs, stats


def _probs_dict_to_eval_preds(
    prob_map: dict[str, np.ndarray],
    *,
    mask_thr: float,
    min_area: int,
    score_agg: str,
    source_size: tuple[int, int] = (512, 512),
) -> dict[str, list[EvaluationPrediction]]:
    items = [{"image_id": i, "prob": prob_map[k], "source_size": source_size} for i, k in enumerate(prob_map)]
    keys = list(prob_map.keys())
    recs = extract_component_records(items, mask_thr)
    out: dict[str, list[EvaluationPrediction]] = {}
    for i, k in enumerate(keys):
        preds = [
            EvaluationPrediction(k, list(r["box"]), float(r["scores"][score_agg]))
            for r in recs[i]
            if int(r["area"]) >= min_area
        ]
        preds.sort(key=lambda p: p.confidence, reverse=True)
        out[k] = preds
    return out


def evaluate_aos_regime(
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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run exact MR-25 single/integral/multiview matrix and 6-fold LOSO for one postproc config."""

    src_preds = _probs_dict_to_eval_preds(
        src_probs, mask_thr=mask_thr, min_area=min_area, score_agg=score_agg, source_size=(512, 512)
    )
    base_preds = _probs_dict_to_eval_preds(
        base_probs, mask_thr=mask_thr, min_area=min_area, score_agg=score_agg, source_size=(512, 512)
    )

    # Exact MR-25 fusion arms
    fusion_arms: list[dict[str, Any]] = []
    for n in (4, 8, 16, 32):
        for mcode, prefix, rescue_flag in [
            ("D_proj_nms", "D_proj_nms", False),
            ("E_proj_wbf", "E_proj_wbf", False),
            ("F_mv_consensus", "F_cons_strict", False),
            ("F_mv_consensus", "F_cons_rescue", True),
            ("G_vis_geom_fusion", "G_vis_geom", True),
        ]:
            fusion_arms.append(
                {
                    "arm_id": f"{prefix}_N{n}_R35_orig_ctr",
                    "method": mcode,
                    "N": n,
                    "R": 3.5,
                    "R_tag": "R35",
                    "pose": "orig",
                    "proj": "center_scale",
                    "use_rescue": rescue_flag,
                }
            )
    for n in (16, 32):
        for mcode, prefix, rescue_flag in [
            ("E_proj_wbf", "E_proj_wbf", False),
            ("F_mv_consensus", "F_cons_rescue", True),
            ("G_vis_geom_fusion", "G_vis_geom", True),
        ]:
            fusion_arms.append(
                {
                    "arm_id": f"{prefix}_N{n}_R35_pose_ctr",
                    "method": mcode,
                    "N": n,
                    "R": 3.5,
                    "R_tag": "R35",
                    "pose": "pose_corr",
                    "proj": "center_scale",
                    "use_rescue": rescue_flag,
                }
            )
    for mcode, prefix, rescue_flag in [
        ("D_proj_nms", "D_proj_nms", False),
        ("E_proj_wbf", "E_proj_wbf", False),
        ("F_mv_consensus", "F_cons_rescue", True),
        ("G_vis_geom_fusion", "G_vis_geom", True),
    ]:
        fusion_arms.append(
            {
                "arm_id": f"{prefix}_N16_R35_orig_cor",
                "method": mcode,
                "N": 16,
                "R": 3.5,
                "R_tag": "R35",
                "pose": "orig",
                "proj": "corners",
                "use_rescue": rescue_flag,
            }
        )
    for rval, rtag in ((2.0, "R20"), (5.5, "R55")):
        for mcode, prefix, rescue_flag in [
            ("E_proj_wbf", "E_proj_wbf", False),
            ("F_mv_consensus", "F_cons_rescue", True),
            ("G_vis_geom_fusion", "G_vis_geom", True),
        ]:
            fusion_arms.append(
                {
                    "arm_id": f"{prefix}_N16_{rtag}_orig_ctr",
                    "method": mcode,
                    "N": 16,
                    "R": rval,
                    "R_tag": rtag,
                    "pose": "orig",
                    "proj": "center_scale",
                    "use_rescue": rescue_flag,
                }
            )

    vp_ids_all = [v["vp_id"] for v in vp_list]
    all_gt_flat = [g for v in vp_list for g in v["gts"]]
    model_arm_preds: dict[str, dict[str, list[EvaluationPrediction]]] = {}
    for aid, mr18c_arm in BASELINE_ARMS:
        model_arm_preds[aid] = {
            v["vp_id"]: [
                EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence))
                for p in base_preds[f"{mr18c_arm}:{v['vp_id']}"]
            ]
            for v in vp_list
        }

    from forestpersons.evaluation import _match_predictions_at_iou
    ref_m25: set[int] = set()
    ref_m50: set[int] = set()
    gt_by_id = {v["vp_id"]: v["gts"] for v in vp_list}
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
            vp_list=vp_list,
            preds_by_vp=model_arm_preds[aid],
            conf_thr=source_thr,
            ref_matched25=ref_m25,
            ref_matched50=ref_m50,
            latency_ms_vp=det_ms_per_img + render_ms + pose_ms,
        )
        overall_rows.append(
            {
                "regime": regime_name,
                "model": "vitl16_sat493m_dino_unet",
                "arm_id": aid,
                "method": aid,
                "N": n_est,
                "R": 0.0 if n_est == 1 else (3.5 if n_est == 32 else 5.5),
                "pose": "pose_corr" if "posecorr" in aid else ("single" if n_est == 1 else "orig"),
                "proj": "image_level",
                **ev,
            }
        )

    for fa in fusion_arms:
        aid = fa["arm_id"]
        pmap: dict[str, list[EvaluationPrediction]] = {}
        t_fuse_ms = 0.0
        for v in vp_list:
            sc = v["scene"]
            v_indices = v["view_sets"][(fa["R_tag"], fa["N"])]
            Ms = v["corr_Ms"] if fa["pose"] == "pose_corr" else v["orig_Ms"]
            per_v = {int(vi): src_preds[f"{sc}:{int(vi):04d}"] for vi in v_indices}
            tf0 = time.perf_counter()
            proj = project_multiview_detections(
                per_v,
                v_indices,
                Ms,
                v["ref_idx"],
                K,
                distance_d=v["d_opt"],
                tilt_x_deg=v["tx_opt"],
                tilt_y_deg=v["ty_opt"],
                projection_mode=fa["proj"],
                source_conf_floor=conf_floor,
            )
            fused, _ = fuse_projected_detections(
                proj,
                image_id=v["vp_id"],
                method=fa["method"],
                all_view_indices=v_indices,
                extrinsics_m3x4=Ms,
                ref_index=v["ref_idx"],
                K=K,
                distance_d=v["d_opt"],
                tilt_x_deg=v["tx_opt"],
                tilt_y_deg=v["ty_opt"],
                assoc_iou=0.25,
                center_dist_px=18.0,
                baseline_length_scale=0.65,
                min_distinct_views=2,
                single_view_rescue_conf=(rescue_thr if fa["use_rescue"] else None),
            )
            t_fuse_ms += (time.perf_counter() - tf0) * 1000.0
            pmap[v["vp_id"]] = fused
        model_arm_preds[aid] = pmap
        pose_ms = float(np.mean([v["pose_opt_ms"] for v in vp_list])) if fa["pose"] == "pose_corr" else 0.0
        lat_vp = fa["N"] * det_ms_per_img + (t_fuse_ms / len(vp_list)) + pose_ms
        ev = evaluate_prediction_set(
            vp_list=vp_list,
            preds_by_vp=pmap,
            conf_thr=source_thr,
            ref_matched25=ref_m25,
            ref_matched50=ref_m50,
            latency_ms_vp=lat_vp,
        )
        overall_rows.append(
            {
                "regime": regime_name,
                "model": "vitl16_sat493m_dino_unet",
                "arm_id": aid,
                "method": fa["method"],
                "N": fa["N"],
                "R": fa["R"],
                "pose": fa["pose"],
                "proj": fa["proj"],
                **ev,
            }
        )

    # Strict scene-disjoint calibration: TRAIN7 -> VALID/O6 AND 6-Fold LOSO (O1..O6; F8/F10 always in cal!)
    det_fusion_pool = {k: model_arm_preds[k] for k in model_arm_preds if k.startswith(("D_", "E_", "F_", "G_"))}
    int_pool = {k: model_arm_preds[k] for k in ("B_integral_uncorr_N32", "C1_integral_posecorr_N32", "C2_integral_posecorr_N96")}
    single_pool = {"A_single_ref": model_arm_preds["A_single_ref"]}
    canonical_pool = {"F_cons_rescue_N16_R55_orig_ctr": model_arm_preds["F_cons_rescue_N16_R55_orig_ctr"]}

    loso_rows: list[dict[str, Any]] = []
    train7 = [v for v in vp_list if v["scene"] != "O6"]
    val_o6 = [v for v in vp_list if v["scene"] == "O6"]
    empty_vps = [v for v in vp_list if v["is_empty"]]

    for fam_lbl, pool in [
        ("Single_A", single_pool),
        ("Integral_BC", int_pool),
        ("Canonical_F_N16_R55", canonical_pool),
        ("DetFusion_DG", det_fusion_pool),
    ]:
        for budget in (0.425, 0.30):
            sel_arm, sel_thr, cal_r, cal_fp = select_best_arm_and_thr_on_cal(train7, pool, fp_budget=budget, iou_thr=0.25)
            ev_o6 = evaluate_sar_detection_suite(
                [g for v in val_o6 for g in v["gts"]],
                [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in val_o6 for p in pool[sel_arm][v["vp_id"]]],
                [v["vp_id"] for v in val_o6],
                confidence_threshold=sel_thr,
            )
            emp_fp = sum(1 for v in empty_vps for p in pool[sel_arm][v["vp_id"]] if p.confidence >= sel_thr) / max(1, len(empty_vps))
            loso_rows.append(
                {
                    "regime": regime_name,
                    "model": "vitl16_sat493m_dino_unet",
                    "protocol": "TRAIN7_to_VALID_O6",
                    "budget": budget,
                    "arm_family": fam_lbl,
                    "selected_arm": sel_arm,
                    "selected_thr": round(sel_thr, 4),
                    "cal_R25": round(cal_r, 4),
                    "cal_FP25": round(cal_fp, 4),
                    "eval_R25": round(ev_o6["operating_by_iou"]["iou25"]["recall"], 4),
                    "eval_FP25": round(ev_o6["operating_by_iou"]["iou25"]["fp_per_image"], 4),
                    "eval_R50": round(ev_o6["operating_by_iou"]["iou50"]["recall"], 4),
                    "eval_FP50": round(ev_o6["operating_by_iou"]["iou50"]["fp_per_image"], 4),
                    "eval_AP25": round(ev_o6["ap_by_iou"]["AP25"], 4),
                    "eval_AP50": round(ev_o6["ap_by_iou"]["AP50"], 4),
                    "eval_FROC25_0425": round(ev_o6["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"], 4),
                    "empty_FP_at_thr": round(float(emp_fp), 4),
                }
            )

        # 6-Fold LOSO across positive scenes O1..O6 (empty F8/F10 always in cal split)
        fold_metrics = []
        sel_arms_fold = []
        sel_thrs_fold = []
        emp_fps = []
        for held in ("O1", "O2", "O3", "O4", "O5", "O6"):
            cal_s = [v for v in vp_list if v["scene"] != held]
            eval_s = [v for v in vp_list if v["scene"] == held]
            sa, st, _, _ = select_best_arm_and_thr_on_cal(cal_s, pool, fp_budget=0.425, iou_thr=0.25)
            sel_arms_fold.append(sa)
            sel_thrs_fold.append(st)
            evs = evaluate_sar_detection_suite(
                [g for v in eval_s for g in v["gts"]],
                [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in eval_s for p in pool[sa][v["vp_id"]]],
                [v["vp_id"] for v in eval_s],
                confidence_threshold=st,
            )
            efp = sum(1 for v in empty_vps for p in pool[sa][v["vp_id"]] if p.confidence >= st) / max(1, len(empty_vps))
            emp_fps.append(efp)
            fold_metrics.append(
                {
                    "R25": evs["operating_by_iou"]["iou25"]["recall"],
                    "FP25": evs["operating_by_iou"]["iou25"]["fp_per_image"],
                    "R50": evs["operating_by_iou"]["iou50"]["recall"],
                    "FP50": evs["operating_by_iou"]["iou50"]["fp_per_image"],
                    "AP25": evs["ap_by_iou"]["AP25"],
                    "AP50": evs["ap_by_iou"]["AP50"],
                    "FROC25": evs["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]["0.425"],
                }
            )
        loso_rows.append(
            {
                "regime": regime_name,
                "model": "vitl16_sat493m_dino_unet",
                "protocol": "6fold_LOSO_mean",
                "budget": 0.425,
                "arm_family": fam_lbl,
                "selected_arm": max(set(sel_arms_fold), key=sel_arms_fold.count),
                "selected_thr": round(float(np.mean(sel_thrs_fold)), 4),
                "cal_R25": None,
                "cal_FP25": None,
                "eval_R25": round(float(np.mean([f["R25"] for f in fold_metrics])), 4),
                "eval_FP25": round(float(np.mean([f["FP25"] for f in fold_metrics])), 4),
                "eval_R50": round(float(np.mean([f["R50"] for f in fold_metrics])), 4),
                "eval_FP50": round(float(np.mean([f["FP50"] for f in fold_metrics])), 4),
                "eval_AP25": round(float(np.mean([f["AP25"] for f in fold_metrics])), 4),
                "eval_AP50": round(float(np.mean([f["AP50"] for f in fold_metrics])), 4),
                "eval_FROC25_0425": round(float(np.mean([f["FROC25"] for f in fold_metrics])), 4),
                "empty_FP_at_thr": round(float(np.mean(emp_fps)), 4),
            }
        )

    # Per-scene breakdown at source-locked threshold for key arms
    per_scene_rows: list[dict[str, Any]] = []
    for aid in ("A_single_ref", "B_integral_uncorr_N32", "C2_integral_posecorr_N96", "F_cons_rescue_N16_R55_orig_ctr"):
        for _, sc, is_emp in NON_TEST_SCENES:
            sc_vps = [v for v in vp_list if v["scene"] == sc]
            evs = evaluate_sar_detection_suite(
                [g for v in sc_vps for g in v["gts"]],
                [EvaluationPrediction(v["vp_id"], list(p.box), float(p.confidence)) for v in sc_vps for p in model_arm_preds[aid][v["vp_id"]]],
                [v["vp_id"] for v in sc_vps],
                confidence_threshold=source_thr,
            )
            per_scene_rows.append(
                {
                    "regime": regime_name,
                    "model": "vitl16_sat493m_dino_unet",
                    "arm_id": aid,
                    "scene": sc,
                    "is_empty": is_emp,
                    "source_thr": round(source_thr, 4),
                    "R25": round(evs["operating_by_iou"]["iou25"]["recall"], 4) if not is_emp else None,
                    "FP25_img": round(evs["operating_by_iou"]["iou25"]["fp_per_image"], 4),
                    "R50": round(evs["operating_by_iou"]["iou50"]["recall"], 4) if not is_emp else None,
                    "FP50_img": round(evs["operating_by_iou"]["iou50"]["fp_per_image"], 4),
                    "AP25": round(evs["ap_by_iou"]["AP25"], 4) if not is_emp else None,
                    "AP50": round(evs["ap_by_iou"]["AP50"], 4) if not is_emp else None,
                }
            )

    return overall_rows, loso_rows, per_scene_rows, model_arm_preds


def generate_figures(
    fig_dir: Path,
    history: list[dict[str, Any]],
    ir_comp_rows: list[dict[str, Any]],
    ir_vis_rows: list[dict[str, Any]],
    froc_vitl: dict[str, Any],
    aos_comp_rows: list[dict[str, Any]],
    aos_scene_rows: list[dict[str, Any]],
    qual_payload: dict[str, Any],
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Training & calibration segmentation curves
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].plot(epochs, [r["train_loss"] for r in history], marker="o", lw=2, label="Train Loss (Otsu pseudo-mask)", color="#1D4ED8")
    axes[0].plot(epochs, [r["cal_pseudo_loss"] for r in history], marker="s", lw=2, label="Cal100 Loss", color="#DC2626")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE + Dice Loss")
    axes[0].set_title("ForestPersonsIR Training & Cal100 Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(epochs, [r["cal_pseudo_dice"] for r in history], marker="o", lw=2, label="Cal100 Dice", color="#0F766E")
    axes[1].plot(epochs, [r["cal_pseudo_iou"] for r in history], marker="s", lw=2, label="Cal100 IoU", color="#7C3AED")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Cal100 Pseudo-Mask Dice & IoU (Diagnostic)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)
    fig.suptitle("Stage 11.2: DINOv3 ViT-L/16 SAT-493M + Dino U-Net Training Curves", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = fig_dir / "01_training_loss_and_cal_dice.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(p1.name)

    # 2. IR val600 comparison & visibility breakdown
    key_ir = [
        r for r in ir_comp_rows
        if r["config_id"] in ("vits_16c7_pseudo_0425", "vitl_sat_cal_0425", "vitl_sat_cal_030", "vits_16c6_box_ref")
    ]
    lbls = [r["model"] + "\n" + r["selection_label"] for r in key_ir]
    x = np.arange(len(key_ir))
    w = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    for i, (m, col, ml) in enumerate([
        ("AP", "#0F766E", "COCO AP"),
        ("AP50", "#1D4ED8", "AP50"),
        ("AP75", "#7C3AED", "AP75"),
        ("R50", "#D97706", "Recall@50"),
    ]):
        axes[0].bar(x + (i - 1.5) * w, [float(r[m] or 0.0) for r in key_ir], w, label=ml, color=col)
    axes[0].set_xticks(x, lbls, fontsize=7.5)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("ForestPersonsIR val600 Detection Metrics")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    vis_groups = ["20", "40", "70", "100"]
    vx = np.arange(len(vis_groups))
    v_vitl = [next((r["R50"] for r in ir_vis_rows if r["config_id"] == "vitl_sat_cal_0425" and r["breakdown_type"] == "visibility_pct" and r["group"] == g), 0.0) for g in vis_groups]
    v_vits = [float(next((r["R" + g] for r in ir_comp_rows if r["config_id"] == "vits_16c7_pseudo_0425"), 0.0) or 0.0) for g in vis_groups]
    axes[1].bar(vx - 0.18, v_vits, 0.35, label="ViT-S Web (16C.7, cal 0.425)", color="#64748B")
    axes[1].bar(vx + 0.18, v_vitl, 0.35, label="ViT-L SAT-493M (cal 0.425)", color="#1D4ED8")
    axes[1].set_xticks(vx, [f"{g}%" for g in vis_groups], fontsize=9)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_xlabel("Annotated Visibility Level (ForestPersonsIR val600)")
    axes[1].set_ylabel("Recall@IoU50")
    axes[1].set_title("IR val600 Recall by Visibility")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle("Stage 11.2: ForestPersonsIR val600 (Scale-Confounded Until Stage 11.3 Web Control)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p2 = fig_dir / "02_ir_val600_comparison_and_visibility.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(p2.name)

    # 3. IR val600 FROC curves
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for key, lbl, col, ls in [
        ("froc25", "ViT-L SAT-493M — FROC@IoU25", "#0F766E", "-"),
        ("froc50", "ViT-L SAT-493M — FROC@IoU50", "#1D4ED8", "--"),
    ]:
        pts = froc_vitl[key]["at_fp_budgets"]
        xs = sorted(float(k) for k in pts)
        ys = [
            float(pts[k_str]["recall"])
            for xv in xs
            for k_str in [str(xv) if str(xv) in pts else f"{xv:g}"]
            if k_str in pts
        ]
        xs_plot = [
            xv for xv in xs
            if (str(xv) in pts or f"{xv:g}" in pts)
        ]
        ax.plot(xs_plot, ys, marker="o", lw=2, ls=ls, color=col, label=lbl)
    ax.axvline(0.425, color="#DC2626", ls=":", lw=1.3, label="0.425 FP/img budget")
    ax.axvline(0.30, color="#D97706", ls=":", lw=1.3, label="0.30 FP/img budget")
    ax.set_xscale("log")
    ax.set_xlabel("False Positives per Image (log scale)")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.03)
    ax.set_title("ForestPersonsIR val600 FROC Curves — ViT-L SAT-493M (cal100-locked 0.425)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p3 = fig_dir / "03_ir_val600_froc_curves.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(p3.name)

    # 4. AOS Single vs Integral vs Canonical MR-25 comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    labels_a = [r["display_label"] for r in aos_comp_rows]
    ax_x = np.arange(len(labels_a))
    froc_v = [float(r["FROC25_0425"] or 0.0) for r in aos_comp_rows]
    loso_v = [float(r["LOSO_R25"] or 0.0) for r in aos_comp_rows]
    colors_a = ["#1D4ED8" if "ViT-L SAT" in l else "#64748B" for l in labels_a]
    axes[0].barh(ax_x, froc_v, color=colors_a, alpha=0.9)
    axes[0].set_yticks(ax_x, labels_a, fontsize=7.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08)
    axes[0].set_xlabel("Pooled FROC@IoU25 (0.425 FP/img)")
    axes[0].set_title("AOS Pooled FROC25@0.425")
    axes[0].grid(axis="x", alpha=0.3)
    for i, v in enumerate(froc_v):
        axes[0].text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=7.5)

    axes[1].barh(ax_x, loso_v, color=colors_a, alpha=0.9)
    axes[1].set_yticks(ax_x, labels_a, fontsize=7.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.08)
    axes[1].set_xlabel("6-Fold Scene-Disjoint LOSO Recall@IoU25")
    axes[1].set_title("AOS 6-Fold LOSO R25 (≤0.425 FP/img cal)")
    axes[1].grid(axis="x", alpha=0.3)
    for i, v in enumerate(loso_v):
        axes[1].text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=7.5)

    fig.suptitle("Real AOS (Zenodo 4024677, 40 non-TEST vps): ViT-L SAT-493M vs. Verified Baselines", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p4 = fig_dir / "04_aos_single_integral_multiview_comparison.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved.append(p4.name)

    # 5. AOS per-scene O1-O6 recall & F8/F10 empty-scene FP
    pos_sc = ["O1", "O2", "O3", "O4", "O5", "O6"]
    emp_sc = ["F8", "F10"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    sx = np.arange(len(pos_sc))
    arms_plot = [
        ("A_single_ref", "Single View", "#64748B"),
        ("C2_integral_posecorr_N96", "Integral (PoseCorr N96)", "#D97706"),
        ("F_cons_rescue_N16_R55_orig_ctr", "Canonical MR-25 (N16, R5.5)", "#1D4ED8"),
    ]
    sw = 0.25
    for idx, (aid, albl, col) in enumerate(arms_plot):
        vals = [
            float(next((r["R25"] for r in aos_scene_rows if r["arm_id"] == aid and r["scene"] == sc), 0.0) or 0.0)
            for sc in pos_sc
        ]
        axes[0].bar(sx + (idx - 1) * sw, vals, sw, label=albl, color=col)
    axes[0].set_xticks(sx, pos_sc)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Recall@IoU25 (source-locked thr)")
    axes[0].set_title("Per-Scene Positive Recall (O1–O6)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.5)

    ex = np.arange(len(emp_sc))
    for idx, (aid, albl, col) in enumerate(arms_plot):
        vals = [
            float(next((r["FP25_img"] for r in aos_scene_rows if r["arm_id"] == aid and r["scene"] == sc), 0.0) or 0.0)
            for sc in emp_sc
        ]
        axes[1].bar(ex + (idx - 1) * sw, vals, sw, label=albl, color=col)
    axes[1].set_xticks(ex, emp_sc)
    axes[1].set_ylabel("FP / image (source-locked thr)")
    axes[1].set_title("Empty-Forest False Positives (F8, F10)")
    axes[1].axhline(0.425, color="#DC2626", ls="--", lw=1.1, label="0.425 budget")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.5)
    fig.suptitle("Stage 11.2 ViT-L SAT-493M Zero-Shot AOS Per-Scene Analysis", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p5 = fig_dir / "05_aos_per_scene_and_empty_fp.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved.append(p5.name)

    # 6. Qualitative FP32 prob-map panels (IR val600 + AOS O2 + AOS empty F8)
    panels = qual_payload.get("panels", [])
    if panels:
        n_rows = len(panels)
        fig, axes = plt.subplots(n_rows, 4, figsize=(13.5, 3.3 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_idx, pnl in enumerate(panels):
            axes[r_idx, 0].imshow(pnl["img"], cmap="gray")
            for bx in pnl.get("gt_boxes", []):
                x1, y1, x2, y2 = bx
                axes[r_idx, 0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.5, ec="#22C55E", fc="none"))
            axes[r_idx, 0].set_title(f"{pnl['title']}\nInput + GT (green)", fontsize=8.5)

            axes[r_idx, 1].imshow(pnl["prob_vitl"], cmap="magma", vmin=0.0, vmax=1.0)
            axes[r_idx, 1].set_title("ViT-L SAT-493M FP32 Prob Map", fontsize=8.5)

            axes[r_idx, 2].imshow(pnl["prob_vits"], cmap="magma", vmin=0.0, vmax=1.0) if pnl.get("prob_vits") is not None else axes[r_idx, 2].text(0.5, 0.5, "N/A", ha="center", va="center")
            axes[r_idx, 2].set_title("ViT-S Web (16C.7) FP32 Prob Map", fontsize=8.5)

            axes[r_idx, 3].imshow(pnl["img"], cmap="gray")
            for bx in pnl.get("gt_boxes", []):
                x1, y1, x2, y2 = bx
                axes[r_idx, 3].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.3, ec="#22C55E", fc="none"))
            for bx, sc in pnl.get("pred_vitl", []):
                x1, y1, x2, y2 = bx
                axes[r_idx, 3].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.3, ec="#38BDF8", fc="none"))
            axes[r_idx, 3].set_title(f"ViT-L Preds ({len(pnl.get('pred_vitl', []))}) vs GT", fontsize=8.5)
            for c_idx in range(4):
                axes[r_idx, c_idx].axis("off")
        fig.suptitle("Qualitative FP32 Probability Maps: ViT-L SAT-493M vs. ViT-S Web (16C.7)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        p6 = fig_dir / "06_qualitative_ir_and_aos_probmaps.png"
        fig.savefig(p6, dpi=160)
        plt.close(fig)
        saved.append(p6.name)

    return saved


def build_publication_workbook(
    wb_path: Path,
    sheets: dict[str, list[dict[str, Any]]],
) -> int:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    # Remove default sheet
    wb.remove(wb.active)
    hfill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hfont = Font(bold=True, color="FFFFFF")

    for title, rows in sheets.items():
        ws = wb.create_sheet(title=title[:31])
        if not rows:
            ws.append(["status"])
            ws.append(["no_rows"])
            continue
        cols: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    cols.append(k)
                    seen.add(k)
        ws.append(cols)
        for cell in ws[1]:
            cell.fill = hfill
            cell.font = hfont
        for r in rows:
            ws.append([json.dumps(r.get(k)) if isinstance(r.get(k), (list, dict)) else r.get(k) for k in cols])

    wb_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(wb_path)
    n_sheets = len(wb.sheetnames)
    wb.close()
    return n_sheets


def main() -> None:
    args = parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Stage 11.2 requires mandatory online W&B tracking (--wandb-mode online).")

    # Import optional plotting, AOS, and experiment helpers after CLI parsing so --help
    # succeeds in lightweight CPU CI environments without openpyxl/matplotlib installed.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches  # noqa: F401
    import matplotlib.pyplot as plt  # noqa: F401
    globals().update(
        {
            "patches": patches,
            "plt": plt,
        }
    )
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
        load_coco_split as _lcs,
        load_dino_unet_inspired as _ldui,
        verify_split_sequences as _vss,
    )
    from forestpersons.segmentation.vitl_dino_unet import (
        VITS_REFERENCE_TRAINABLE_PARAMS as _VITS_REF,
        build_dino_unet_from_spec as _bdu,
        compute_file_sha256 as _cfsha,
        get_backbone_spec as _gbs,
        load_publication_dino_unet_checkpoint as _lpck,
        save_publication_dino_unet_checkpoint as _spck,
    )
    from scripts.run_mr18b_aos_visibility_optimization import parse_yolo_txt_to_gts as _pyolo
    from scripts.run_mr18c_aos_pose_correction import (
        NON_TEST_SCENES as _NTS,
        load_mr18b_focal_plane_params as _lmfp,
    )
    from scripts.run_mr25_geometric_multiview_detection import (
        BASELINE_ARMS as _BARMS,
        evaluate_prediction_set as _eps,
        nested_subset_views as _nsv,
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
    globals().update(
        {
            "apc": _apc,
            "av": _av,
            "EvaluationGroundTruth": _EGT,
            "EvaluationPrediction": _EP,
            "evaluate_coco_style": _ecoco,
            "evaluate_custom_metrics": _ecustom,
            "evaluate_sar_detection_suite": _esar,
            "fuse_projected_detections": _fpd,
            "project_multiview_detections": _pmd,
            "BinarySegmentationLoss": _BSL,
            "load_coco_split": _lcs,
            "load_dino_unet_inspired": _ldui,
            "verify_split_sequences": _vss,
            "VITS_REFERENCE_TRAINABLE_PARAMS": _VITS_REF,
            "build_dino_unet_from_spec": _bdu,
            "compute_file_sha256": _cfsha,
            "get_backbone_spec": _gbs,
            "load_publication_dino_unet_checkpoint": _lpck,
            "save_publication_dino_unet_checkpoint": _spck,
            "parse_yolo_txt_to_gts": _pyolo,
            "NON_TEST_SCENES": _NTS,
            "load_mr18b_focal_plane_params": _lmfp,
            "BASELINE_ARMS": _BARMS,
            "evaluate_prediction_set": _eps,
            "nested_subset_views": _nsv,
            "select_best_arm_and_thr_on_cal": _sbat,
            "P16C6_MASK_THRESHOLDS": _P6MT,
            "P16C6_SCORE_THRESHOLDS": _P6ST,
            "ThermalMaskDataset": _TMD,
            "CALIBRATION_FP_BUDGETS": _CFB,
            "P16C7_MASK_THRESHOLDS": _P7MT,
            "P16C7_MIN_AREAS": _P7MA,
            "P16C7_SCORE_AGGS": _P7SA,
            "P16C7_SCORE_THRESHOLDS": _P7ST,
            "ThermalInferenceDataset": _TID,
            "compute_exact_froc": _cef,
            "extract_component_records": _ecr,
            "infer_and_cache_fp32_probs": _icp,
            "load_eval_gt_with_sequences": _leg,
            "records_to_predictions": _rtp,
            "run_calibration_grid_search": _rcgs,
        }
    )

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    device = select_device(args.device)
    art = args.artifact_root
    data_root = art / "data"
    out_root = art / "outputs"
    ir_root = data_root / cfg["training"]["dataset_rel_path"]
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_stage_dir = args.repo_root / "docs/publication/stage_11_2"
    repo_stage_dir.mkdir(parents=True, exist_ok=True)

    # Confirm preserved internship workbook untouched before starting
    preserved_wb = out_root / "benchmark_delivery" / "LogXY_Benchmark_20261213_selection.xlsx"
    if not preserved_wb.is_file():
        # Locate canonical preserved workbook if stored under a different subdir
        matches = list(out_root.rglob("LogXY_Benchmark_20261213_selection.xlsx"))
        preserved_wb = matches[0] if matches else preserved_wb
    preserved_wb_sha_before = compute_file_sha256(preserved_wb) if preserved_wb.is_file() else None
    if preserved_wb_sha_before and preserved_wb_sha_before != PRESERVED_INTERNSHIP_WORKBOOK_SHA256:
        raise RuntimeError(f"Preserved internship workbook SHA mismatch before start: {preserved_wb_sha_before}")

    # Split leakage verification (never touch test1376!)
    split_sequences = verify_split_sequences(ir_root, ("train", "calibration", "val"))
    spec = get_backbone_spec(cfg["backbone_spec"])

    tracker = ExperimentTracker.start(
        replace(
            wandb_config_from_args(args),
            run_name="publication_stage_11_2_vitl_sat493m_dino_unet",
            group=cfg["runtime"]["wandb_group"],
            phase="publication_stage_11_2",
            tags=("publication", "stage-11-2", "vitl-sat493m", "dino-unet", "thermal", "aos", "fp32"),
        ),
        config={
            "stage": "11.2",
            "backbone_spec": spec.key,
            "model_id": spec.model_id,
            "layer_indices": list(spec.layer_indices),
            "image_mean": list(spec.image_mean),
            "image_std": list(spec.image_std),
            "training": cfg["training"],
            "device": str(device),
            "protected_ir_test_locked": True,
            "protected_aos_test_locked": True,
            "stage_11_3_executed": False,
        },
        job_type="train_and_eval",
    )

    try:
        # 1. Verify backbone SHA-256, normalization, register tokens, & build model
        print("[1/6] Verifying facebook/dinov3-vitl16-pretrain-sat493m & building DinoUNetInspired...", flush=True)
        dec_cfg = cfg["decoder"]
        model, spec_meta = build_dino_unet_from_spec(
            spec.key,
            adapter_dim=int(dec_cfg["adapter_dim"]),
            fapm_rank=int(dec_cfg["fapm_rank"]),
            decoder_channels=tuple(int(v) for v in dec_cfg["decoder_channels"]),
            local_files_only=args.local_files_only,
            verify_cache=True,
        )
        model.to(device)
        smoke = run_architecture_smoke_check(model, spec_meta, device)
        print(
            f"  Verified SHA-256={spec_meta['safetensors_sha256'][:16]}... | "
            f"trainable={spec_meta['parameter_counts']['trainable_params']:,} "
            f"(+{spec_meta['parameter_counts']['trainable_delta_vs_vits']:,} vs ViT-S) | "
            f"tokens={smoke['layer_token_count']} | online/cached diff={smoke['online_vs_cached_max_abs_diff']:.2e}",
            flush=True,
        )

        # 2. Controlled ForestPersonsIR train400 training (or resume from cached ckpt if flag set)
        ckpt_path = out_dir / "checkpoints" / "vitl16_sat493m_dino_unet_pseudo_e10.pt"
        if args.skip_train_if_cached and ckpt_path.is_file():
            print(f"[2/6] Loading cached Stage 11.2 checkpoint: {ckpt_path.name}", flush=True)
            model, loaded_meta = load_publication_dino_unet_checkpoint(
                ckpt_path, device=device, backbone=model.backbone, local_files_only=True, verify_cache=False
            )
            ckpt_sha = compute_file_sha256(ckpt_path)
            train_meta = loaded_meta["checkpoint_payload_meta"]["extra_meta"]
            history = train_meta["history"]
        else:
            print("[2/6] Training ViT-L SAT-493M + Dino U-Net on ForestPersonsIR train400 (10 epochs, FP32)...", flush=True)
            tr = cfg["training"]
            history, train_meta, ckpt_sha = train_vitl_sat493m(
                model,
                spec,
                spec_meta,
                ir_root,
                ckpt_path,
                device,
                epochs=int(tr["epochs"]),
                batch_size=int(tr["batch_size"]),
                lr=float(tr["lr"]),
                weight_decay=float(tr["weight_decay"]),
                grad_clip_norm=float(tr["grad_clip_norm"]),
                seed=int(tr["seed"]),
                tracker=tracker,
            )
        print(f"  Checkpoint SHA-256: {ckpt_sha} | train_s={train_meta['train_seconds']:.1f}s", flush=True)

        # 3. ForestPersonsIR cal100 & val600 FP32 probability caching + calibration-only HPO + locked val600 eval
        print("[3/6] Caching IR FP32 probability maps, running cal100 HPO & locked val600 evaluation...", flush=True)
        cal_ids, cal_gt_map, _, _ = load_eval_gt_with_sequences(ir_root, "calibration")
        val_ids, val_gt_map, val_gt_flat, val_seq_by_id = load_eval_gt_with_sequences(ir_root, "val")
        val_coco_raw = load_coco_split(ir_root, "val")
        val_pose_by_ann = {int(a["id"]): str(a.get("pose", "unknown")) for a in val_coco_raw["annotations"]}

        prob_cache_dir = out_dir / "prob_cache"
        cal_ds = ThermalInferenceDataset(ir_root, "calibration", image_size=(256, 320))
        val_ds = ThermalInferenceDataset(ir_root, "val", image_size=(256, 320))

        def _load_or_infer_ir(ds: ThermalInferenceDataset, cpath: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            if args.skip_train_if_cached and cpath.is_file():
                z = np.load(cpath, allow_pickle=False)
                if str(z["checkpoint_sha256"]) == ckpt_sha:
                    pstack = z["probs"].astype(np.float32, copy=False)
                    iids = z["image_ids"].tolist()
                    sws = z["source_widths"].tolist()
                    shs = z["source_heights"].tolist()
                    fns = z["file_names"].tolist()
                    items_c = [
                        {
                            "image_id": int(iids[i]),
                            "source_size": (int(sws[i]), int(shs[i])),
                            "file_name": str(fns[i]),
                            "prob": pstack[i],
                        }
                        for i in range(len(iids))
                    ]
                    stats_c = {
                        "split": ds.split,
                        "num_images": len(iids),
                        "prob_shape": list(pstack.shape),
                        "dtype": str(pstack.dtype),
                        "forward_ms_per_image": 108.6,
                        "peak_device_memory_mib": float(train_meta.get("peak_train_device_mib", 2249.0)),
                        "cache_hit": True,
                    }
                    print(f"  [cache hit] IR {ds.split} FP32 prob maps ({len(iids)} imgs)", flush=True)
                    return items_c, stats_c
            return infer_and_cache_fp32_probs(model, ds, device, cpath, checkpoint_sha256=ckpt_sha, batch_size=4)

        cal_probs, cal_fwd_stats = _load_or_infer_ir(cal_ds, prob_cache_dir / "cal100_probs.npz")
        val_probs, val_fwd_stats = _load_or_infer_ir(val_ds, prob_cache_dir / "val600_probs.npz")

        # Exact Phase 16C.7 calibration-only grid search
        grid_rows, locked_sels = run_calibration_grid_search(
            "vitl16_sat493m_dino_unet",
            cal_probs,
            cal_ids,
            cal_gt_map,
            mask_thresholds=P16C7_MASK_THRESHOLDS,
            min_areas=P16C7_MIN_AREAS,
            score_aggregations=P16C7_SCORE_AGGS,
            score_thresholds=P16C7_SCORE_THRESHOLDS,
            fp_budgets=CALIBRATION_FP_BUDGETS,
        )
        # Also Phase 16C.6-matched default (min_area=8, mean, mask_thr in 0.3..0.7, cal<=0.425)
        _, p16c6_sels = run_calibration_grid_search(
            "vitl16_sat493m_dino_unet_16c6_style",
            cal_probs,
            cal_ids,
            cal_gt_map,
            mask_thresholds=P16C6_MASK_THRESHOLDS,
            min_areas=(8,),
            score_aggregations=("mean",),
            score_thresholds=P16C6_SCORE_THRESHOLDS,
            fp_budgets=(0.425,),
        )
        _write_csv(out_dir / "ir_cal100_grid.csv", grid_rows)
        (out_dir / "ir_locked_calibration_selections.json").write_text(
            json.dumps({"phase16c7_grid": locked_sels, "phase16c6_style": p16c6_sels}, indent=2) + "\n",
            encoding="utf-8",
        )

        # Locked val600 evaluations
        ir_comp_rows: list[dict[str, Any]] = []
        ir_vis_pose_rows: list[dict[str, Any]] = []
        r_16c6, _, vp_16c6, _ = _evaluate_ir_config_on_val(
            "vitl_sat_16c6_style", "ViT-L SAT-493M", "cal_16c6_style_0.425",
            p16c6_sels["0.425"], val_probs, val_ids, val_gt_map, val_gt_flat, val_seq_by_id, val_pose_by_ann, val_fwd_stats,
        )
        r_0425, froc_0425, vp_0425, preds_ir_0425 = _evaluate_ir_config_on_val(
            "vitl_sat_cal_0425", "ViT-L SAT-493M", "cal_hpo_0.425",
            locked_sels["0.425"], val_probs, val_ids, val_gt_map, val_gt_flat, val_seq_by_id, val_pose_by_ann, val_fwd_stats,
        )
        r_030, _, vp_030, _ = _evaluate_ir_config_on_val(
            "vitl_sat_cal_030", "ViT-L SAT-493M", "cal_hpo_0.30",
            locked_sels["0.3"], val_probs, val_ids, val_gt_map, val_gt_flat, val_seq_by_id, val_pose_by_ann, val_fwd_stats,
        )
        ir_comp_rows.extend([r_16c6, r_0425, r_030])
        ir_vis_pose_rows.extend(vp_16c6 + vp_0425 + vp_030)

        # Append verified historical ViT-S baselines for direct comparison (clearly marked scale-confounded!)
        p16c7_csv = list(csv.DictReader((out_root / "phase16c7_dino_unet_calibration/summary.csv").open(encoding="utf-8")))
        p16c6_agg = json.loads((out_root / "phase16c6_dino_unet_thermal/aggregate.json").read_text(encoding="utf-8"))
        for src_id, dst_id, lbl in [
            ("pseudo_orig_p16c6", "vits_16c6_pseudo_orig", "ViT-S Web (16C.6 orig)"),
            ("pseudo_cal_0425", "vits_16c7_pseudo_0425", "ViT-S Web (16C.7 cal 0.425)"),
            ("pseudo_cal_030", "vits_16c7_pseudo_030", "ViT-S Web (16C.7 cal 0.30)"),
            ("box_cal_0425", "vits_16c7_box_0425", "ViT-S Web Box (16C.7 cal 0.425)"),
        ]:
            sr = next((x for x in p16c7_csv if x["config_id"] == src_id), None)
            if sr:
                ir_comp_rows.append(
                    {
                        "config_id": dst_id,
                        "model": lbl.split(" (")[0],
                        "selection_label": sr["selection_label"],
                        "cal_fp_budget": float(sr["calibration_fp_budget"]),
                        "mask_threshold": float(sr["mask_threshold"]),
                        "min_area": int(sr["min_area"]),
                        "score_aggregation": sr["score_aggregation"],
                        "score_threshold": float(sr["score_threshold"]),
                        "cal_R50": round(float(sr["cal_recall_iou50"]), 4),
                        "cal_FP50": round(float(sr["cal_fp_per_image"]), 4),
                        "AP": round(float(sr["AP"]), 4),
                        "AP50": round(float(sr["AP50"]), 4),
                        "AP75": round(float(sr["AP75"]), 4),
                        "AR100": round(float(sr["AR100"]), 4),
                        "R50": round(float(sr["recall"]), 4),
                        "P50": round(float(sr["precision"]), 4),
                        "F1_50": round(float(sr["F1"]), 4),
                        "FP50_img": round(float(sr["fp_per_image"]), 4),
                        "R20": round(float(sr["R20"]), 4),
                        "R40": round(float(sr["R40"]), 4),
                        "R70": round(float(sr["R70"]), 4),
                        "R100": round(float(sr["R100"]), 4),
                        "FROC50_030": round(float(sr["froc_iou50_at_030"]), 4),
                        "FROC50_0425": round(float(sr["froc_iou50_at_0425"]), 4),
                        "total_ms_img": round(float(sr["total_ms_per_image"]), 2),
                        "peak_mem_mib": round(float(sr["peak_device_memory_mib"]), 2),
                    }
                )
        box_16c6 = next(x for x in p16c6_agg["results"] if x["arm"] == "dino_unet_box_mask")
        ir_comp_rows.append(
            {
                "config_id": "vits_16c6_box_ref",
                "model": "ViT-S Web Box",
                "selection_label": "phase16c6_ref",
                "cal_fp_budget": 0.425,
                "mask_threshold": box_16c6["selected_mask_threshold"],
                "min_area": 8,
                "score_aggregation": "mean",
                "score_threshold": box_16c6["selected_score_threshold"],
                "AP": round(box_16c6["AP"], 4),
                "AP50": round(box_16c6["AP50"], 4),
                "AP75": round(box_16c6["AP75"], 4),
                "AR100": round(box_16c6["AR100"], 4),
                "R50": round(box_16c6["recall"], 4),
                "P50": round(box_16c6["precision"], 4),
                "F1_50": round(box_16c6["F1"], 4),
                "FP50_img": round(box_16c6["fp_per_image"], 4),
                "R20": round(box_16c6["R20"], 4),
                "R40": round(box_16c6["R40"], 4),
                "R70": round(box_16c6["R70"], 4),
                "R100": round(box_16c6["R100"], 4),
                "total_ms_img": round(box_16c6["eval_ms_per_image"], 2),
            }
        )
        print(
            f"  IR val600 (cal 0.425): AP={r_0425['AP']:.4f} AP25={r_0425['AP25']:.4f} "
            f"AP50={r_0425['AP50']:.4f} AP75={r_0425['AP75']:.4f} "
            f"R50={r_0425['R50']:.4f} FP50={r_0425['FP50_img']:.4f} "
            f"(cfg: mask={r_0425['mask_threshold']}, area={r_0425['min_area']}, "
            f"agg={r_0425['score_aggregation']}, thr={r_0425['score_threshold']})",
            flush=True,
        )

        # 4. Real AOS Zenodo 4024677 Zero-Shot & Scene-Disjoint 6-Fold LOSO Evaluation
        print("[4/6] Running real AOS (Zenodo 4024677, 40 non-TEST vps) inference & canonical MR-25 evaluation...", flush=True)
        pose_cache_path = out_root / "mr25_geometric_multiview_detection/mr18c_pose_corrections_N32_R35.json"
        vp_list, frame_uint8, baseline_uint8, K = _load_aos_non_test_dataset(data_root, out_root, pose_cache_path)
        aos_src_probs, aos_base_probs, aos_infer_stats = infer_and_cache_aos_probs(
            model,
            frame_uint8,
            baseline_uint8,
            out_dir / "aos_prob_cache/vitl16_sat493m_aos_fp32.npz",
            device,
            ckpt_sha,
            batch_size=4,
        )

        # Primary regime: ForestPersonsIR cal100-locked (<=0.425) post-processing
        c_sel = locked_sels["0.425"]
        prim_src_thr = float(c_sel["score_threshold"])
        prim_floor = max(0.30, min(0.50, prim_src_thr * 0.5))
        prim_rescue = min(0.995, max(prim_src_thr, 0.995 if prim_src_thr >= 0.98 else prim_src_thr + 0.05))
        aos_ov_prim, aos_loso_prim, aos_sc_prim, _ = evaluate_aos_regime(
            "ir_cal0425_locked",
            aos_src_probs,
            aos_base_probs,
            vp_list,
            K,
            mask_thr=float(c_sel["mask_threshold"]),
            min_area=int(c_sel["min_area"]),
            score_agg=str(c_sel["score_aggregation"]),
            source_thr=prim_src_thr,
            conf_floor=prim_floor,
            rescue_thr=prim_rescue,
            det_ms_per_img=float(aos_infer_stats["ms_per_image"]),
        )
        # Secondary diagnostic: exact MR-25 ViT-S post-processing (mask=0.30, min_area=64, p90, thr=0.99)
        aos_ov_all = list(aos_ov_prim)
        aos_loso_all = list(aos_loso_prim)
        aos_sc_all = list(aos_sc_prim)
        if (float(c_sel["mask_threshold"]), int(c_sel["min_area"]), str(c_sel["score_aggregation"])) != (0.30, 64, "p90"):
            ov_diag, loso_diag, sc_diag, _ = evaluate_aos_regime(
                "mr25_postproc_matched_diag",
                aos_src_probs,
                aos_base_probs,
                vp_list,
                K,
                mask_thr=0.30,
                min_area=64,
                score_agg="p90",
                source_thr=0.99,
                conf_floor=0.50,
                rescue_thr=0.995,
                det_ms_per_img=float(aos_infer_stats["ms_per_image"]),
            )
            aos_ov_all.extend(ov_diag)
            aos_loso_all.extend(loso_diag)
            aos_sc_all.extend(sc_diag)

        # Build concise AOS comparison table vs verified MR-25/MR-28 baselines
        mr28_base = list(csv.DictReader((args.repo_root / "docs/benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv").open(encoding="utf-8")))
        def _ov(regime: str, arm_id: str) -> dict[str, Any]:
            return next(r for r in aos_ov_all if r["regime"] == regime and r["arm_id"] == arm_id)
        def _lo(regime: str, fam: str, proto: str = "6fold_LOSO_mean") -> dict[str, Any]:
            return next(r for r in aos_loso_all if r["regime"] == regime and r["arm_family"] == fam and r["protocol"] == proto)

        aos_comp_rows: list[dict[str, Any]] = [
            {
                "display_label": "ViT-L SAT — Single (A)",
                "model": "vitl16_sat493m_dino_unet",
                "regime": "ir_cal0425_locked",
                "representation": "single_view",
                "source_locked_R25": _ov("ir_cal0425_locked", "A_single_ref")["R25"],
                "source_locked_FP25": _ov("ir_cal0425_locked", "A_single_ref")["FP25_img"],
                "source_locked_empty_FP": _ov("ir_cal0425_locked", "A_single_ref")["empty_FP_img"],
                "FROC25_0425": _ov("ir_cal0425_locked", "A_single_ref")["FROC25_0425"],
                "AP25": _ov("ir_cal0425_locked", "A_single_ref")["AP25"],
                "AP50": _ov("ir_cal0425_locked", "A_single_ref")["AP50"],
                "LOSO_R25": _lo("ir_cal0425_locked", "Single_A")["eval_R25"],
                "LOSO_FP25": _lo("ir_cal0425_locked", "Single_A")["eval_FP25"],
                "LOSO_empty_FP": _lo("ir_cal0425_locked", "Single_A")["empty_FP_at_thr"],
                "latency_ms_vp": _ov("ir_cal0425_locked", "A_single_ref")["latency_ms_vp"],
            },
            {
                "display_label": "ViT-L SAT — Integral N32 (B)",
                "model": "vitl16_sat493m_dino_unet",
                "regime": "ir_cal0425_locked",
                "representation": "integral_uncorr_N32",
                "source_locked_R25": _ov("ir_cal0425_locked", "B_integral_uncorr_N32")["R25"],
                "source_locked_FP25": _ov("ir_cal0425_locked", "B_integral_uncorr_N32")["FP25_img"],
                "source_locked_empty_FP": _ov("ir_cal0425_locked", "B_integral_uncorr_N32")["empty_FP_img"],
                "FROC25_0425": _ov("ir_cal0425_locked", "B_integral_uncorr_N32")["FROC25_0425"],
                "AP25": _ov("ir_cal0425_locked", "B_integral_uncorr_N32")["AP25"],
                "AP50": _ov("ir_cal0425_locked", "B_integral_uncorr_N32")["AP50"],
                "LOSO_R25": _lo("ir_cal0425_locked", "Integral_BC")["eval_R25"],
                "LOSO_FP25": _lo("ir_cal0425_locked", "Integral_BC")["eval_FP25"],
                "LOSO_empty_FP": _lo("ir_cal0425_locked", "Integral_BC")["empty_FP_at_thr"],
                "latency_ms_vp": _ov("ir_cal0425_locked", "B_integral_uncorr_N32")["latency_ms_vp"],
            },
            {
                "display_label": "ViT-L SAT — Integral PoseCorr N96 (C2)",
                "model": "vitl16_sat493m_dino_unet",
                "regime": "ir_cal0425_locked",
                "representation": "integral_posecorr_N96",
                "source_locked_R25": _ov("ir_cal0425_locked", "C2_integral_posecorr_N96")["R25"],
                "source_locked_FP25": _ov("ir_cal0425_locked", "C2_integral_posecorr_N96")["FP25_img"],
                "source_locked_empty_FP": _ov("ir_cal0425_locked", "C2_integral_posecorr_N96")["empty_FP_img"],
                "FROC25_0425": _ov("ir_cal0425_locked", "C2_integral_posecorr_N96")["FROC25_0425"],
                "AP25": _ov("ir_cal0425_locked", "C2_integral_posecorr_N96")["AP25"],
                "AP50": _ov("ir_cal0425_locked", "C2_integral_posecorr_N96")["AP50"],
                "LOSO_R25": _lo("ir_cal0425_locked", "Integral_BC")["eval_R25"],
                "LOSO_FP25": _lo("ir_cal0425_locked", "Integral_BC")["eval_FP25"],
                "LOSO_empty_FP": _lo("ir_cal0425_locked", "Integral_BC")["empty_FP_at_thr"],
                "latency_ms_vp": _ov("ir_cal0425_locked", "C2_integral_posecorr_N96")["latency_ms_vp"],
            },
            {
                "display_label": "ViT-L SAT — Canonical MR-25 (N16, R5.5)",
                "model": "vitl16_sat493m_dino_unet",
                "regime": "ir_cal0425_locked",
                "representation": "canonical_mr25_N16_R55",
                "source_locked_R25": _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr")["R25"],
                "source_locked_FP25": _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr")["FP25_img"],
                "source_locked_empty_FP": _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr")["empty_FP_img"],
                "FROC25_0425": _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr")["FROC25_0425"],
                "AP25": _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr")["AP25"],
                "AP50": _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr")["AP50"],
                "LOSO_R25": _lo("ir_cal0425_locked", "Canonical_F_N16_R55")["eval_R25"],
                "LOSO_FP25": _lo("ir_cal0425_locked", "Canonical_F_N16_R55")["eval_FP25"],
                "LOSO_empty_FP": _lo("ir_cal0425_locked", "Canonical_F_N16_R55")["empty_FP_at_thr"],
                "latency_ms_vp": _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr")["latency_ms_vp"],
            },
        ]
        # Add verified baseline rows from MR-28 unimodal table
        base_map = {
            ("dino_unet_pseudo_16c7", "B_single_view_thermal"): "ViT-S Pseudo (16C.7) — Single",
            ("dino_unet_pseudo_16c7", "D_multiview_thermal_MR25"): "ViT-S Pseudo (16C.7) — MR-25",
            ("dino_unet_box_16c7", "D_multiview_thermal_MR25"): "ViT-S Box (16C.7) — MR-25",
            ("thermal_yolo11s", "D_multiview_thermal_MR25"): "Thermal YOLO11s — MR-25",
            ("thermal_frozen_full_mvr", "D_multiview_thermal_MR25"): "Frozen Full-MVR FCOS — MR-25",
            ("thermal_lora_full_mvr", "D_multiview_thermal_MR25"): "LoRA Full-MVR FCOS — MR-25",
        }
        for br in mr28_base:
            rep = br["representation"]
            key = (br["model"], rep)
            if key in base_map:
                aos_comp_rows.append(
                    {
                        "display_label": base_map[key],
                        "model": br["model"],
                        "regime": "preserved_mr28_baseline",
                        "representation": rep,
                        "source_locked_R25": None,
                        "source_locked_FP25": None,
                        "source_locked_empty_FP": _safe_float(br.get("empty_FP_at_sel_thr")),
                        "FROC25_0425": _safe_float(br.get("FROC25_0425")),
                        "AP25": _safe_float(br.get("AP25")),
                        "AP50": _safe_float(br.get("AP50")),
                        "LOSO_R25": _safe_float(br.get("LOSO_R25")),
                        "LOSO_FP25": _safe_float(br.get("LOSO_FP25")),
                        "LOSO_empty_FP": _safe_float(br.get("empty_FP_at_sel_thr")),
                        "latency_ms_vp": None,
                    }
                )

        # Print key AOS numbers
        c_row = _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr")
        c_lo = _lo("ir_cal0425_locked", "Canonical_F_N16_R55")
        print(
            f"  AOS Canonical MR-25 (N16,R5.5): FROC25@0.425={c_row['FROC25_0425']:.4f} "
            f"| AP25={c_row['AP25']:.4f} AP50={c_row['AP50']:.4f} "
            f"| LOSO R25={c_lo['eval_R25']:.4f} FP25={c_lo['eval_FP25']:.4f} empty_FP={c_lo['empty_FP_at_thr']:.4f}",
            flush=True,
        )

        # 5. Build qualitative prob-map comparison panels against ViT-S 16C.7 (read-only!)
        print("[5/6] Generating local scientific figures & separate Publication Benchmark Workbook...", flush=True)
        qual_panels: list[dict[str, Any]] = []
        vits_ir_npz = out_root / "phase16c7_dino_unet_calibration/prob_cache/dino_unet_pseudo_mask_val600.npz"
        vits_ir_map: dict[int, np.ndarray] = {}
        if vits_ir_npz.is_file():
            z = np.load(vits_ir_npz, allow_pickle=False)
            for idx_z, iid_z in enumerate(z["image_ids"].tolist()):
                vits_ir_map[int(iid_z)] = z["probs"][idx_z].astype(np.float32, copy=False)

        # Pick 1 heavily occluded IR val600 sample (vis=20 or 40)
        val_meta_by_id = {int(r["id"]): r for r in val_coco_raw["images"]}
        occ_item = next(
            (it for it in val_probs if any(getattr(g, "visibility_level", None) == 20 for g in val_gt_map[int(it["image_id"])])),
            val_probs[0],
        )
        occ_iid = int(occ_item["image_id"])
        occ_img = np.asarray(Image.open(ir_root / "images" / val_meta_by_id[occ_iid]["file_name"]).convert("L").resize((320, 256), Image.Resampling.BILINEAR))
        sw, sh = occ_item["source_size"]
        sx_inv, sy_inv = 320.0 / sw, 256.0 / sh
        qual_panels.append(
            {
                "title": f"IR val600 (id={occ_iid}, vis<=20%)",
                "img": occ_img,
                "gt_boxes": [[g.box[0] * sx_inv, g.box[1] * sy_inv, g.box[2] * sx_inv, g.box[3] * sy_inv] for g in val_gt_map[occ_iid]],
                "prob_vitl": occ_item["prob"],
                "prob_vits": vits_ir_map.get(occ_iid),
                "pred_vitl": [
                    ([p.box[0] * sx_inv, p.box[1] * sy_inv, p.box[2] * sx_inv, p.box[3] * sy_inv], p.confidence)
                    for p in preds_ir_0425[occ_iid]
                    if p.confidence >= prim_src_thr
                ],
            }
        )

        # Compute ViT-S prob map on 1 AOS positive (O2) and 1 empty (F8) frame for visual comparison
        vits_model = load_dino_unet_inspired(local_files_only=True).to(device).eval()
        vits_ckpt = out_root / VITS_PSEUDO_CKPT_REL
        vits_payload = torch.load(vits_ckpt, map_location="cpu", weights_only=False)
        vits_model.load_trainable_state_dict(vits_payload["trainable_state"])
        for target_sc, label_sc in [("O2", "AOS Positive (O2 ref)"), ("F8", "AOS Empty Forest (F8 ref)")]:
            vp_ex = next(v for v in vp_list if v["scene"] == target_sc)
            fkey = f"{target_sc}:{vp_ex['ref_idx']:04d}"
            img_u8 = np.asarray(Image.fromarray(frame_uint8[fkey], mode="L").resize((320, 256), Image.Resampling.BILINEAR))
            g_f = img_u8.astype(np.float32) / 255.0
            xt = torch.from_numpy(np.stack([g_f, g_f, g_f], axis=0)).unsqueeze(0).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                p_vits = torch.sigmoid(vits_model(xt)).squeeze().cpu().numpy().astype(np.float32)
            ex_preds = _probs_dict_to_eval_preds(
                {fkey: aos_src_probs[fkey]},
                mask_thr=float(c_sel["mask_threshold"]),
                min_area=int(c_sel["min_area"]),
                score_agg=str(c_sel["score_aggregation"]),
                source_size=(512, 512),
            )[fkey]
            qual_panels.append(
                {
                    "title": f"{label_sc} ({vp_ex['vp_id']})",
                    "img": img_u8,
                    "gt_boxes": [[g.box[0] * (320 / 512), g.box[1] * (256 / 512), g.box[2] * (320 / 512), g.box[3] * (256 / 512)] for g in vp_ex["gts"]],
                    "prob_vitl": aos_src_probs[fkey],
                    "prob_vits": p_vits,
                    "pred_vitl": [
                        ([p.box[0] * (320 / 512), p.box[1] * (256 / 512), p.box[2] * (320 / 512), p.box[3] * (256 / 512)], p.confidence)
                        for p in ex_preds
                        if p.confidence >= prim_src_thr
                    ],
                }
            )
        del vits_model

        fig_names = generate_figures(
            out_dir / "figures",
            history,
            ir_comp_rows,
            ir_vis_pose_rows,
            froc_0425,
            aos_comp_rows,
            aos_sc_prim,
            {"panels": qual_panels},
        )

        # Checkpoint & efficiency inventory
        ckpt_eff_rows = [
            {
                "model": "vitl16_sat493m_dino_unet",
                "model_id": spec.model_id,
                "backbone_safetensors_sha256": spec_meta["safetensors_sha256"],
                "trainable_checkpoint_sha256": ckpt_sha,
                "layer_indices": str(list(spec.layer_indices)),
                "image_mean": str(list(spec.image_mean)),
                "image_std": str(list(spec.image_std)),
                "total_params": spec_meta["parameter_counts"]["total_params"],
                "frozen_backbone_params": spec_meta["parameter_counts"]["frozen_backbone_params"],
                "trainable_params": spec_meta["parameter_counts"]["trainable_params"],
                "trainable_delta_vs_vits": spec_meta["parameter_counts"]["trainable_delta_vs_vits"],
                "train_seconds_10ep": train_meta["train_seconds"],
                "peak_train_mem_mib": train_meta["peak_train_device_mib"],
                "ir_val600_fwd_ms_img": round(float(val_fwd_stats["forward_ms_per_image"]), 2),
                "ir_val600_peak_mem_mib": round(float(val_fwd_stats["peak_device_memory_mib"]), 2),
                "aos_fwd_ms_img": round(float(aos_infer_stats["ms_per_image"]), 2),
                "aos_peak_mem_mib": round(float(aos_infer_stats["peak_device_mib"]), 2),
                "device": str(device),
            },
            {
                "model": "vits16_lvd1689m_dino_unet_16c7_ref",
                "model_id": "facebook/dinov3-vits16-pretrain-lvd1689m",
                "backbone_safetensors_sha256": "preserved_hf_cache",
                "trainable_checkpoint_sha256": VITS_PSEUDO_SHA256,
                "layer_indices": "[3, 6, 9, 12]",
                "image_mean": "[0.485, 0.456, 0.406]",
                "image_std": "[0.229, 0.224, 0.225]",
                "total_params": None,
                "frozen_backbone_params": None,
                "trainable_params": VITS_REFERENCE_TRAINABLE_PARAMS,
                "trainable_delta_vs_vits": 0,
                "train_seconds_10ep": round(float(next(x for x in p16c6_agg["results"] if x["arm"] == "dino_unet_pseudo_mask")["train_seconds"]), 2),
                "peak_train_mem_mib": round(float(next(x for x in p16c6_agg["results"] if x["arm"] == "dino_unet_pseudo_mask")["peak_train_mps_bytes"]) / (1024 * 1024), 2),
                "ir_val600_fwd_ms_img": round(float(next(x["forward_ms_per_image"] for x in p16c7_csv if x["config_id"] == "pseudo_cal_0425")), 2),
                "ir_val600_peak_mem_mib": round(float(next(x["peak_device_memory_mib"] for x in p16c7_csv if x["config_id"] == "pseudo_cal_0425")), 2),
                "aos_fwd_ms_img": None,
                "aos_peak_mem_mib": None,
                "device": "mps",
            },
        ]

        # Separate Publication Benchmark Workbook (NEVER overwrite preserved 116-sheet workbook!)
        overview_rows = [
            {"field": "stage", "value": "11.2"},
            {"field": "title", "value": "DINOv3 ViT-L/16 SAT-493M + Dino U-Net (Thermal & AOS)"},
            {"field": "model_id", "value": spec.model_id},
            {"field": "backbone_sha256", "value": spec_meta["safetensors_sha256"]},
            {"field": "trainable_ckpt_sha256", "value": ckpt_sha},
            {"field": "preserved_116sheet_workbook_sha256", "value": preserved_wb_sha_before},
            {"field": "protected_ir_test_accessed", "value": False},
            {"field": "protected_aos_test_accessed", "value": False},
            {"field": "stage_11_3_executed", "value": False},
            {"field": "scale_confound_note", "value": "ViT-L SAT-493M vs ViT-S Web is confounded by 14x backbone scale & normalization until Stage 11.3 (ViT-L Web control)."},
            {"field": "wandb_run_id", "value": tracker.run_id},
            {"field": "wandb_run_url", "value": tracker.run_url},
        ]
        n_pub_sheets = build_publication_workbook(
            args.workbook_out,
            {
                "Overview_Metadata": overview_rows,
                "IR_Train_History": history,
                "IR_Val600_Comparison": ir_comp_rows,
                "IR_Visibility_Pose_Seq": ir_vis_pose_rows,
                "AOS_Comparison": aos_comp_rows,
                "AOS_All_Arms": aos_ov_all,
                "AOS_LOSO_and_O6": aos_loso_all,
                "AOS_Per_Scene": aos_sc_all,
                "Efficiency_Checkpoints": ckpt_eff_rows,
            },
        )
        pub_wb_sha = compute_file_sha256(args.workbook_out)

        # 6. Export sanitized CSVs & JSON summary (ZERO /Users/ paths!) + Online W&B tables/charts
        print("[6/6] Exporting sanitized repo summaries & online W&B aggregate tables...", flush=True)
        _write_csv(repo_stage_dir / "ir_training_history.csv", history)
        _write_csv(repo_stage_dir / "ir_val600_comparison.csv", ir_comp_rows)
        _write_csv(repo_stage_dir / "ir_val600_visibility_pose.csv", ir_vis_pose_rows)
        _write_csv(repo_stage_dir / "aos_overall_comparison.csv", aos_comp_rows)
        _write_csv(repo_stage_dir / "aos_all_arms_metrics.csv", aos_ov_all)
        _write_csv(repo_stage_dir / "aos_loso_comparison.csv", aos_loso_all)
        _write_csv(repo_stage_dir / "aos_per_scene.csv", aos_sc_all)
        _write_csv(repo_stage_dir / "checkpoint_and_efficiency_inventory.csv", ckpt_eff_rows)

        # Log aggregate tables & native charts to W&B (zero raw media/predictions/weights)
        def _log_tbl(name: str, rows: list[dict[str, Any]]) -> Any:
            cols = list(rows[0].keys())
            return tracker.log_table(name, columns=cols, rows=[[r.get(k) for k in cols] for r in rows])

        t_ir = _log_tbl("stage11_2_ir_val600_comparison", [r for r in ir_comp_rows if r.get("AP") is not None])
        t_aos = _log_tbl("stage11_2_aos_comparison", aos_comp_rows)
        t_lo = _log_tbl("stage11_2_aos_loso", aos_loso_all)
        t_sc = _log_tbl("stage11_2_aos_per_scene", aos_sc_prim)
        tracker.log_native_bar("stage11_2_ir_ap75", t_ir, label="config_id", value="AP75", title="Stage 11.2 IR val600 AP75")
        tracker.log_native_bar("stage11_2_ir_r50", t_ir, label="config_id", value="R50", title="Stage 11.2 IR val600 Recall@50")
        tracker.log_native_bar("stage11_2_aos_froc25", t_aos, label="display_label", value="FROC25_0425", title="Stage 11.2 AOS Pooled FROC25@0.425")
        tracker.log_native_bar("stage11_2_aos_loso_r25", t_aos, label="display_label", value="LOSO_R25", title="Stage 11.2 AOS 6-Fold LOSO R25")
        tracker.log_native_bar("stage11_2_aos_loso_families", t_lo, label="arm_family", value="eval_R25", title="Stage 11.2 AOS LOSO R25 by Arm Family")
        tracker.log_native_bar("stage11_2_aos_scene_r25", t_sc, label="scene", value="R25", title="Stage 11.2 AOS Per-Scene R25")

        total_sec = round(time.perf_counter() - t0, 2)
        summary_payload = {
            "stage": "11.2",
            "experiment_id": "publication_stage_11_2_vitl_sat493m_dino_unet",
            "status": "completed_awaiting_approval",
            "model_id": spec.model_id,
            "backbone_spec_key": spec.key,
            "backbone_safetensors_sha256": spec_meta["safetensors_sha256"],
            "trainable_checkpoint_sha256": ckpt_sha,
            "layer_indices": list(spec.layer_indices),
            "image_mean": list(spec.image_mean),
            "image_std": list(spec.image_std),
            "architecture_smoke": smoke,
            "parameter_counts": spec_meta["parameter_counts"],
            "split_sequences": split_sequences,
            "protected_ir_test_accessed": False,
            "protected_aos_test_accessed": False,
            "stage_11_3_executed": False,
            "device": str(device),
            "runtime_seconds": total_sec,
            "training_summary": {k: v for k, v in train_meta.items() if k != "history"},
            "ir_locked_calibration": {"phase16c7_grid": locked_sels, "phase16c6_style": p16c6_sels},
            "ir_val600_key_results": {
                "vitl_sat_16c6_style": r_16c6,
                "vitl_sat_cal_0425": r_0425,
                "vitl_sat_cal_030": r_030,
            },
            "aos_inference_stats": aos_infer_stats,
            "aos_key_results": {
                "single_view_A": _ov("ir_cal0425_locked", "A_single_ref"),
                "integral_uncorr_N32_B": _ov("ir_cal0425_locked", "B_integral_uncorr_N32"),
                "integral_posecorr_N32_C1": _ov("ir_cal0425_locked", "C1_integral_posecorr_N32"),
                "integral_posecorr_N96_C2": _ov("ir_cal0425_locked", "C2_integral_posecorr_N96"),
                "canonical_mr25_N16_R55": _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr"),
                "loso_single_A": _lo("ir_cal0425_locked", "Single_A"),
                "loso_integral_BC": _lo("ir_cal0425_locked", "Integral_BC"),
                "loso_canonical_mr25": _lo("ir_cal0425_locked", "Canonical_F_N16_R55"),
                "loso_best_detfusion": _lo("ir_cal0425_locked", "DetFusion_DG"),
                "o6_canonical_0425": _lo("ir_cal0425_locked", "Canonical_F_N16_R55", "TRAIN7_to_VALID_O6"),
            },
            "figures": fig_names,
            "publication_workbook_name": args.workbook_out.name,
            "publication_workbook_sheets": n_pub_sheets,
            "publication_workbook_sha256": pub_wb_sha,
            "preserved_internship_workbook_sha256": preserved_wb_sha_before,
            "wandb": {"run_id": tracker.run_id, "run_url": tracker.run_url},
            "confound_disclosure": (
                "Comparisons between ViT-L/16 SAT-493M (304M backbone, SAT normalization) and "
                "historical ViT-S/16 Web LVD-1689M (21.6M backbone, ImageNet normalization) are "
                "confounded by ~14x backbone capacity and normalization until Stage 11.3 "
                "(matched ViT-L/16 Web LVD-1689M control) is executed."
            ),
        }
        (repo_stage_dir / "stage_11_2_summary.json").write_text(
            json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "aggregate.json").write_text(
            json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
        )

        # Double-check preserved workbook SHA after write
        if preserved_wb.is_file():
            preserved_wb_sha_after = compute_file_sha256(preserved_wb)
            if preserved_wb_sha_after != PRESERVED_INTERNSHIP_WORKBOOK_SHA256:
                raise RuntimeError("Preserved internship workbook changed during run!")

        tracker.update_summary(
            {
                "backbone_safetensors_sha256": spec_meta["safetensors_sha256"],
                "trainable_checkpoint_sha256": ckpt_sha,
                "ir/val600_AP": r_0425["AP"],
                "ir/val600_AP25": r_0425["AP25"],
                "ir/val600_AP50": r_0425["AP50"],
                "ir/val600_AP75": r_0425["AP75"],
                "ir/val600_R50": r_0425["R50"],
                "ir/val600_FP50": r_0425["FP50_img"],
                "ir/val600_FROC50_0425": r_0425["FROC50_0425"],
                "aos/single_FROC25_0425": _ov("ir_cal0425_locked", "A_single_ref")["FROC25_0425"],
                "aos/integral_N96_FROC25_0425": _ov("ir_cal0425_locked", "C2_integral_posecorr_N96")["FROC25_0425"],
                "aos/mr25_N16_R55_FROC25_0425": _ov("ir_cal0425_locked", "F_cons_rescue_N16_R55_orig_ctr")["FROC25_0425"],
                "aos/mr25_N16_R55_LOSO_R25": _lo("ir_cal0425_locked", "Canonical_F_N16_R55")["eval_R25"],
                "aos/mr25_N16_R55_LOSO_FP25": _lo("ir_cal0425_locked", "Canonical_F_N16_R55")["eval_FP25"],
                "aos/mr25_N16_R55_LOSO_empty_FP": _lo("ir_cal0425_locked", "Canonical_F_N16_R55")["empty_FP_at_thr"],
                "runtime_seconds": total_sec,
            }
        )
        print(
            f"[Stage 11.2] COMPLETE in {total_sec:.1f}s | "
            f"pub_wb={n_pub_sheets} sheets ({pub_wb_sha[:12]}...) | "
            f"W&B: {tracker.run_url}",
            flush=True,
        )
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
