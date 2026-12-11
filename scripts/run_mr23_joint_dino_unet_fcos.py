#!/usr/bin/env python3
"""MR-23: Controlled Four-Arm Joint FCOS Detection and Dino U-Net Segmentation Thermal Pilot.

Evaluates on ForestPersonsIR train400 / calibration100 / val600 (protected test1376 strictly
locked via assert_mr23_split_allowed):

- Arm A: Frozen DINOv3 ViT-S/16 + Full-MVR (stride 16) + FCOS head
- Arm B: Frozen DINOv3 ViT-S/16 + Dino U-Net decoder (stride 8) + FCOS head
- Arm C: Frozen DINOv3 ViT-S/16 + Dino U-Net decoder + thermal Otsu pseudo-mask seg head
- Arm D: Frozen DINOv3 ViT-S/16 + shared Dino U-Net decoder + joint FCOS & seg heads
  optimizing L_total = L_FCOS + lambda_seg * L_segmentation across lambda_seg in
  {0.0 [diagnostic equivalence check to Arm B], 0.1, 0.5, 1.0}.

All arms share identical frozen DINOv3 weights, matched 256x320 resolution, identical train400
exposure/flips, FP32 precision, AdamW lr=3e-4, 10 epochs, controlled seed, and identical
shared-decoder initial weights across Arms B/C/D.

All thresholds and post-processing parameters (including all 5 joint inference modes:
fcos_only, seg_only, seg_assisted_fcos_conf, seg_assisted_box_refine, det_level_fusion) are
selected strictly on calibration100 (<=0.425 and <=0.30 FP/img); val600 is used solely for
evaluation and error/occlusion-bias analysis. Mandatory online W&B tracking (aggregate-only),
6 local visualizations, 51-sheet cumulative workbook update, and sanitized repo exports.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import resource
import sys
import time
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
from transformers import AutoImageProcessor, AutoModel

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from forestpersons.detection import box_iou
from forestpersons.dinov3_detector import build_fcos_targets, decode_fcos_predictions
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    SAR_FP_BUDGETS,
    evaluate_pycocotools,
    evaluate_sar_detection_suite,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.joint_dino_unet_fcos import (
    ArmAFullMVRFCOS,
    DinoUNetJointFCOS,
    JointDetectionSegmentationLoss,
    apply_seg_assisted_box_refinement,
    apply_seg_assisted_fcos_confidence,
    assert_mr23_split_allowed,
    extract_frozen_dinov3_grids,
    fuse_fcos_and_seg_detections,
    preprocess_info_for_size,
)
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.segmentation import (
    DINO_MODEL_ID,
    load_coco_split,
    mask_probabilities_to_detections,
    verify_split_sequences,
)
from forestpersons.segmentation.thermal_pseudo_masks import build_thermal_box_or_pseudo_mask

IMG_H, IMG_W = 256, 320
SEG_MASK_THRS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
SEG_MIN_AREAS = (8, 16, 32, 64)
SEG_AGGS = ("mean", "p90", "max")
SEG_SCORE_THRS = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.99)
FCOS_SCORE_THRS = tuple(round(float(x), 3) for x in np.linspace(0.05, 0.97, 47))
FP_BUDGETS_CAL = (0.425, 0.30)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


def _dev_mem_mib(device: torch.device) -> float:
    if device.type == "mps":
        return float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def _clean_val(val: Any) -> Any:
    if isinstance(val, (float, np.floating)) and (math.isnan(float(val)) or math.isinf(float(val))):
        return None
    return val


# ---------------------------------------------------------------------------
# 1. Preload ForestPersonsIR splits + pre-extract mathematically identical frozen DINOv3 grids
# ---------------------------------------------------------------------------
def load_split_records(dataset_root: Path, split: str) -> list[dict[str, Any]]:
    assert_mr23_split_allowed(split)
    data = load_coco_split(dataset_root, split)
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in data["annotations"]:
        if float(ann["bbox"][2]) > 0 and float(ann["bbox"][3]) > 0:
            anns_by_img[int(ann["image_id"])].append(ann)

    records: list[dict[str, Any]] = []
    for rec in sorted(data["images"], key=lambda r: int(r["id"])):
        iid = int(rec["id"])
        fn = str(rec["file_name"])
        seq = fn.split("/")[0] if "/" in fn else "unknown"
        with Image.open(dataset_root / "images" / fn) as im:
            gray = im.convert("L")
            sw, sh = gray.size
            resized = gray.resize((IMG_W, IMG_H), Image.Resampling.BILINEAR)
        gray_np = np.asarray(resized, dtype=np.float32) / 255.0
        anns = anns_by_img.get(iid, [])
        mask_np, mstats = build_thermal_box_or_pseudo_mask(gray_np, anns, (sw, sh), mode="thermal_pseudo_mask")

        eval_gts: list[EvaluationGroundTruth] = []
        raw_gts: list[dict[str, Any]] = []
        for ann in anns:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            vis = ann.get("visibility_level")
            if vis is None and isinstance(ann.get("attributes"), dict):
                vis = ann["attributes"].get("visibility")
            if vis is None and isinstance(ann.get("metadata"), dict):
                vis = ann["metadata"].get("visibility_level")
            vis_int = int(vis) if vis is not None else None
            box_xyxy = [x, y, x + w, y + h]
            eval_gts.append(EvaluationGroundTruth(iid, int(ann["id"]), box_xyxy, vis_int))
            raw_gts.append({"box": box_xyxy, "visibility_level": vis_int})

        info = preprocess_info_for_size(sw, sh, IMG_H, IMG_W)
        # Precompute stride-16 and stride-8 FCOS targets (unflipped + flipped for train)
        t16 = build_fcos_targets(raw_gts, info, stride=16)[:4]
        t8 = build_fcos_targets(raw_gts, info, stride=8)[:4]

        flipped_gts = [{"box": [sw - g["box"][2], g["box"][1], sw - g["box"][0], g["box"][3]], "visibility_level": g["visibility_level"]} for g in raw_gts]
        t16_f = build_fcos_targets(flipped_gts, info, stride=16)[:4]
        t8_f = build_fcos_targets(flipped_gts, info, stride=8)[:4]

        records.append({
            "image_id": iid,
            "file_name": fn,
            "sequence": seq,
            "source_size": (sw, sh),
            "info": info,
            "gray": gray_np,
            "mask": mask_np,
            "mask_stats": mstats,
            "eval_gts": eval_gts,
            "t16": t16,
            "t8": t8,
            "t16_flip": t16_f,
            "t8_flip": t8_f,
        })
    return records


@torch.inference_mode()
def preextract_frozen_features(
    backbone: torch.nn.Module,
    records: list[dict[str, Any]],
    *,
    image_mean: torch.Tensor,
    image_std: torch.Tensor,
    device: torch.device,
    include_flips: bool,
    batch_size: int = 8,
) -> dict[tuple[int, bool], tuple[torch.Tensor, torch.Tensor]]:
    """Extract frozen DINOv3 (3,6,9,12) features once in FP16 RAM (exact equivalence to live forward)."""

    cache: dict[tuple[int, bool], tuple[torch.Tensor, torch.Tensor]] = {}
    modes = (False, True) if include_flips else (False,)
    for flip in modes:
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            imgs = []
            for rec in chunk:
                g = np.ascontiguousarray(rec["gray"][:, ::-1]) if flip else rec["gray"]
                imgs.append(np.stack([g, g, g], axis=0))
            x_t = torch.from_numpy(np.stack(imgs)).to(device)
            raw_g, mvr_g = extract_frozen_dinov3_grids(
                backbone, x_t, image_mean=image_mean, image_std=image_std
            )
            raw_cpu = raw_g.half().cpu()
            mvr_cpu = mvr_g.half().cpu()
            for i, rec in enumerate(chunk):
                cache[(rec["image_id"], flip)] = (raw_cpu[i], mvr_cpu[i])
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    return cache


# ---------------------------------------------------------------------------
# 2. Controlled Training Loop (Identical Exposure, Flips, Optimizer, Precision, Seed)
# ---------------------------------------------------------------------------
def train_arm(
    arm_id: str,
    model: torch.nn.Module,
    *,
    is_arm_a: bool,
    lambda_seg: float,
    train_records: list[dict[str, Any]],
    feat_cache: dict[tuple[int, bool], tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    tracker: ExperimentTracker,
    ckpt_dir: Path,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    criterion = JointDetectionSegmentationLoss(lambda_seg=lambda_seg)

    has_fcos = is_arm_a or getattr(model, "enable_fcos_head", False)
    has_seg = (not is_arm_a) and getattr(model, "enable_seg_head", False)
    shared_params = (
        [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("fcos_head.", "full_resolution."))]
        if (has_fcos and has_seg) else []
    )

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    peak_mem = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        # Deterministic per-epoch permutation & flip schedule IDENTICAL across all arms!
        perm_rng = random.Random(seed + epoch * 1009)
        order = list(range(len(train_records)))
        perm_rng.shuffle(order)

        ep_tot = ep_fcos = ep_cls = ep_box = ep_ctr = ep_seg = ep_bce = ep_dice = 0.0
        steps = 0
        grad_ratio_sample = None

        for b_start in range(0, len(order), batch_size):
            batch_idxs = order[b_start : b_start + batch_size]
            xs, masks, raw_gs, mvr_gs = [], [], [], []
            clss, boxs, ctrs, poss = [], [], [], []
            for idx in batch_idxs:
                rec = train_records[idx]
                flip_rng = random.Random(seed + epoch * len(train_records) + idx)
                do_flip = flip_rng.random() < 0.5
                g = np.ascontiguousarray(rec["gray"][:, ::-1]) if do_flip else rec["gray"]
                m = np.ascontiguousarray(rec["mask"][:, ::-1]) if do_flip else rec["mask"]
                xs.append(np.stack([g, g, g], axis=0))
                masks.append(m[None, ...])
                rg, mg = feat_cache[(rec["image_id"], do_flip)]
                raw_gs.append(rg.float())
                mvr_gs.append(mg.float())
                if is_arm_a:
                    c, b, ct, pm = rec["t16_flip"] if do_flip else rec["t16"]
                else:
                    c, b, ct, pm = rec["t8_flip"] if do_flip else rec["t8"]
                clss.append(c); boxs.append(b); ctrs.append(ct); poss.append(pm)

            x_t = torch.from_numpy(np.stack(xs)).to(device)
            seg_t = torch.from_numpy(np.stack(masks)).to(device) if has_seg else None
            cls_t = torch.stack(clss).to(device) if has_fcos else None
            box_t = torch.stack(boxs).to(device) if has_fcos else None
            ctr_t = torch.stack(ctrs).to(device) if has_fcos else None
            pos_t = torch.stack(poss).to(device) if has_fcos else None

            optimizer.zero_grad(set_to_none=True)
            if is_arm_a:
                out = model(x_t, mvr_norm_grids=torch.stack(mvr_gs).to(device))
            else:
                out = model(x_t, raw_semantic_grids=torch.stack(raw_gs).to(device))

            losses = criterion(
                out,
                cls_targets=cls_t,
                box_targets=box_t,
                center_targets=ctr_t,
                pos_mask=pos_t,
                seg_targets=seg_t,
            )
            loss = losses["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {arm_id} epoch {epoch}")

            # Measure shared-decoder gradient norm ratio once per epoch on first batch (diagnostic)
            if steps == 0 and shared_params and lambda_seg > 0.0:
                optimizer.zero_grad(set_to_none=True)
                losses["fcos_loss"].backward(retain_graph=True)
                gn_f = float(torch.sqrt(sum(p.grad.pow(2).sum() for p in shared_params if p.grad is not None)).item())
                optimizer.zero_grad(set_to_none=True)
                (lambda_seg * losses["seg_loss"]).backward(retain_graph=True)
                gn_s = float(torch.sqrt(sum(p.grad.pow(2).sum() for p in shared_params if p.grad is not None)).item())
                grad_ratio_sample = gn_s / max(gn_f, 1e-9)
                optimizer.zero_grad(set_to_none=True)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            optimizer.step()

            ep_tot += float(loss.detach().cpu())
            if has_fcos:
                ep_fcos += float(losses["fcos_loss"].detach().cpu())
                ep_cls += float(losses["fcos_cls_loss"].detach().cpu())
                ep_box += float(losses["fcos_box_loss"].detach().cpu())
                ep_ctr += float(losses["fcos_center_loss"].detach().cpu())
            if has_seg:
                ep_seg += float(losses["seg_loss"].detach().cpu())
                ep_bce += float(losses["seg_bce_loss"].detach().cpu())
                ep_dice += float(losses["seg_dice_loss"].detach().cpu())
            steps += 1
            peak_mem = max(peak_mem, _dev_mem_mib(device))

        if device.type == "mps":
            torch.mps.synchronize()
        row = {
            "arm_id": arm_id,
            "epoch": epoch,
            "total_loss": round(ep_tot / max(steps, 1), 5),
            "fcos_loss": round(ep_fcos / max(steps, 1), 5) if has_fcos else None,
            "fcos_cls_loss": round(ep_cls / max(steps, 1), 5) if has_fcos else None,
            "fcos_box_loss": round(ep_box / max(steps, 1), 5) if has_fcos else None,
            "fcos_center_loss": round(ep_ctr / max(steps, 1), 5) if has_fcos else None,
            "seg_loss": round(ep_seg / max(steps, 1), 5) if has_seg else None,
            "seg_bce_loss": round(ep_bce / max(steps, 1), 5) if has_seg else None,
            "seg_dice_loss": round(ep_dice / max(steps, 1), 5) if has_seg else None,
            "weighted_seg_to_fcos_grad_ratio": round(grad_ratio_sample, 4) if grad_ratio_sample is not None else None,
        }
        history.append(row)
        log_d = {f"train/{arm_id}/{k}": v for k, v in row.items() if k not in {"arm_id", "epoch"} and v is not None}
        tracker.log(log_d)

    train_s = time.perf_counter() - t_start
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = ckpt_dir / f"{arm_id}.pt"
    tstate = model.trainable_state_dict()
    torch.save({
        "arm_id": arm_id,
        "lambda_seg": lambda_seg,
        "seed": seed,
        "epochs": epochs,
        "trainable_params": model.trainable_parameter_count(),
        "trainable_state": tstate,
        "history": history,
    }, ckpt_p)
    print(
        f"  [{arm_id}] done in {train_s:.1f}s | ep10 tot={history[-1]['total_loss']:.4f} "
        f"fcos={history[-1]['fcos_loss']} seg={history[-1]['seg_loss']} grad_ratio={history[-1]['weighted_seg_to_fcos_grad_ratio']}",
        flush=True,
    )
    return {
        "arm_id": arm_id,
        "lambda_seg": lambda_seg,
        "trainable_params": int(model.trainable_parameter_count()),
        "train_seconds": round(train_s, 2),
        "peak_train_mem_mib": round(peak_mem, 1),
        "ckpt_path": str(ckpt_p),
        "weights_sha256": state_sha256(tstate),
        "history": history,
    }


@torch.inference_mode()
def infer_raw_outputs(
    model: torch.nn.Module,
    *,
    is_arm_a: bool,
    records: list[dict[str, Any]],
    feat_cache: dict[tuple[int, bool], tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[int, dict[str, Any]]:
    """Run deterministic inference on records, returning low-threshold FCOS dets and FP32 seg prob maps."""

    model.eval()
    has_fcos = is_arm_a or getattr(model, "enable_fcos_head", False)
    has_seg = (not is_arm_a) and getattr(model, "enable_seg_head", False)
    stride = 16 if is_arm_a else 8
    out_map: dict[int, dict[str, Any]] = {}

    for start in range(0, len(records), 8):
        chunk = records[start : start + 8]
        xs = [np.stack([r["gray"], r["gray"], r["gray"]], axis=0) for r in chunk]
        x_t = torch.from_numpy(np.stack(xs)).to(device)
        if is_arm_a:
            mvr_g = torch.stack([feat_cache[(r["image_id"], False)][1].float() for r in chunk]).to(device)
            res = model(x_t, mvr_norm_grids=mvr_g)
        else:
            raw_g = torch.stack([feat_cache[(r["image_id"], False)][0].float() for r in chunk]).to(device)
            res = model(x_t, raw_semantic_grids=raw_g)

        for i, rec in enumerate(chunk):
            iid = rec["image_id"]
            entry: dict[str, Any] = {"source_size": rec["source_size"]}
            if has_fcos:
                entry["fcos_dets"] = decode_fcos_predictions(
                    res["class_logits"][i],
                    res["box_raw"][i],
                    res["centerness_logits"][i],
                    rec["info"],
                    conf_threshold=0.02,
                    nms_threshold=0.50,
                    topk=100,
                    stride=stride,
                )
            if has_seg:
                entry["prob_map"] = torch.sigmoid(res["seg_logits"][i, 0]).cpu().numpy().astype(np.float32)
            out_map[iid] = entry
    return out_map


@torch.inference_mode()
def benchmark_live_e2e_latency(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    device: torch.device,
    *,
    run_fcos: bool = True,
    run_seg: bool = True,
    n_warmup: int = 5,
    n_bench: int = 50,
) -> tuple[float, float]:
    """Measure true end-to-end single-image latency (ms) and peak device memory including live DINOv3."""

    model.eval()
    sample = records[: max(n_warmup + n_bench, 1)]
    xs = [torch.from_numpy(np.stack([r["gray"], r["gray"], r["gray"]], axis=0)).unsqueeze(0).to(device) for r in sample]
    is_joint = isinstance(model, DinoUNetJointFCOS)
    for x in xs[:n_warmup]:
        if is_joint:
            model(x, run_fcos=run_fcos, run_seg=run_seg)
        else:
            model(x)
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    peak = 0.0
    for x in xs[n_warmup : n_warmup + n_bench]:
        if is_joint:
            model(x, run_fcos=run_fcos, run_seg=run_seg)
        else:
            model(x)
        peak = max(peak, _dev_mem_mib(device))
    if device.type == "mps":
        torch.mps.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0 / max(len(xs[n_warmup : n_warmup + n_bench]), 1)
    return round(dt, 2), round(peak, 1)


# ---------------------------------------------------------------------------
# 3. Calibration-Only HPO on calibration100 (NEVER touching val600 or test1376!)
# ---------------------------------------------------------------------------
def _fast_cal_match(
    records: list[dict[str, Any]],
    dets_by_id: dict[int, list[dict[str, Any]]],
    thr: float,
    iou_thr: float = 0.50,
) -> tuple[float, float]:
    """Fast exact one-to-one recall and FP/image on calibration100 at threshold thr."""

    tp = fp = total_gt = 0
    for rec in records:
        gts = rec["eval_gts"]
        total_gt += len(gts)
        ps = [d for d in dets_by_id.get(rec["image_id"], []) if float(d["confidence"]) >= thr]
        used: set[int] = set()
        for p in ps:
            bi, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j in used:
                    continue
                v = box_iou(g.box, p["box"])
                if v > bi:
                    bi, bj = v, j
            if bj >= 0 and bi >= iou_thr:
                used.add(bj)
                tp += 1
            else:
                fp += 1
    return tp / float(max(total_gt, 1)), fp / float(max(len(records), 1))


def calibrate_threshold_only(
    cal_records: list[dict[str, Any]],
    dets_by_id: dict[int, list[dict[str, Any]]],
    thr_grid: tuple[float, ...],
    fp_budget: float,
) -> dict[str, Any]:
    best = None
    feasible = False
    for thr in thr_grid:
        r50, fp50 = _fast_cal_match(cal_records, dets_by_id, thr, 0.50)
        r25, _ = _fast_cal_match(cal_records, dets_by_id, thr, 0.25)
        if fp50 <= fp_budget + 1e-9:
            key = (r50, r25, -fp50, thr)
            if not feasible or key > best[0]:
                feasible = True
                best = (key, {"conf_thr": float(thr), "cal_R50": round(r50, 4), "cal_R25": round(r25, 4), "cal_FP50": round(fp50, 4), "feasible": True})
        elif not feasible:
            key = (-fp50, r50, r25, thr)
            if best is None or key > best[0]:
                best = (key, {"conf_thr": float(thr), "cal_R50": round(r50, 4), "cal_R25": round(r25, 4), "cal_FP50": round(fp50, 4), "feasible": False})
    assert best is not None
    return best[1]


def calibrate_seg_postproc(
    cal_records: list[dict[str, Any]],
    raw_cal: dict[int, dict[str, Any]],
    fp_budget: float,
) -> dict[str, Any]:
    """Phase 16C.7 deterministic calibration100 grid over (mask_thr, min_area, score_agg, conf_thr)."""

    best = None
    feasible = False
    for mthr in SEG_MASK_THRS:
        for marea in SEG_MIN_AREAS:
            for agg in SEG_AGGS:
                dets_by_id = {
                    rec["image_id"]: mask_probabilities_to_detections(
                        raw_cal[rec["image_id"]]["prob_map"],
                        source_size=rec["source_size"],
                        mask_threshold=mthr,
                        minimum_area=marea,
                        score_aggregation=agg,
                    )
                    for rec in cal_records
                }
                c = calibrate_threshold_only(cal_records, dets_by_id, SEG_SCORE_THRS, fp_budget)
                spec = {"mask_thr": mthr, "min_area": marea, "score_agg": agg, **c}
                if c["feasible"]:
                    key = (c["cal_R50"], c["cal_R25"], -c["cal_FP50"])
                    if not feasible or key > best[0]:
                        feasible = True
                        best = (key, spec)
                elif not feasible:
                    key = (-c["cal_FP50"], c["cal_R50"], c["cal_R25"])
                    if best is None or key > best[0]:
                        best = (key, spec)
    assert best is not None
    return best[1]


# ---------------------------------------------------------------------------
# 4. Full SAR + Visibility + Occlusion-Bias + Per-Sequence Evaluation on val600
# ---------------------------------------------------------------------------
def evaluate_val_predictions(
    val_records: list[dict[str, Any]],
    dets_by_id: dict[int, list[dict[str, Any]]],
    conf_thr: float,
    *,
    baseline_dets_by_id: dict[int, list[dict[str, Any]]] | None = None,
    baseline_thr: float | None = None,
) -> dict[str, Any]:
    img_ids = [r["image_id"] for r in val_records]
    gts_all: list[EvaluationGroundTruth] = [g for r in val_records for g in r["eval_gts"]]
    preds_all: list[EvaluationPrediction] = [
        EvaluationPrediction(r["image_id"], list(d["box"]), float(d["confidence"]))
        for r in val_records
        for d in dets_by_id.get(r["image_id"], [])
    ]

    suite = evaluate_sar_detection_suite(gts_all, preds_all, img_ids, confidence_threshold=conf_thr, fp_budgets=SAR_FP_BUDGETS)
    coco_py = evaluate_pycocotools(gts_all, preds_all, img_ids)
    ap_val = float(coco_py["AP"]) if coco_py.get("available") else suite["coco_standard"]["AP"]
    ap50_val = float(coco_py["AP50"]) if coco_py.get("available") else suite["coco_standard"]["AP50"]
    ap75_val = float(coco_py["AP75"]) if coco_py.get("available") else suite["coco_standard"]["AP75"]
    ar100_val = float(coco_py["AR@100"]) if coco_py.get("available") else suite["coco_standard"]["AR@100"]

    op25 = suite["operating_by_iou"]["iou25"]
    op50 = suite["operating_by_iou"]["iou50"]
    op75 = suite["operating_by_iou"]["iou75"]
    fr25 = suite["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    fr50 = suite["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]

    # Visibility-stratified recall & pred/GT area ratio (visible-body occlusion bias audit!)
    vis_gt_cnt: dict[int, int] = defaultdict(int)
    vis_tp25: dict[int, int] = defaultdict(int)
    vis_tp50: dict[int, int] = defaultdict(int)
    vis_area_ratios25: dict[int, list[float]] = defaultdict(list)
    vis_area_ratios50: dict[int, list[float]] = defaultdict(list)
    small_gt = small_tp25 = small_tp50 = 0

    seq_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n_imgs": 0, "gt": 0, "tp25": 0, "fp25": 0, "tp50": 0, "fp50": 0})
    matched25_ids: set[tuple[int, int]] = set()
    matched50_ids: set[tuple[int, int]] = set()

    for rec in val_records:
        iid = rec["image_id"]
        seq = rec["sequence"]
        gts = rec["eval_gts"]
        seq_stats[seq]["n_imgs"] += 1
        seq_stats[seq]["gt"] += len(gts)
        for g in gts:
            if g.visibility_level is not None:
                vis_gt_cnt[g.visibility_level] += 1
            if (g.box[2] - g.box[0]) * (g.box[3] - g.box[1]) < 32.0 * 32.0:
                small_gt += 1

        ps = sorted([d for d in dets_by_id.get(iid, []) if float(d["confidence"]) >= conf_thr], key=lambda x: float(x["confidence"]), reverse=True)
        for iou_t, seq_tp_k, seq_fp_k, vis_tp_d, vis_ar_d, m_set in (
            (0.25, "tp25", "fp25", vis_tp25, vis_area_ratios25, matched25_ids),
            (0.50, "tp50", "fp50", vis_tp50, vis_area_ratios50, matched50_ids),
        ):
            used: set[int] = set()
            for p in ps:
                bi, bj = 0.0, -1
                for j, g in enumerate(gts):
                    if j in used:
                        continue
                    v = box_iou(g.box, p["box"])
                    if v > bi:
                        bi, bj = v, j
                if bj >= 0 and bi >= iou_t:
                    used.add(bj)
                    m_set.add((iid, bj))
                    seq_stats[seq][seq_tp_k] += 1
                    g = gts[bj]
                    ga = max((g.box[2] - g.box[0]) * (g.box[3] - g.box[1]), 1e-6)
                    pa = max((p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]), 0.0)
                    if g.visibility_level is not None:
                        vis_tp_d[g.visibility_level] += 1
                        vis_ar_d[g.visibility_level].append(pa / ga)
                    if ga < 32.0 * 32.0:
                        if iou_t == 0.25:
                            small_tp25 += 1
                        else:
                            small_tp50 += 1
                else:
                    seq_stats[seq][seq_fp_k] += 1

    def _vis_r(d_tp: dict[int, int], lvl: int) -> float | None:
        return round(d_tp[lvl] / float(vis_gt_cnt[lvl]), 4) if vis_gt_cnt.get(lvl, 0) > 0 else None

    def _vis_ar(d_ar: dict[int, list[float]], lvl: int) -> float | None:
        return round(float(np.median(d_ar[lvl])), 3) if d_ar.get(lvl) else None

    tp_rec25 = tp_lost25 = tp_rec50 = tp_lost50 = 0
    if baseline_dets_by_id is not None and baseline_thr is not None:
        base_m25: set[tuple[int, int]] = set()
        base_m50: set[tuple[int, int]] = set()
        for rec in val_records:
            iid = rec["image_id"]
            gts = rec["eval_gts"]
            ps = sorted([d for d in baseline_dets_by_id.get(iid, []) if float(d["confidence"]) >= baseline_thr], key=lambda x: float(x["confidence"]), reverse=True)
            for iou_t, b_set in ((0.25, base_m25), (0.50, base_m50)):
                used = set()
                for p in ps:
                    bi, bj = 0.0, -1
                    for j, g in enumerate(gts):
                        if j in used:
                            continue
                        v = box_iou(g.box, p["box"])
                        if v > bi:
                            bi, bj = v, j
                    if bj >= 0 and bi >= iou_t:
                        used.add(bj)
                        b_set.add((iid, bj))
        tp_rec25, tp_lost25 = len(matched25_ids - base_m25), len(base_m25 - matched25_ids)
        tp_rec50, tp_lost50 = len(matched50_ids - base_m50), len(base_m50 - matched50_ids)

    per_seq = {
        seq: {
            "R25": round(s["tp25"] / max(s["gt"], 1), 4),
            "FP25_img": round(s["fp25"] / max(s["n_imgs"], 1), 4),
            "R50": round(s["tp50"] / max(s["gt"], 1), 4),
            "FP50_img": round(s["fp50"] / max(s["n_imgs"], 1), 4),
        }
        for seq, s in sorted(seq_stats.items())
    }

    return {
        "AP": round(ap_val, 4),
        "AP25": round(float(suite["ap_by_iou"]["AP25"]), 4),
        "AP50": round(ap50_val, 4),
        "AP75": round(ap75_val, 4),
        "AR@100": round(ar100_val, 4),
        "R25": round(op25["recall"], 4),
        "P25": round(op25["precision"], 4),
        "F1_25": round(op25["f1"], 4),
        "FP25_img": round(op25["fp_per_image"], 4),
        "R50": round(op50["recall"], 4),
        "P50": round(op50["precision"], 4),
        "F1_50": round(op50["f1"], 4),
        "FP50_img": round(op50["fp_per_image"], 4),
        "R75": round(op75["recall"], 4),
        "FP75_img": round(op75["fp_per_image"], 4),
        "FROC25_015": round(fr25["0.15"], 4),
        "FROC25_025": round(fr25["0.25"], 4),
        "FROC25_030": round(fr25["0.3"], 4),
        "FROC25_035": round(fr25["0.35"], 4),
        "FROC25_0425": round(fr25["0.425"], 4),
        "FROC50_015": round(fr50["0.15"], 4),
        "FROC50_025": round(fr50["0.25"], 4),
        "FROC50_030": round(fr50["0.3"], 4),
        "FROC50_035": round(fr50["0.35"], 4),
        "FROC50_0425": round(fr50["0.425"], 4),
        "R20_iou50": _vis_r(vis_tp50, 20),
        "R40_iou50": _vis_r(vis_tp50, 40),
        "R70_iou50": _vis_r(vis_tp50, 70),
        "R100_iou50": _vis_r(vis_tp50, 100),
        "R20_iou25": _vis_r(vis_tp25, 20),
        "R40_iou25": _vis_r(vis_tp25, 40),
        "area_ratio50_vis20": _vis_ar(vis_area_ratios50, 20),
        "area_ratio50_vis40": _vis_ar(vis_area_ratios50, 40),
        "area_ratio50_vis70": _vis_ar(vis_area_ratios50, 70),
        "area_ratio50_vis100": _vis_ar(vis_area_ratios50, 100),
        "area_ratio25_vis20": _vis_ar(vis_area_ratios25, 20),
        "area_ratio25_vis40": _vis_ar(vis_area_ratios25, 40),
        "area_ratio25_vis100": _vis_ar(vis_area_ratios25, 100),
        "center_err25_px_med": _clean_val(round(op25["center_error_px_median"], 2)) if not math.isnan(op25["center_error_px_median"]) else None,
        "center_err50_px_med": _clean_val(round(op50["center_error_px_median"], 2)) if not math.isnan(op50["center_error_px_median"]) else None,
        "area_ratio25_med": _clean_val(round(op25["pred_to_gt_area_ratio_median"], 3)) if not math.isnan(op25["pred_to_gt_area_ratio_median"]) else None,
        "area_ratio50_med": _clean_val(round(op50["pred_to_gt_area_ratio_median"], 3)) if not math.isnan(op50["pred_to_gt_area_ratio_median"]) else None,
        "small_R25": round(small_tp25 / float(max(small_gt, 1)), 4) if small_gt else None,
        "small_R50": round(small_tp50 / float(max(small_gt, 1)), 4) if small_gt else None,
        "tp_rec25": tp_rec25, "tp_lost25": tp_lost25,
        "tp_rec50": tp_rec50, "tp_lost50": tp_lost50,
        "per_seq": per_seq,
    }


# ---------------------------------------------------------------------------
# 5. Visualizations (6 Local Figures) & 51-Sheet Cumulative Workbook Update
# ---------------------------------------------------------------------------
def generate_visualizations(
    vis_dir: Path,
    train_histories: dict[str, list[dict[str, Any]]],
    main_rows: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    raw_val_by_arm: dict[str, dict[int, dict[str, Any]]],
    best_lam_arm: str,
    selected_specs: dict[str, dict[str, Any]],
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Training curves: FCOS loss & Seg loss across arms
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for aid, hist in train_histories.items():
        eps = [h["epoch"] for h in hist]
        if hist[0]["fcos_loss"] is not None:
            axes[0].plot(eps, [h["fcos_loss"] for h in hist], marker="o", label=aid)
        if hist[0]["seg_loss"] is not None:
            axes[1].plot(eps, [h["seg_loss"] for h in hist], marker="s", label=aid)
    axes[0].set_title("MR-23 Train400 FCOS Detection Loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("L_FCOS"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    axes[1].set_title("MR-23 Train400 Thermal Pseudo-Mask Seg Loss"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("L_seg"); axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    p1 = vis_dir / "01_training_curves_fcos_vs_seg.png"
    plt.savefig(p1, dpi=150); plt.close(fig); saved.append(str(p1))

    # 2. Four-arm & lambda_seg ablation (val600 @ 0.425 budget)
    r425 = [r for r in main_rows if r["cal_budget"] == 0.425]
    key_labels = [
        ("arm_a_full_mvr_fcos", "fcos_only", "Arm A\nFull-MVR"),
        ("arm_b_dino_unet_fcos", "fcos_only", "Arm B\nUNet+FCOS"),
        ("arm_c_dino_unet_seg", "seg_only", "Arm C\nUNet+Seg"),
        ("arm_d_joint_lam0.1", "fcos_only", "Arm D λ=0.1\n(FCOS)"),
        ("arm_d_joint_lam0.5", "fcos_only", "Arm D λ=0.5\n(FCOS)"),
        ("arm_d_joint_lam1.0", "fcos_only", "Arm D λ=1.0\n(FCOS)"),
        ("arm_d_joint_lam0.5", "seg_only", "Arm D λ=0.5\n(Seg)"),
        (best_lam_arm, "det_level_fusion", f"{best_lam_arm.replace('arm_d_joint_', 'Arm D ')}\n(Fusion)"),
    ]
    rmap = {(r["arm_id"], r["infer_mode"]): r for r in r425}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    xk = np.arange(len(key_labels))
    lbls = [k[2] for k in key_labels]
    axes[0].bar(xk - 0.25, [rmap[(a, m)]["AP25"] for a, m, _ in key_labels], width=0.25, label="AP25 (SAR)", color="#2ca02c")
    axes[0].bar(xk, [rmap[(a, m)]["AP50"] for a, m, _ in key_labels], width=0.25, label="AP50", color="#1f77b4")
    axes[0].bar(xk + 0.25, [rmap[(a, m)]["AP75"] for a, m, _ in key_labels], width=0.25, label="AP75", color="#d62728")
    axes[0].set_title("MR-23 Val600: AP25 vs AP50 vs AP75"); axes[0].set_xticks(xk); axes[0].set_xticklabels(lbls, fontsize=7); axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(xk - 0.2, [rmap[(a, m)]["R50"] for a, m, _ in key_labels], width=0.2, label="Locked R50", color="#1f77b4")
    axes[1].bar(xk, [rmap[(a, m)]["FROC50_0425"] for a, m, _ in key_labels], width=0.2, label="FROC50@0.425", color="#2ca02c")
    axes[1].bar(xk + 0.2, [rmap[(a, m)]["FP50_img"] for a, m, _ in key_labels], width=0.2, label="Locked FP50/img", color="#ff7f0e")
    axes[1].axhline(0.425, color="red", linestyle="--", lw=1.2, label="0.425 FP budget")
    axes[1].set_title("MR-23 Val600: Locked Recall, FROC50 & FP Transfer"); axes[1].set_xticks(xk); axes[1].set_xticklabels(lbls, fontsize=7); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p2 = vis_dir / "02_four_arm_and_lambda_ablation.png"
    plt.savefig(p2, dpi=150); plt.close(fig); saved.append(str(p2))

    # 3. SAR FROC curves @ IoU25 & IoU50
    bx = [0.15, 0.25, 0.30, 0.35, 0.425]
    k25 = ["FROC25_015", "FROC25_025", "FROC25_030", "FROC25_035", "FROC25_0425"]
    k50 = ["FROC50_015", "FROC50_025", "FROC50_030", "FROC50_035", "FROC50_0425"]
    froc_items = [
        ("arm_a_full_mvr_fcos", "fcos_only", "Arm A: Full-MVR FCOS", "black", "--"),
        ("arm_b_dino_unet_fcos", "fcos_only", "Arm B: Dino U-Net + FCOS", "#1f77b4", "--"),
        ("arm_c_dino_unet_seg", "seg_only", "Arm C: Dino U-Net Seg", "#d62728", "-"),
        (best_lam_arm, "fcos_only", f"Arm D ({best_lam_arm.split('_')[-1]}): FCOS-only", "#2ca02c", "-"),
        (best_lam_arm, "seg_only", f"Arm D ({best_lam_arm.split('_')[-1]}): Seg-only", "#ff7f0e", "-."),
        (best_lam_arm, "seg_assisted_fcos_conf", f"Arm D ({best_lam_arm.split('_')[-1]}): Seg-Assisted Conf", "#9467bd", "-"),
        (best_lam_arm, "det_level_fusion", f"Arm D ({best_lam_arm.split('_')[-1]}): Det-Level Fusion", "#8c564b", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for a, m, lbl, col, ls in froc_items:
        r = rmap[(a, m)]
        axes[0].plot(bx, [r[k] for k in k25], marker="o", label=lbl, color=col, linestyle=ls)
        axes[1].plot(bx, [r[k] for k in k50], marker="o", label=lbl, color=col, linestyle=ls)
    axes[0].set_title("MR-23 Val600: SAR FROC @ IoU25"); axes[0].set_xlabel("FP / image"); axes[0].set_ylabel("Recall@IoU25"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    axes[1].set_title("MR-23 Val600: SAR FROC @ IoU50"); axes[1].set_xlabel("FP / image"); axes[1].set_ylabel("Recall@IoU50"); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    p3 = vis_dir / "03_sar_froc_iou25_and_iou50.png"
    plt.savefig(p3, dpi=150); plt.close(fig); saved.append(str(p3))

    # 4. Visibility recall (R20/R40/R70/R100) + Pred/GT area ratio by visibility (occlusion-bias check!)
    vis_lvls = [20, 40, 70, 100]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for a, m, lbl, col, ls in froc_items[:6]:
        r = rmap[(a, m)]
        axes[0].plot(vis_lvls, [r[f"R{v}_iou50"] for v in vis_lvls], marker="o", label=lbl, color=col, linestyle=ls)
        axes[1].plot(vis_lvls, [r[f"area_ratio50_vis{v}"] for v in vis_lvls], marker="s", label=lbl, color=col, linestyle=ls)
    axes[1].axhline(1.0, color="gray", linestyle=":", label="Exact GT box area (1.0)")
    axes[0].set_title("Locked Recall@IoU50 by Visibility Level (20=Heavy Occlusion)"); axes[0].set_xlabel("Visibility %"); axes[0].set_ylabel("Recall@IoU50"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    axes[1].set_title("Pred/GT Box Area Ratio by Visibility (Visible-Body Bias Audit)"); axes[1].set_xlabel("Visibility %"); axes[1].set_ylabel("Median Pred/GT Area Ratio"); axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    p4 = vis_dir / "04_visibility_recall_and_occlusion_area_bias.png"
    plt.savefig(p4, dpi=150); plt.close(fig); saved.append(str(p4))

    # 5. All 5 joint inference modes on best_lam_arm
    modes5 = ["fcos_only", "seg_only", "seg_assisted_fcos_conf", "seg_assisted_box_refine", "det_level_fusion"]
    fig, ax = plt.subplots(figsize=(10, 5))
    xm = np.arange(len(modes5))
    ax.bar(xm - 0.25, [rmap[(best_lam_arm, m)]["R50"] for m in modes5], width=0.25, label="Locked R50", color="#1f77b4")
    ax.bar(xm, [rmap[(best_lam_arm, m)]["AP75"] for m in modes5], width=0.25, label="AP75", color="#2ca02c")
    ax.bar(xm + 0.25, [rmap[(best_lam_arm, m)]["FP50_img"] for m in modes5], width=0.25, label="Locked FP50/img", color="#d62728")
    ax.axhline(0.425, color="black", linestyle="--", lw=1.1, label="0.425 FP budget")
    ax.set_title(f"MR-23 Joint Inference Modes ({best_lam_arm}, Calibrated on cal100 <= 0.425)")
    ax.set_xticks(xm); ax.set_xticklabels(modes5, fontsize=8); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p5 = vis_dir / "05_joint_five_inference_modes.png"
    plt.savefig(p5, dpi=150); plt.close(fig); saved.append(str(p5))

    # 6. Qualitative samples: heavily occluded (vis=20/40) + seq 052 challenging case
    occ_recs = [r for r in val_records if any(g.visibility_level in (20, 40) for g in r["eval_gts"])]
    pick = [occ_recs[0], occ_recs[len(occ_recs) // 2], [r for r in val_records if r["sequence"] == "052_FPV_Person_summer_forest"][10]]
    fig, axes = plt.subplots(len(pick), 4, figsize=(15, 3.8 * len(pick)))
    fcos_thr_d = selected_specs[(best_lam_arm, "fcos_only", 0.425)]["conf_thr"]
    seg_spec_d = selected_specs[(best_lam_arm, "seg_only", 0.425)]
    for r_i, rec in enumerate(pick):
        iid = rec["image_id"]
        sw, sh = rec["source_size"]
        sx, sy = IMG_W / sw, IMG_H / sh
        im_g = rec["gray"]
        prob_d = raw_val_by_arm[best_lam_arm][iid]["prob_map"]
        fcos_b = [d for d in raw_val_by_arm["arm_b_dino_unet_fcos"][iid]["fcos_dets"] if d["confidence"] >= selected_specs[("arm_b_dino_unet_fcos", "fcos_only", 0.425)]["conf_thr"]]
        fcos_d = [d for d in raw_val_by_arm[best_lam_arm][iid]["fcos_dets"] if d["confidence"] >= fcos_thr_d]
        seg_d = [d for d in mask_probabilities_to_detections(prob_d, source_size=(sw, sh), mask_threshold=seg_spec_d["mask_thr"], minimum_area=seg_spec_d["min_area"], score_aggregation=seg_spec_d["score_agg"]) if d["confidence"] >= seg_spec_d["conf_thr"]]

        titles = [f"GT + Pseudo-Mask ({rec['sequence'][:3]})", "Arm B (UNet+FCOS)", f"{best_lam_arm} (FCOS + Seg)", f"{best_lam_arm} Mask Prob"]
        for c_i in range(4):
            ax = axes[r_i, c_i]
            if c_i == 3:
                ax.imshow(prob_d, cmap="magma", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(im_g, cmap="inferno")
                if c_i == 0:
                    ax.imshow(np.ma.masked_where(rec["mask"] < 0.5, rec["mask"]), cmap="cool", alpha=0.45)
                for g in rec["eval_gts"]:
                    x1, y1, x2, y2 = g.box
                    ax.add_patch(patches.Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy, lw=1.6, edgecolor="lime", facecolor="none"))
                if c_i == 1:
                    for d in fcos_b:
                        x1, y1, x2, y2 = d["box"]
                        ax.add_patch(patches.Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy, lw=1.3, edgecolor="cyan", linestyle="--", facecolor="none"))
                elif c_i == 2:
                    for d in fcos_d:
                        x1, y1, x2, y2 = d["box"]
                        ax.add_patch(patches.Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy, lw=1.4, edgecolor="cyan", linestyle="--", facecolor="none"))
                    for d in seg_d:
                        x1, y1, x2, y2 = d["box"]
                        ax.add_patch(patches.Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy, lw=1.3, edgecolor="yellow", linestyle=":", facecolor="none"))
            ax.set_title(titles[c_i], fontsize=8); ax.axis("off")
    plt.suptitle("Green = GT | Cyan Dashed = FCOS | Yellow Dotted = Joint Seg Box", fontsize=10)
    plt.tight_layout()
    p6 = vis_dir / "06_qualitative_boxes_masks_success_failure.png"
    plt.savefig(p6, dpi=150); plt.close(fig); saved.append(str(p6))

    return saved


def update_cumulative_workbook(
    source_wb: Path,
    dest_wb: Path,
    main_rows: list[dict[str, Any]],
    seq_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    wb = load_workbook(source_wb)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")

    def _write(name: str, rows: list[dict[str, Any]]) -> None:
        if name in wb.sheetnames:
            del wb[name]
        ws = wb.create_sheet(title=name)
        if not rows:
            return
        cols = list(rows[0].keys())
        ws.append(cols)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
        for r in rows:
            ws.append([r.get(c) for c in cols])

    _write("MR23 4Arm_Lambda_SAR", main_rows)
    _write("MR23 JointModes_Vis_Seq", seq_rows)
    dest_wb.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dest_wb)
    return {"workbook_path": str(dest_wb), "sheet_count": len(wb.sheetnames), "added_sheets": ["MR23 4Arm_Lambda_SAR", "MR23 JointModes_Vis_Seq"]}


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MR-23: Controlled 4-Arm Joint FCOS & Dino U-Net Thermal Pilot")
    paths = ProjectPaths.from_environment()
    p.add_argument("--dataset-root", type=Path, default=paths.data / "forestpersons_ir/pilot_400_100_600_20261110")
    p.add_argument("--output-dir", type=Path, default=paths.outputs / "mr23_joint_dino_unet_fcos")
    p.add_argument("--source-workbook", type=Path, default=paths.outputs / "mr18c_aos_pose_correction/LogXY_Benchmark_20261211_mr18c.xlsx")
    p.add_argument("--export-repo-dir", type=Path, default=Path("docs/benchmarks"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--device", default="auto", help=DEVICE_HELP)
    add_wandb_arguments(p)
    return p


def main() -> int:
    args = build_parser().parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    print(f"MR-23 starting on device={device} | dataset={args.dataset_root} | epochs={args.epochs}", flush=True)

    # Verify disjoint pilot sequences (protected test1376 untouched!)
    seq_info = verify_split_sequences(args.dataset_root, ("train", "calibration", "val"))
    print(f"  Verified disjoint ForestPersonsIR pilot sequences: {seq_info}", flush=True)

    tracking = wandb_config_from_args(args)
    if tracking.mode != "online":
        raise RuntimeError(f"MR-23 requires mandatory online W&B tracking; got mode={tracking.mode!r}")

    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "mr23_joint_dino_unet_fcos_pilot",
            group=tracking.group or "mr23_joint_dino_unet_fcos",
            tags=(*tracking.tags, "mr-23", "joint-fcos-seg", "dino-unet", "thermal-pseudo-mask", "sar-metrics"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="mr23_joint_dino_unet_fcos",
        ),
        config={
            "phase": "MR-23 Thermal Pilot",
            "date": "2026-12-11",
            "device": str(device),
            "resolution": [IMG_H, IMG_W],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "lambda_seg_values": [0.0, 0.1, 0.5, 1.0],
            "test1376_locked": True,
            "precision": "fp32",
        },
        job_type="train_eval",
    )

    try:
        # 1. Load datasets and frozen DINOv3 ViT-S/16 backbone
        print("[1/5] Loading ForestPersonsIR train400/cal100/val600 & pre-extracting frozen DINOv3 grids...", flush=True)
        train_recs = load_split_records(args.dataset_root, "train")
        cal_recs = load_split_records(args.dataset_root, "calibration")
        val_recs = load_split_records(args.dataset_root, "val")
        mean_fill = float(np.mean([r["mask_stats"]["fill_ratio"] for r in train_recs if r["mask_stats"]["boxes"] > 0]))
        print(f"  Loaded train={len(train_recs)}, cal={len(cal_recs)}, val={len(val_recs)} | mean Otsu fill_ratio={mean_fill:.3f}", flush=True)

        processor = AutoImageProcessor.from_pretrained(DINO_MODEL_ID, local_files_only=True)
        backbone = AutoModel.from_pretrained(DINO_MODEL_ID, local_files_only=True).to(device).eval()
        backbone.requires_grad_(False)
        img_mean = tuple(getattr(processor, "image_mean", (0.485, 0.456, 0.406)))
        img_std = tuple(getattr(processor, "image_std", (0.229, 0.224, 0.225)))
        mean_t = torch.tensor(img_mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(img_std, dtype=torch.float32).view(1, 3, 1, 1)

        t_ext = time.perf_counter()
        train_cache = preextract_frozen_features(backbone, train_recs, image_mean=mean_t, image_std=std_t, device=device, include_flips=True)
        cal_cache = preextract_frozen_features(backbone, cal_recs, image_mean=mean_t, image_std=std_t, device=device, include_flips=False)
        val_cache = preextract_frozen_features(backbone, val_recs, image_mean=mean_t, image_std=std_t, device=device, include_flips=False)
        print(f"  Pre-extracted frozen DINOv3 grids for 1,500 images in {time.perf_counter() - t_ext:.1f}s.", flush=True)

        # 2. Construct canonical shared initial state for Arms B, C, and D (strict controlled init!)
        torch.manual_seed(args.seed)
        ref_joint = DinoUNetJointFCOS(None, enable_fcos_head=True, enable_seg_head=True, image_mean=img_mean, image_std=img_std)
        shared_init_state = {k: v.clone() for k, v in ref_joint.trainable_state_dict().items()}
        shared_init_sha = state_sha256(shared_init_state)

        # 3. Train all 7 controlled arms sequentially
        print("[2/5] Training all controlled arms sequentially (10 epochs, FP32, matched exposure & seed)...", flush=True)
        ckpt_dir = out_dir / "checkpoints"
        arm_specs: list[tuple[str, bool, bool, bool, float]] = [
            # (arm_id, is_arm_a, enable_fcos, enable_seg, lambda_seg)
            ("arm_a_full_mvr_fcos", True, True, False, 0.0),
            ("arm_b_dino_unet_fcos", False, True, False, 0.0),
            ("arm_c_dino_unet_seg", False, False, True, 1.0),
            ("arm_d_joint_lam0.0", False, True, True, 0.0),
            ("arm_d_joint_lam0.1", False, True, True, 0.1),
            ("arm_d_joint_lam0.5", False, True, True, 0.5),
            ("arm_d_joint_lam1.0", False, True, True, 1.0),
        ]

        train_meta: dict[str, dict[str, Any]] = {}
        train_histories: dict[str, list[dict[str, Any]]] = {}
        raw_cal_by_arm: dict[str, dict[int, dict[str, Any]]] = {}
        raw_val_by_arm: dict[str, dict[int, dict[str, Any]]] = {}
        live_latency: dict[str, tuple[float, float]] = {}

        for arm_id, is_arm_a, en_fcos, en_seg, lam in arm_specs:
            torch.manual_seed(args.seed)
            if is_arm_a:
                model: torch.nn.Module = ArmAFullMVRFCOS(backbone, image_mean=img_mean, image_std=img_std)
            else:
                model = DinoUNetJointFCOS(backbone, enable_fcos_head=en_fcos, enable_seg_head=en_seg, image_mean=img_mean, image_std=img_std)
                model.load_shared_init_from(shared_init_state)

            meta = train_arm(
                arm_id, model, is_arm_a=is_arm_a, lambda_seg=lam,
                train_records=train_recs, feat_cache=train_cache,
                device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                seed=args.seed, tracker=tracker, ckpt_dir=ckpt_dir,
            )
            train_meta[arm_id] = meta
            train_histories[arm_id] = meta["history"]
            raw_cal_by_arm[arm_id] = infer_raw_outputs(model, is_arm_a=is_arm_a, records=cal_recs, feat_cache=cal_cache, device=device)
            raw_val_by_arm[arm_id] = infer_raw_outputs(model, is_arm_a=is_arm_a, records=val_recs, feat_cache=val_cache, device=device)

            # Live end-to-end latency (including live frozen DINOv3 backbone!) once per architecture family
            if arm_id in {"arm_a_full_mvr_fcos", "arm_b_dino_unet_fcos", "arm_c_dino_unet_seg"}:
                live_latency[arm_id] = benchmark_live_e2e_latency(model, cal_recs, device)
            elif arm_id == "arm_d_joint_lam0.5":
                live_latency["arm_d_fcos_only"] = benchmark_live_e2e_latency(model, cal_recs, device, run_fcos=True, run_seg=False)
                live_latency["arm_d_seg_only"] = benchmark_live_e2e_latency(model, cal_recs, device, run_fcos=False, run_seg=True)
                live_latency["arm_d_joint_both"] = benchmark_live_e2e_latency(model, cal_recs, device, run_fcos=True, run_seg=True)

            # Free MPS memory before next arm
            model.cpu()
            del model
            if device.type == "mps":
                torch.mps.empty_cache()

        # Diagnostic equivalence check: Arm D (lambda_seg=0.0) vs Arm B
        st_b = torch.load(ckpt_dir / "arm_b_dino_unet_fcos.pt", map_location="cpu", weights_only=False)["trainable_state"]
        st_d0 = torch.load(ckpt_dir / "arm_d_joint_lam0.0.pt", map_location="cpu", weights_only=False)["trainable_state"]
        max_w_diff = max(float((st_b[k] - st_d0[k]).abs().max().item()) for k in st_b if k in st_d0)
        print(f"  Diagnostic check Arm B vs Arm D (lambda=0.0): max shared/FCOS weight diff = {max_w_diff:.2e}", flush=True)

        # 4. Calibration100-only hyperparameter & post-processing selection + val600 SAR evaluation
        print("[3/5] Running calibration100-only HPO across all 4 arms and 5 joint inference modes...", flush=True)
        selected_specs: dict[tuple[str, str, float], dict[str, Any]] = {}
        val_dets_cache: dict[tuple[str, str, float], dict[int, list[dict[str, Any]]]] = {}

        def _get_val_dets_and_cal(arm_id: str, mode: str, budget: float) -> tuple[dict[str, Any], dict[int, list[dict[str, Any]]]]:
            rc = raw_cal_by_arm[arm_id]
            rv = raw_val_by_arm[arm_id]
            if mode == "fcos_only":
                cal_d = {r["image_id"]: rc[r["image_id"]]["fcos_dets"] for r in cal_recs}
                val_d = {r["image_id"]: rv[r["image_id"]]["fcos_dets"] for r in val_recs}
                spec = calibrate_threshold_only(cal_recs, cal_d, FCOS_SCORE_THRS, budget)
                return spec, val_d
            if mode == "seg_only":
                spec = calibrate_seg_postproc(cal_recs, rc, budget)
                val_d = {
                    r["image_id"]: mask_probabilities_to_detections(
                        rv[r["image_id"]]["prob_map"], source_size=r["source_size"],
                        mask_threshold=spec["mask_thr"], minimum_area=spec["min_area"], score_aggregation=spec["score_agg"],
                    )
                    for r in val_recs
                }
                return spec, val_d
            if mode == "seg_assisted_fcos_conf":
                best_s = None
                feasible = False
                for beta in (0.20, 0.35, 0.50):
                    for agg in ("p90", "mean"):
                        cal_d = {
                            r["image_id"]: apply_seg_assisted_fcos_confidence(
                                rc[r["image_id"]]["fcos_dets"], rc[r["image_id"]]["prob_map"],
                                source_size=r["source_size"], beta=beta, seg_agg=agg,
                            )
                            for r in cal_recs
                        }
                        c = calibrate_threshold_only(cal_recs, cal_d, FCOS_SCORE_THRS, budget)
                        sp = {"beta": beta, "seg_agg": agg, **c}
                        if c["feasible"]:
                            key = (c["cal_R50"], c["cal_R25"], -c["cal_FP50"])
                            if not feasible or key > best_s[0]:
                                feasible = True; best_s = (key, sp)
                        elif not feasible:
                            key = (-c["cal_FP50"], c["cal_R50"], c["cal_R25"])
                            if best_s is None or key > best_s[0]:
                                best_s = (key, sp)
                assert best_s is not None
                spec = best_s[1]
                val_d = {
                    r["image_id"]: apply_seg_assisted_fcos_confidence(
                        rv[r["image_id"]]["fcos_dets"], rv[r["image_id"]]["prob_map"],
                        source_size=r["source_size"], beta=spec["beta"], seg_agg=spec["seg_agg"],
                    )
                    for r in val_recs
                }
                return spec, val_d
            if mode == "seg_assisted_box_refine":
                best_s = None
                feasible = False
                for mthr in (0.30, 0.45, 0.60):
                    for alpha in (0.35, 0.65, 1.0):
                        cal_d = {
                            r["image_id"]: apply_seg_assisted_box_refinement(
                                rc[r["image_id"]]["fcos_dets"], rc[r["image_id"]]["prob_map"],
                                source_size=r["source_size"], mask_threshold=mthr, blend_alpha=alpha,
                            )
                            for r in cal_recs
                        }
                        c = calibrate_threshold_only(cal_recs, cal_d, FCOS_SCORE_THRS, budget)
                        sp = {"mask_thr": mthr, "blend_alpha": alpha, **c}
                        if c["feasible"]:
                            key = (c["cal_R50"], c["cal_R25"], -c["cal_FP50"])
                            if not feasible or key > best_s[0]:
                                feasible = True; best_s = (key, sp)
                        elif not feasible:
                            key = (-c["cal_FP50"], c["cal_R50"], c["cal_R25"])
                            if best_s is None or key > best_s[0]:
                                best_s = (key, sp)
                assert best_s is not None
                spec = best_s[1]
                val_d = {
                    r["image_id"]: apply_seg_assisted_box_refinement(
                        rv[r["image_id"]]["fcos_dets"], rv[r["image_id"]]["prob_map"],
                        source_size=r["source_size"], mask_threshold=spec["mask_thr"], blend_alpha=spec["blend_alpha"],
                    )
                    for r in val_recs
                }
                return spec, val_d
            if mode == "det_level_fusion":
                # Use calibration100-selected seg extractor for this arm & budget
                seg_sp = selected_specs[(arm_id, "seg_only", budget)]
                cal_seg = {
                    r["image_id"]: mask_probabilities_to_detections(
                        rc[r["image_id"]]["prob_map"], source_size=r["source_size"],
                        mask_threshold=seg_sp["mask_thr"], minimum_area=seg_sp["min_area"], score_aggregation=seg_sp["score_agg"],
                    )
                    for r in cal_recs
                }
                val_seg = {
                    r["image_id"]: mask_probabilities_to_detections(
                        rv[r["image_id"]]["prob_map"], source_size=r["source_size"],
                        mask_threshold=seg_sp["mask_thr"], minimum_area=seg_sp["min_area"], score_aggregation=seg_sp["score_agg"],
                    )
                    for r in val_recs
                }
                best_s = None
                feasible = False
                for wf, ws in ((0.7, 0.3), (0.5, 0.5), (0.3, 0.7)):
                    cal_d = {
                        r["image_id"]: fuse_fcos_and_seg_detections(
                            rc[r["image_id"]]["fcos_dets"], cal_seg[r["image_id"]],
                            fcos_weight=wf, seg_weight=ws, iou_match=0.40,
                        )
                        for r in cal_recs
                    }
                    c = calibrate_threshold_only(cal_recs, cal_d, FCOS_SCORE_THRS, budget)
                    sp = {"fcos_w": wf, "seg_w": ws, "mask_thr": seg_sp["mask_thr"], "min_area": seg_sp["min_area"], "score_agg": seg_sp["score_agg"], **c}
                    if c["feasible"]:
                        key = (c["cal_R50"], c["cal_R25"], -c["cal_FP50"])
                        if not feasible or key > best_s[0]:
                            feasible = True; best_s = (key, sp)
                    elif not feasible:
                        key = (-c["cal_FP50"], c["cal_R50"], c["cal_R25"])
                        if best_s is None or key > best_s[0]:
                            best_s = (key, sp)
                assert best_s is not None
                spec = best_s[1]
                val_d = {
                    r["image_id"]: fuse_fcos_and_seg_detections(
                        rv[r["image_id"]]["fcos_dets"], val_seg[r["image_id"]],
                        fcos_weight=spec["fcos_w"], seg_weight=spec["seg_w"], iou_match=0.40,
                    )
                    for r in val_recs
                }
                return spec, val_d
            raise ValueError(f"Unknown mode: {mode}")

        eval_plan: list[tuple[str, str]] = [
            ("arm_a_full_mvr_fcos", "fcos_only"),
            ("arm_b_dino_unet_fcos", "fcos_only"),
            ("arm_c_dino_unet_seg", "seg_only"),
            ("arm_d_joint_lam0.0", "fcos_only"),
        ]
        for lam_arm in ("arm_d_joint_lam0.1", "arm_d_joint_lam0.5", "arm_d_joint_lam1.0"):
            for mode in ("fcos_only", "seg_only", "seg_assisted_fcos_conf", "seg_assisted_box_refine", "det_level_fusion"):
                eval_plan.append((lam_arm, mode))

        for bud in FP_BUDGETS_CAL:
            for arm_id, mode in eval_plan:
                spec, val_d = _get_val_dets_and_cal(arm_id, mode, bud)
                selected_specs[(arm_id, mode, bud)] = spec
                val_dets_cache[(arm_id, mode, bud)] = val_d

        # Select best lambda_seg STRICTLY on calibration100 (using fcos_only cal_R50, tie-break cal_R25, -cal_FP50)
        best_lam_arm = max(
            ("arm_d_joint_lam0.1", "arm_d_joint_lam0.5", "arm_d_joint_lam1.0"),
            key=lambda a: (
                selected_specs[(a, "fcos_only", 0.425)]["cal_R50"],
                selected_specs[(a, "fcos_only", 0.425)]["cal_R25"],
                -selected_specs[(a, "fcos_only", 0.425)]["cal_FP50"],
            ),
        )
        print(f"  Calibration100-selected best joint lambda_seg arm (FCOS head): {best_lam_arm}", flush=True)

        # 5. Evaluate everything on val600 (NEVER used for selection!)
        print("[4/5] Evaluating all arms & inference modes on val600 with full SAR + visibility + occlusion-bias suite...", flush=True)
        main_rows: list[dict[str, Any]] = []
        seq_rows: list[dict[str, Any]] = []

        for bud in FP_BUDGETS_CAL:
            base_b_dets = val_dets_cache[("arm_b_dino_unet_fcos", "fcos_only", bud)]
            base_b_thr = selected_specs[("arm_b_dino_unet_fcos", "fcos_only", bud)]["conf_thr"]
            base_c_dets = val_dets_cache[("arm_c_dino_unet_seg", "seg_only", bud)]
            base_c_thr = selected_specs[("arm_c_dino_unet_seg", "seg_only", bud)]["conf_thr"]

            for arm_id, mode in eval_plan:
                spec = selected_specs[(arm_id, mode, bud)]
                val_d = val_dets_cache[(arm_id, mode, bud)]
                # Compare seg_only against Arm C, everything else against Arm B for TP recovered/lost
                b_dets, b_thr = (base_c_dets, base_c_thr) if mode == "seg_only" else (base_b_dets, base_b_thr)
                ev = evaluate_val_predictions(val_recs, val_d, spec["conf_thr"], baseline_dets_by_id=b_dets, baseline_thr=b_thr)

                if arm_id in live_latency:
                    lat_ms, peak_ev_mib = live_latency[arm_id]
                elif mode == "fcos_only":
                    lat_ms, peak_ev_mib = live_latency["arm_d_fcos_only"]
                elif mode == "seg_only":
                    lat_ms, peak_ev_mib = live_latency["arm_d_seg_only"]
                else:
                    lat_ms, peak_ev_mib = live_latency["arm_d_joint_both"]

                per_seq = ev.pop("per_seq")
                row = {
                    "cal_budget": bud,
                    "arm_id": arm_id,
                    "infer_mode": mode,
                    "lambda_seg": train_meta[arm_id]["lambda_seg"],
                    "trainable_params": train_meta[arm_id]["trainable_params"],
                    "e2e_ms_img": lat_ms,
                    "peak_eval_mib": peak_ev_mib,
                    "cal_R50": spec["cal_R50"],
                    "cal_FP50": spec["cal_FP50"],
                    "cal_conf_thr": spec["conf_thr"],
                    "cal_extra": json.dumps({k: v for k, v in spec.items() if k not in {"cal_R50", "cal_R25", "cal_FP50", "conf_thr", "feasible"}}),
                    **ev,
                }
                main_rows.append(row)
                if bud == 0.425:
                    for seq, sm in per_seq.items():
                        seq_rows.append({"arm_id": arm_id, "infer_mode": mode, "sequence": seq, **sm})

        write_csv(out_dir / "mr23_four_arm_and_joint_modes_val600.csv", main_rows)
        write_csv(out_dir / "mr23_per_sequence_val600.csv", seq_rows)
        all_hist_rows = [r for h in train_histories.values() for r in h]
        write_csv(out_dir / "mr23_training_history.csv", all_hist_rows)

        # 6. Visualizations, 51-sheet workbook, online W&B aggregate logging, sanitized repo exports
        print("[5/5] Generating visualizations, updating 51-sheet workbook, and logging online W&B...", flush=True)
        vis_paths = generate_visualizations(
            out_dir / "visualizations", train_histories, main_rows, val_recs, raw_val_by_arm, best_lam_arm, selected_specs
        )
        wb_info = update_cumulative_workbook(
            args.source_workbook, out_dir / "LogXY_Benchmark_20261211_mr23.xlsx", main_rows, seq_rows
        )

        # Online W&B aggregate-only logging
        r425_map = {(r["arm_id"], r["infer_mode"]): r for r in main_rows if r["cal_budget"] == 0.425}
        for (aid, mode), r in r425_map.items():
            pref = f"val600_b0425/{aid}/{mode}"
            tracker.log({
                f"{pref}/AP": r["AP"],
                f"{pref}/AP25": r["AP25"],
                f"{pref}/AP50": r["AP50"],
                f"{pref}/AP75": r["AP75"],
                f"{pref}/R25": r["R25"],
                f"{pref}/R50": r["R50"],
                f"{pref}/FP50_img": r["FP50_img"],
                f"{pref}/FROC25_0425": r["FROC25_0425"],
                f"{pref}/FROC50_0425": r["FROC50_0425"],
            })

        m_cols = list(main_rows[0].keys())
        tracker.log_table("mr23_val600_sar_benchmark", columns=m_cols, rows=[[_clean_val(r[c]) for c in m_cols] for r in main_rows])
        s_cols = list(seq_rows[0].keys())
        tracker.log_table("mr23_per_sequence_val600", columns=s_cols, rows=[[_clean_val(r[c]) for c in s_cols] for r in seq_rows])

        bar_keys = [
            ("arm_a_full_mvr_fcos", "fcos_only"),
            ("arm_b_dino_unet_fcos", "fcos_only"),
            ("arm_c_dino_unet_seg", "seg_only"),
            ("arm_d_joint_lam0.1", "fcos_only"),
            ("arm_d_joint_lam0.5", "fcos_only"),
            ("arm_d_joint_lam1.0", "fcos_only"),
            (best_lam_arm, "seg_only"),
            (best_lam_arm, "seg_assisted_fcos_conf"),
            (best_lam_arm, "seg_assisted_box_refine"),
            (best_lam_arm, "det_level_fusion"),
        ]
        bar_rows = [
            [f"{a.replace('arm_', '')}|{m}", float(r425_map[(a, m)]["R50"]), float(r425_map[(a, m)]["FP50_img"]), float(r425_map[(a, m)]["AP75"]), float(r425_map[(a, m)]["FROC50_0425"]), float(r425_map[(a, m)]["FROC25_0425"])]
            for a, m in bar_keys
        ]
        tbl_bar = tracker.log_table("mr23_bar_summary", columns=["arm_mode", "R50", "FP50_img", "AP75", "FROC50_0425", "FROC25_0425"], rows=bar_rows)
        tracker.log_native_bar("mr23_locked_r50", tbl_bar, label="arm_mode", value="R50", title="MR-23 Val600: Calibration-Locked Recall@IoU50 (0.425 budget)")
        tracker.log_native_bar("mr23_locked_fp50", tbl_bar, label="arm_mode", value="FP50_img", title="MR-23 Val600: Calibration-Locked FP/image@IoU50")
        tracker.log_native_bar("mr23_ap75", tbl_bar, label="arm_mode", value="AP75", title="MR-23 Val600: Ranked AP75")
        tracker.log_native_bar("mr23_froc50", tbl_bar, label="arm_mode", value="FROC50_0425", title="MR-23 Val600: FROC@IoU50 (0.425 FP/img)")

        tracker.update_summary({
            "test1376_locked": True,
            "shared_init_sha256": shared_init_sha,
            "arm_b_vs_d0_max_weight_diff": max_w_diff,
            "cal100_best_lambda_arm": best_lam_arm,
            "arm_a_R50": r425_map[("arm_a_full_mvr_fcos", "fcos_only")]["R50"],
            "arm_b_R50": r425_map[("arm_b_dino_unet_fcos", "fcos_only")]["R50"],
            "arm_c_R50": r425_map[("arm_c_dino_unet_seg", "seg_only")]["R50"],
            "arm_d_best_fcos_R50": r425_map[(best_lam_arm, "fcos_only")]["R50"],
            "arm_d_best_fcos_AP75": r425_map[(best_lam_arm, "fcos_only")]["AP75"],
            "arm_d_best_fusion_R50": r425_map[(best_lam_arm, "det_level_fusion")]["R50"],
        })
        wb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
        tracker.finish()

        # Sanitized repo benchmark exports (zero personal paths)
        sanitized_train = {
            k: {fk: fv for fk, fv in v.items() if fk != "ckpt_path"}
            for k, v in train_meta.items()
        }
        agg = {
            "phase": "MR-23 Thermal Pilot",
            "date": "2026-12-11",
            "test1376_locked": True,
            "resolution": [IMG_H, IMG_W],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "shared_init_sha256": shared_init_sha,
            "arm_b_vs_d0_max_weight_diff": max_w_diff,
            "train400_otsu_mean_fill_ratio": round(mean_fill, 4),
            "cal100_best_lambda_arm": best_lam_arm,
            "live_e2e_latency_ms_and_peak_mib": live_latency,
            "train_summary": sanitized_train,
            "val600_sar_rows": main_rows,
            "per_sequence_rows": seq_rows,
            "visualizations_count": len(vis_paths),
            "workbook_sheets": wb_info["sheet_count"],
            "wandb": wb_meta,
        }
        (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")

        exp_dir: Path = args.export_repo_dir
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "mr23_joint_dino_unet_fcos_2026-12-11.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
        write_csv(exp_dir / "mr23_four_arm_and_joint_modes_2026-12-11.csv", main_rows)
        write_csv(exp_dir / "mr23_per_sequence_val600_2026-12-11.csv", seq_rows)
        write_csv(exp_dir / "mr23_training_history_2026-12-11.csv", all_hist_rows)

        print(f"MR-23 COMPLETED cleanly! W&B run: {wb_meta.get('run_id')} | Workbook: {wb_info['sheet_count']} sheets", flush=True)
        return 0
    except Exception:
        tracker.finish()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
