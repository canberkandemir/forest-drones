#!/usr/bin/env python3
"""MR-08 / MR-17: AOS Single vs. Integral Thermal Detection and Fusion Benchmark.

Audits Zenodo 4024677 YOLO.zip (SARAOS/img vs SARAOS/AOS) strictly on TRAIN + VALID
scenes (TEST split locked), reproduces Youssef & Bimber (2024) on official demos,
builds label-free FFT phase-correlation aligned (Single, Integral) pairs on lossless
common-overlap crops, and evaluates all 4 thermal detectors across:
  A. Single thermal image (native SARAOS/img boxes)
  B. Integral thermal image (native SARAOS/AOS boxes)
  C. Simple aligned fusion (0.5 * Single + 0.5 * Integral)
  D. Adapted Youssef & Bimber (2024) VGG19 + Tikhonov Single + Integral thermal fusion

Includes both source-locked zero-shot evaluation and scene-disjoint calibration-only
threshold optimization (official TRAIN->VALID/O6 and 6-fold LOSO at <=0.425 and <=0.30 FP/img).
Zero detector retraining; mandatory online W&B tracking.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import resource
import subprocess
import sys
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
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from skimage.registration import phase_cross_correlation

from forestpersons.aos_fusion import (
    BimberVGG19FusionEngine,
    simple_aligned_fusion,
    verify_exact_reproduction_on_official_demos,
)
from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_custom_metrics,
    evaluate_pycocotools,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.paths import ProjectPaths
from forestpersons.runtime import DEVICE_HELP, select_device
from forestpersons.segmentation import load_dino_unet_inspired, mask_probabilities_to_detections
from forestpersons.thermal_preprocessing import preprocess_thermal


EXPECTED_ARCHIVE_MD5 = {
    "YOLO.zip": "f803a9af420f54944e18ca6a4ef5917c",
    "Code.zip": "dc1c85ec254fd19c9a6c40ceedc85f28",
    "Data.zip": "943033b67248e88ff47365036a89d9a7",
}

ALLOWED_SPLITS: tuple[str, ...] = ("TRAIN", "VALID")
TRAIN_VALID_SCENES: tuple[tuple[str, str, bool], ...] = (
    ("TRAIN", "O1", False),
    ("TRAIN", "O2", False),
    ("TRAIN", "O3", False),
    ("TRAIN", "O4", False),
    ("TRAIN", "O5", False),
    ("VALID", "O6", False),
    ("TRAIN", "F8", True),
    ("TRAIN", "F10", True),
)

REPRESENTATIONS: tuple[str, ...] = (
    "A_single_thermal",
    "B_integral_thermal",
    "C_simple_fusion",
    "D_bimber_fusion",
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "thermal_frozen_full_mvr": {
        "expected_sha256": "62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650",
        "relative_output_path": "forestpersons_ir/phase5_thermal_scaling_20261116/train1000_frozen_steps750/final.pt",
        "source_threshold": 0.61,
    },
    "thermal_lora_full_mvr": {
        "expected_sha256": "1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383",
        "relative_output_path": "forestpersons_ir/phase5_thermal_scaling_20261116/train3000_lora_r4_steps750/final.pt",
        "source_threshold": 0.58,
    },
    "thermal_yolo11s": {
        "expected_sha256": "92258ecd8701c4f252e780ad55cfac4513cfab0d573dc6081b981b298f2e9245",
        "relative_output_path": "forestpersons_ir/phase16a6_thermal_yolo_20261126/train1000_e20_seed20261116/weights/last.pt",
        "source_threshold": 0.02,
    },
    "dino_unet_pseudo_mask_p16c7": {
        "expected_sha256": "2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161",
        "relative_output_path": "phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt",
        "source_threshold": 0.99,
        "mask_threshold": 0.30,
        "min_area": 64,
        "score_aggregation": "p90",
    },
}

CAL_SWEEP_THRESHOLDS: tuple[float, ...] = (
    0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
    0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999,
)
FROC_FP_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.425, 0.50, 0.75, 1.0, 1.5, 2.0)


def file_digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_digest(path: Path, expected: str, algo: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    actual = file_digest(path, algo)
    if actual.lower() != expected.lower():
        raise ValueError(f"{algo.upper()} mismatch for {label} ({path}): expected {expected}, got {actual}")
    return actual


def process_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float((usage if sys.platform == "darwin" else usage * 1024) / (1024.0 * 1024.0))


def parse_yolo_boxes_xyxy(text: str, width: int, height: int) -> list[list[float]]:
    boxes: list[list[float]] = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        fields = ln.split()
        if len(fields) != 5 or int(fields[0]) != 0:
            raise ValueError(f"Invalid AOS YOLO row: {ln!r}")
        xc, yc, bw, bh = map(float, fields[1:])
        x1 = max(0.0, (xc - bw / 2.0) * width)
        y1 = max(0.0, (yc - bh / 2.0) * height)
        x2 = min(float(width), (xc + bw / 2.0) * width)
        y2 = min(float(height), (yc + bh / 2.0) * height)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


def compute_overlap_and_ncc(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    dy: int,
    dx: int,
) -> tuple[float, float, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Compute lossless integer-aligned common overlap crops and normalized cross-correlation.

    ``mov`` translated by ``(dy, dx)`` aligns onto ``ref``: ``ref[r, c] <-> mov[r - dy, c - dx]``.
    """
    h, w = ref_gray.shape
    if mov_gray.shape != (h, w):
        raise ValueError(f"Shape mismatch: ref={ref_gray.shape}, mov={mov_gray.shape}")
    r0_ref, r1_ref = max(0, dy), min(h, h + dy)
    c0_ref, c1_ref = max(0, dx), min(w, w + dx)
    r0_mov, r1_mov = max(0, -dy), min(h, h - dy)
    c0_mov, c1_mov = max(0, -dx), min(w, w - dx)
    crop_h, crop_w = r1_ref - r0_ref, c1_ref - c0_ref
    if crop_h < 256 or crop_w < 256:
        return -1.0, 0.0, (0, 0, 0, 0), (0, 0, 0, 0)
    a = ref_gray[r0_ref:r1_ref, c0_ref:c1_ref]
    b = mov_gray[r0_mov:r1_mov, c0_mov:c1_mov]
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.sqrt(float((a0 * a0).sum()) * float((b0 * b0).sum())))
    ncc = float((a0 * b0).sum() / denom) if denom > 1e-12 else 0.0
    overlap = float(crop_h * crop_w) / float(h * w)
    return ncc, overlap, (r0_ref, r1_ref, c0_ref, c1_ref), (r0_mov, r1_mov, c0_mov, c1_mov)


def crop_and_preserve_boxes(
    boxes_xyxy: list[list[float]],
    crop_bounds: tuple[int, int, int, int],
    image_id: str,
    *,
    min_kept_area_frac: float = 0.5,
) -> list[EvaluationGroundTruth]:
    """Shift native GT boxes into a lossless common-overlap crop without altering native geometry."""
    r0, r1, c0, c1 = crop_bounds
    crop_h, crop_w = float(r1 - r0), float(c1 - c0)
    kept: list[EvaluationGroundTruth] = []
    for idx, box in enumerate(boxes_xyxy, start=1):
        orig_area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
        x1 = min(max(box[0] - c0, 0.0), crop_w)
        y1 = min(max(box[1] - r0, 0.0), crop_h)
        x2 = min(max(box[2] - c0, 0.0), crop_w)
        y2 = min(max(box[3] - r0, 0.0), crop_h)
        if x2 <= x1 or y2 <= y1:
            continue
        if ((x2 - x1) * (y2 - y1)) / orig_area < min_kept_area_frac:
            continue
        kept.append(
            EvaluationGroundTruth(
                image_id=image_id,
                annotation_id=f"{image_id}:{idx}",
                box=[x1, y1, x2, y2],
                visibility_level=None,
                pose="AOS_common_crop",
            )
        )
    return kept


def build_label_free_aligned_pairs(
    yolo_zip_path: Path,
    pairs_per_scene: int = 10,
    min_frame_stride: int = 3,
    min_overlap: float = 0.70,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discover & register matched (Single, Integral) pairs strictly on TRAIN + VALID via label-free FFT PCC."""
    pairs: list[dict[str, Any]] = []
    scene_audits: dict[str, Any] = {}
    t_reg_total = 0.0
    total_frames_scanned = 0

    with zipfile.ZipFile(yolo_zip_path, "r") as z:
        names = z.namelist()
        # Audit split counts without touching TEST imagery or labels
        published_test_info = {}
        for jf in sorted(n for n in names if n.startswith("YOLO/results/") and n.endswith(".json")):
            data = json.loads(z.read(jf).decode("utf-8"))
            published_test_info[jf] = {
                "num_entries": len(data),
                "split": "TEST_ONLY_LOCKED",
                "note": "Schedl et al. (2020) YOLOv3-SPP precomputed TEST predictions; not comparable on TRAIN+VALID.",
            }

        for split, scene, is_empty in TRAIN_VALID_SCENES:
            if split not in ALLOWED_SPLITS:  # pragma: no cover
                raise RuntimeError(f"Refusing to access disallowed split: {split}")
            aos_cands = [
                n for n in names
                if n.startswith(f"YOLO/data/SARAOS/AOS/{split}/{scene}/")
                and n.endswith("_rot000_fpH0.00_rx0.0_ry0.0.png")
            ]
            if len(aos_cands) != 1:
                raise RuntimeError(f"Expected 1 canonical AOS integral image for {split}/{scene}, got {aos_cands}")
            aos_png = aos_cands[0]
            aos_u8 = np.asarray(Image.open(io.BytesIO(z.read(aos_png))).convert("L"), dtype=np.uint8)
            aos_f = aos_u8.astype(np.float32) / 255.0
            aos_boxes_full = parse_yolo_boxes_xyxy(z.read(aos_png[:-4] + ".txt").decode("utf-8"), 512, 512)

            img_cands = sorted(
                n for n in names
                if n.startswith(f"YOLO/data/SARAOS/img/{split}/{scene}/")
                and n.endswith("_rot000.png")
            )
            cands = []
            t0 = time.perf_counter()
            for idx, imp in enumerate(img_cands):
                mov_u8 = np.asarray(Image.open(io.BytesIO(z.read(imp))).convert("L"), dtype=np.uint8)
                mov_f = mov_u8.astype(np.float32) / 255.0
                shift, _, _ = phase_cross_correlation(aos_f, mov_f, upsample_factor=1, normalization="phase")
                dy, dx = int(round(float(shift[0]))), int(round(float(shift[1])))
                ncc, ov, crop_ref, crop_mov = compute_overlap_and_ncc(aos_f, mov_f, dy, dx)
                if ov >= min_overlap:
                    cands.append((ncc * ov, ncc, ov, dy, dx, idx, imp, crop_ref, crop_mov))
            t_scene = time.perf_counter() - t0
            t_reg_total += t_scene
            total_frames_scanned += len(img_cands)

            cands.sort(reverse=True)
            chosen = []
            for item in cands:
                if all(abs(item[5] - c[5]) >= min_frame_stride for c in chosen):
                    chosen.append(item)
                if len(chosen) == pairs_per_scene:
                    break
            if len(chosen) < pairs_per_scene:
                raise RuntimeError(f"Only found {len(chosen)}/{pairs_per_scene} pairs for {split}/{scene}")

            # Independent post-hoc GT alignment verification (never used for frame selection!)
            raw_ious, aligned_ious, aligned_errs = [], [], []
            for rank_idx, (_, ncc, ov, dy, dx, frame_idx, imp, crop_ref, crop_mov) in enumerate(chosen, start=1):
                pair_id = f"{split}:{scene}:p{rank_idx:02d}"
                img_u8 = np.asarray(Image.open(io.BytesIO(z.read(imp))).convert("L"), dtype=np.uint8)
                img_boxes_full = parse_yolo_boxes_xyxy(z.read(imp[:-4] + ".txt").decode("utf-8"), 512, 512)

                gt_single = crop_and_preserve_boxes(img_boxes_full, crop_mov, pair_id)
                gt_aos = crop_and_preserve_boxes(aos_boxes_full, crop_ref, pair_id)

                # Measure unaligned vs aligned box agreement for the geometry audit
                pair_raw_iou = None
                pair_aligned_iou = None
                pair_aligned_err = None
                if gt_aos and gt_single:
                    r_ious = [
                        max((box_iou(ab, sb) for sb in img_boxes_full), default=0.0)
                        for ab in aos_boxes_full
                    ]
                    a_ious = [
                        max((box_iou(ga.box, gs.box) for gs in gt_single), default=0.0)
                        for ga in gt_aos
                    ]
                    ac = np.array([[(g.box[0] + g.box[2]) / 2, (g.box[1] + g.box[3]) / 2] for g in gt_aos])
                    sc = np.array([[(g.box[0] + g.box[2]) / 2, (g.box[1] + g.box[3]) / 2] for g in gt_single])
                    dmat = np.linalg.norm(ac[:, None, :] - sc[None, :, :], axis=2)
                    ri, ci = linear_sum_assignment(dmat)
                    pair_raw_iou = float(np.mean(r_ious))
                    pair_aligned_iou = float(np.mean(a_ious))
                    pair_aligned_err = float(np.median(dmat[ri, ci]))
                    raw_ious.append(pair_raw_iou)
                    aligned_ious.append(pair_aligned_iou)
                    aligned_errs.append(pair_aligned_err)

                r0_ref, r1_ref, c0_ref, c1_ref = crop_ref
                r0_mov, r1_mov, c0_mov, c1_mov = crop_mov
                pairs.append(
                    {
                        "pair_id": pair_id,
                        "split": split,
                        "scene": scene,
                        "is_empty": is_empty,
                        "single_zip_member": imp,
                        "integral_zip_member": aos_png,
                        "frame_index": frame_idx,
                        "dy": dy,
                        "dx": dx,
                        "ncc": float(ncc),
                        "overlap": float(ov),
                        "crop_ref": list(crop_ref),
                        "crop_mov": list(crop_mov),
                        "crop_height": int(r1_ref - r0_ref),
                        "crop_width": int(c1_ref - c0_ref),
                        "raw_unaligned_mean_iou": pair_raw_iou,
                        "aligned_mean_iou": pair_aligned_iou,
                        "aligned_median_center_err_px": pair_aligned_err,
                        "single_crop_u8": img_u8[r0_mov:r1_mov, c0_mov:c1_mov].copy(),
                        "integral_crop_u8": aos_u8[r0_ref:r1_ref, c0_ref:c1_ref].copy(),
                        "gt_single": gt_single,
                        "gt_aos": gt_aos,
                    }
                )

            scene_audits[f"{split}/{scene}"] = {
                "is_empty": is_empty,
                "total_rot000_single_frames": len(img_cands),
                "eligible_overlap_frames": len(cands),
                "selected_pairs": len(chosen),
                "median_ncc": float(np.median([c[1] for c in chosen])),
                "median_overlap": float(np.median([c[2] for c in chosen])),
                "raw_unaligned_median_iou": float(np.median(raw_ious)) if raw_ious else None,
                "aligned_median_iou": float(np.median(aligned_ious)) if aligned_ious else None,
                "aligned_median_err_px": float(np.median(aligned_errs)) if aligned_errs else None,
                "registration_scan_seconds": t_scene,
            }

    audit = {
        "allowed_splits": list(ALLOWED_SPLITS),
        "test_split_locked": True,
        "total_rot000_single_frames_scanned": total_frames_scanned,
        "total_registration_seconds": t_reg_total,
        "registration_ms_per_frame": (t_reg_total / max(1, total_frames_scanned)) * 1000.0,
        "selected_pairs_total": len(pairs),
        "positive_pairs": sum(1 for p in pairs if not p["is_empty"]),
        "empty_pairs": sum(1 for p in pairs if p["is_empty"]),
        "scenes": scene_audits,
        "published_yolov3_spp_test_jsons": published_test_info,
    }
    return pairs, audit


def compute_froc(
    gt_map: dict[str, list[EvaluationGroundTruth]],
    preds_by_img: dict[str, list[EvaluationPrediction]],
    image_ids: list[str],
    iou_threshold: float,
) -> dict[str, Any]:
    total_gt = sum(len(gt_map.get(iid, [])) for iid in image_ids)
    n_imgs = max(1, len(image_ids))
    events: list[tuple[float, int]] = []
    for iid in image_ids:
        gts = gt_map.get(iid, [])
        preds = sorted(preds_by_img.get(iid, []), key=lambda p: p.confidence, reverse=True)
        matched: set[int] = set()
        for pred in preds:
            best_iou, best_gi = 0.0, -1
            for gi, gt in enumerate(gts):
                if gi in matched:
                    continue
                iou = box_iou(gt.box, pred.box)
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_gi >= 0 and best_iou >= iou_threshold:
                matched.add(best_gi)
                events.append((float(pred.confidence), 1))
            else:
                events.append((float(pred.confidence), 0))
    events.sort(key=lambda x: x[0], reverse=True)
    tp = fp = 0
    pts = []
    i, n = 0, len(events)
    while i < n:
        sc = events[i][0]
        while i < n and events[i][0] == sc:
            if events[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        pts.append((fp / n_imgs, tp / max(1, total_gt), sc))
    budgets = {}
    for b in FROC_FP_GRID:
        elig = [pt for pt in pts if pt[0] <= b + 1e-12]
        if elig:
            best = max(elig, key=lambda pt: (pt[1], -pt[0]))
            budgets[str(b)] = {"recall": float(best[1]), "achieved_fp": float(best[0]), "score_thr": float(best[2])}
        else:
            budgets[str(b)] = {"recall": 0.0, "achieved_fp": 0.0, "score_thr": None}
    return {"iou_threshold": iou_threshold, "at_fp_budgets": budgets}


def evaluate_representation(
    image_ids: list[str],
    gt_map: dict[str, list[EvaluationGroundTruth]],
    preds_by_img: dict[str, list[EvaluationPrediction]],
    threshold: float,
    *,
    include_pycoco: bool = True,
) -> dict[str, Any]:
    gt_flat = [g for iid in image_ids for g in gt_map.get(iid, [])]
    preds_flat = [p for iid in image_ids for p in preds_by_img.get(iid, [])]
    op50 = evaluate_custom_metrics(gt_map, preds_by_img, image_ids, threshold, 0.50)
    op75 = evaluate_custom_metrics(gt_map, preds_by_img, image_ids, threshold, 0.75)

    p = float(op50["overall"]["precision"])
    r = float(op50["overall"]["recall"])
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    # Localization IoU distribution of matched TPs at locked threshold + small-person (<1024 px²) recall
    tp_ious: list[float] = []
    small_gt = small_tp = med_gt = med_tp = 0
    matched_gt_ids: set[str] = set()
    for iid in image_ids:
        gts = gt_map.get(iid, [])
        preds = [
            pr for pr in sorted(preds_by_img.get(iid, []), key=lambda x: x.confidence, reverse=True)
            if pr.confidence >= threshold
        ]
        matched: dict[int, float] = {}
        for pr in preds:
            best_iou, best_gi = 0.0, -1
            for gi, gt in enumerate(gts):
                if gi in matched:
                    continue
                iou = box_iou(gt.box, pr.box)
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_gi >= 0 and best_iou >= 0.50:
                matched[best_gi] = float(best_iou)
        for gi, gt in enumerate(gts):
            area = (gt.box[2] - gt.box[0]) * (gt.box[3] - gt.box[1])
            is_small = area < 1024.0
            if is_small:
                small_gt += 1
            else:
                med_gt += 1
            if gi in matched:
                tp_ious.append(matched[gi])
                matched_gt_ids.add(str(gt.annotation_id))
                if is_small:
                    small_tp += 1
                else:
                    med_tp += 1

    if gt_flat:
        coco_loc = evaluate_coco_style(gt_flat, preds_flat, image_ids)
        pycoco = evaluate_pycocotools(gt_flat, preds_flat, image_ids) if include_pycoco else {"available": False}
        ap = float(pycoco["AP"]) if pycoco.get("available") else float(coco_loc["AP"])
        ap50 = float(pycoco["AP50"]) if pycoco.get("available") else float(coco_loc["AP50"])
        ap75 = float(pycoco["AP75"]) if pycoco.get("available") else float(coco_loc["AP75"])
        ar100 = float(pycoco["AR@100"]) if pycoco.get("available") else float(coco_loc["AR_by_max_dets"]["100"])
        ap_small = float(pycoco["AP_small"]) if pycoco.get("available") else None
        ap_medium = float(pycoco["AP_medium"]) if pycoco.get("available") else None
        froc50 = compute_froc(gt_map, preds_by_img, image_ids, 0.50)
        froc75 = compute_froc(gt_map, preds_by_img, image_ids, 0.75)
        f50_0425 = float(froc50["at_fp_budgets"]["0.425"]["recall"])
        f75_0425 = float(froc75["at_fp_budgets"]["0.425"]["recall"])
        f50_030 = float(froc50["at_fp_budgets"]["0.3"]["recall"])
        f75_030 = float(froc75["at_fp_budgets"]["0.3"]["recall"])
    else:
        ap = ap50 = ap75 = ar100 = ap_small = ap_medium = None
        froc50 = froc75 = None
        f50_0425 = f75_0425 = f50_030 = f75_030 = None

    return {
        "num_images": len(image_ids),
        "gt_count": len(gt_flat),
        "AP": ap,
        "AP50": ap50,
        "AP75": ap75,
        "AR100": ar100,
        "AP_small": ap_small,
        "AP_medium": ap_medium,
        "recall": r if gt_flat else None,
        "locked_iou75_recall": float(op75["overall"]["recall"]) if gt_flat else None,
        "precision": p if gt_flat else None,
        "F1": f1 if gt_flat else None,
        "fp_per_image": float(op50["false_positives_per_image"]),
        "true_positives": int(op50["overall"]["true_positives"]),
        "false_positives": int(op50["overall"]["false_positives"]),
        "false_negatives": int(op50["overall"]["false_negatives"]),
        "recall_small_lt1024": (small_tp / small_gt) if small_gt > 0 else None,
        "recall_medium_ge1024": (med_tp / med_gt) if med_gt > 0 else None,
        "small_gt_count": small_gt,
        "tp_mean_iou": float(np.mean(tp_ious)) if tp_ious else None,
        "tp_median_iou": float(np.median(tp_ious)) if tp_ious else None,
        "froc_iou50_at_0425": f50_0425,
        "froc_iou75_at_0425": f75_0425,
        "froc_iou50_at_030": f50_030,
        "froc_iou75_at_030": f75_030,
        "matched_gt_ids": matched_gt_ids,
        "froc50_curve": froc50,
        "froc75_curve": froc75,
    }


def select_calibration_threshold(
    cal_ids: list[str],
    gt_map: dict[str, list[EvaluationGroundTruth]],
    preds_by_img: dict[str, list[EvaluationPrediction]],
    fp_budget: float,
) -> tuple[float, float, float]:
    """Select threshold strictly on calibration scenes maximizing IoU50 recall under FP <= budget."""
    best = None
    for thr in CAL_SWEEP_THRESHOLDS:
        m = evaluate_custom_metrics(gt_map, preds_by_img, cal_ids, float(thr), 0.50)
        fp = float(m["false_positives_per_image"])
        rec = float(m["overall"]["recall"])
        if fp <= fp_budget + 1e-12:
            key = (round(rec, 12), round(-fp, 12), float(thr))
            if best is None or key > best[0]:
                best = (key, float(thr), rec, fp)
    if best is None:
        # Strictest threshold fallback when budget cannot be met even at 0.999
        thr = float(CAL_SWEEP_THRESHOLDS[-1])
        m = evaluate_custom_metrics(gt_map, preds_by_img, cal_ids, thr, 0.50)
        return thr, float(m["overall"]["recall"]), float(m["false_positives_per_image"])
    return best[1], best[2], best[3]


def run_dinov3_mvr_on_images(
    model_name: str,
    ckpt_path: Path,
    image_items: list[dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    from scripts.evaluate_phase15_pop import load_model

    _, infer = load_model(ckpt_path, device)
    preds: dict[str, list[EvaluationPrediction]] = {}
    peak = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for idx, item in enumerate(image_items, start=1):
            with Image.open(item["path"]) as im:
                decoded = infer(preprocess_thermal(im))
            preds[item["key"]] = [
                EvaluationPrediction(item["pair_id"], list(d["box"]), float(d["confidence"]))
                for d in decoded
            ]
            if device.type == "mps":
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
            elif device.type == "cuda":
                peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
            if idx % 80 == 0 or idx == len(image_items):
                print(f"  [{model_name}] {idx}/{len(image_items)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    return preds, {
        "model": model_name,
        "num_images": len(image_items),
        "ms_per_image": (elapsed / max(1, len(image_items))) * 1000.0,
        "peak_device_memory_mib": peak / (1024.0 * 1024.0),
        "process_max_rss_mib": process_rss_mib(),
    }


def run_yolo_on_images(
    yolo_python: Path,
    ckpt_path: Path,
    image_items: list[dict[str, Any]],
    device: str,
    work_dir: Path,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    in_json = work_dir / "yolo_in.json"
    out_json = work_dir / "yolo_out.json"
    in_json.write_text(
        json.dumps([{"key": x["key"], "pair_id": x["pair_id"], "path": x["path"]} for x in image_items]),
        encoding="utf-8",
    )
    helper = """
import json, resource, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

ckpt, inp, outp, dev = sys.argv[1:5]
rows = json.loads(Path(inp).read_text(encoding="utf-8"))
model = YOLO(ckpt)
preds = {}
peak = 0
t0 = time.perf_counter()
for r in rows:
    with Image.open(r["path"]) as im:
        rgb = np.asarray(im.convert("RGB"))
    boxes = model.predict(rgb, device=dev, imgsz=640, conf=0.001, iou=0.50, max_det=300, verbose=False, save=False)[0].boxes
    preds[r["key"]] = [
        {"pair_id": r["pair_id"], "box": [float(v) for v in x[:4]], "confidence": float(x[4])}
        for x in boxes.data.cpu().tolist() if int(x[5]) == 0
    ]
    if dev == "mps":
        peak = max(peak, int(torch.mps.driver_allocated_memory()))
    elif dev.startswith("cuda"):
        peak = max(peak, int(torch.cuda.max_memory_allocated()))
if dev == "mps":
    torch.mps.synchronize()
elif dev.startswith("cuda"):
    torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mib = (rss if sys.platform == "darwin" else rss * 1024) / (1024.0 * 1024.0)
Path(outp).write_text(json.dumps({
    "predictions": preds,
    "runtime": {
        "model": "thermal_yolo11s",
        "num_images": len(rows),
        "ms_per_image": (elapsed / max(1, len(rows))) * 1000.0,
        "peak_device_memory_mib": peak / (1024.0 * 1024.0),
        "process_max_rss_mib": rss_mib,
    },
}), encoding="utf-8")
"""
    subprocess.run([str(yolo_python), "-c", helper, str(ckpt_path), str(in_json), str(out_json), str(device)], check=True)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    preds = {
        k: [EvaluationPrediction(d["pair_id"], d["box"], float(d["confidence"])) for d in dets]
        for k, dets in payload["predictions"].items()
    }
    return preds, payload["runtime"]


def run_dino_unet_on_images(
    ckpt_path: Path,
    image_items: list[dict[str, Any]],
    device: torch.device,
    *,
    local_files_only: bool = True,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    model = load_dino_unet_inspired(local_files_only=local_files_only)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trainable = payload["trainable_state"] if "trainable_state" in payload else payload
    model.load_trainable_state_dict(trainable)
    model.to(device).eval()

    preds: dict[str, list[EvaluationPrediction]] = {}
    peak = 0
    t_fwd = 0.0
    t_post = 0.0
    with torch.inference_mode():
        for item in image_items:
            with Image.open(item["path"]) as im:
                gray = im.convert("L")
                sw, sh = gray.size
                resized = gray.resize((320, 256), Image.Resampling.BILINEAR)
            g = np.asarray(resized, dtype=np.float32) / 255.0
            rgb = np.stack([g, g, g], axis=0)[None, ...]
            x = torch.from_numpy(rgb).to(device=device, dtype=torch.float32)
            tf0 = time.perf_counter()
            prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
            if device.type == "mps":
                torch.mps.synchronize()
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
                peak = max(peak, int(torch.cuda.max_memory_allocated(device)))
            t_fwd += time.perf_counter() - tf0

            tp0 = time.perf_counter()
            dets = mask_probabilities_to_detections(
                prob,
                source_size=(sw, sh),
                mask_threshold=0.30,
                minimum_area=64,
                score_aggregation="p90",
            )
            t_post += time.perf_counter() - tp0
            preds[item["key"]] = [
                EvaluationPrediction(item["pair_id"], list(d["box"]), float(d["confidence"]))
                for d in dets
            ]
    n = max(1, len(image_items))
    return preds, {
        "model": "dino_unet_pseudo_mask_p16c7",
        "num_images": len(image_items),
        "forward_ms_per_image": (t_fwd / n) * 1000.0,
        "postproc_ms_per_image": (t_post / n) * 1000.0,
        "ms_per_image": ((t_fwd + t_post) / n) * 1000.0,
        "peak_device_memory_mib": peak / (1024.0 * 1024.0),
        "process_max_rss_mib": process_rss_mib(),
    }


def save_visualizations(
    pairs: list[dict[str, Any]],
    image_dir: Path,
    preds_by_model_rep: dict[tuple[str, str], dict[str, list[EvaluationPrediction]]],
    overall_rows: list[dict[str, Any]],
    out_dir: Path,
) -> list[str]:
    vis_dir = out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Aggregate Bar Chart (AP, AP50, AP75, Recall, FP/img across A/B/C/D for all 4 models)
    models = list(MODEL_SPECS.keys())
    rep_labels = {"A_single_thermal": "Single", "B_integral_thermal": "Integral", "C_simple_fusion": "Simple 0.5/0.5", "D_bimber_fusion": "Bimber VGG19"}
    rep_colors = {"A_single_thermal": "#64748B", "B_integral_thermal": "#0F766E", "C_simple_fusion": "#D97706", "D_bimber_fusion": "#7C3AED"}
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.4))
    x = np.arange(len(models))
    w = 0.20
    for ax, metric, title in (
        (axes[0], "AP", "Ranked AP (80 matched pairs)"),
        (axes[1], "AP75", "Ranked AP75 (Localization)"),
        (axes[2], "recall", "Source-Locked Recall (IoU≥0.50)"),
        (axes[3], "fp_per_image", "Source-Locked FP / image"),
    ):
        for ri, rep in enumerate(REPRESENTATIONS):
            vals = [
                next(r[metric] for r in overall_rows if r["model"] == m and r["representation"] == rep and r["gt_frame"] == "native")
                for m in models
            ]
            ax.bar(x + (ri - 1.5) * w, vals, width=w, label=rep_labels[rep], color=rep_colors[rep])
        if metric == "fp_per_image":
            ax.axhline(0.425, color="#DC2626", ls="--", lw=1.0)
        ax.set_xticks(x, ["Frozen\nMVR", "LoRA\nMVR", "YOLO11s", "DinoUNet\n(16C.7)"], fontsize=8.5)
        ax.set_title(title, fontsize=9.5)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    p_bar = vis_dir / "mr08_mr17_representation_comparison.png"
    fig.savefig(p_bar, dpi=180)
    plt.close(fig)
    saved.append(str(p_bar))

    # 2. Representative success & failure 4-panel visual overlays (using LoRA MVR & DinoUNet)
    for model_name in ("thermal_lora_full_mvr", "dino_unet_pseudo_mask_p16c7"):
        thr = MODEL_SPECS[model_name]["source_threshold"]
        # Pick 1 positive pair where Bimber beats Single/Integral in TP count, and 1 failure/empty pair
        pos_pairs = [p for p in pairs if not p["is_empty"]]
        emp_pairs = [p for p in pairs if p["is_empty"]]
        scored_pos = []
        for p in pos_pairs:
            pid = p["pair_id"]
            ev_b = evaluate_custom_metrics({pid: p["gt_aos"]}, {pid: preds_by_model_rep[(model_name, "B_integral_thermal")][pid]}, [pid], thr, 0.50)
            ev_d = evaluate_custom_metrics({pid: p["gt_aos"]}, {pid: preds_by_model_rep[(model_name, "D_bimber_fusion")][pid]}, [pid], thr, 0.50)
            scored_pos.append((ev_d["overall"]["true_positives"] - ev_b["overall"]["true_positives"], ev_d["overall"]["true_positives"], p))
        scored_pos.sort(key=lambda t: (t[0], t[1]), reverse=True)
        examples = [
            ("best_fusion_gain", scored_pos[0][2]),
            ("worst_fusion_drop", scored_pos[-1][2]),
            ("empty_negative_control", emp_pairs[0]),
        ]
        for tag, pair in examples:
            pid = pair["pair_id"]
            fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.0))
            for ax, rep in zip(axes, REPRESENTATIONS):
                img_path = image_dir / rep / f"{pid.replace(':', '_')}.png"
                im = np.asarray(Image.open(img_path).convert("L"))
                ax.imshow(im, cmap="gray")
                gts = pair["gt_single"] if rep == "A_single_thermal" else pair["gt_aos"]
                for g in gts:
                    x1, y1, x2, y2 = g.box
                    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.4, edgecolor="#22C55E", facecolor="none"))
                preds = [pr for pr in preds_by_model_rep[(model_name, rep)][pid] if pr.confidence >= thr]
                for pr in preds:
                    x1, y1, x2, y2 = pr.box
                    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.2, edgecolor="#EF4444", ls="--", facecolor="none"))
                ax.set_title(f"{rep_labels[rep]}\nGT={len(gts)} Pred={len(preds)}", fontsize=9)
                ax.axis("off")
            fig.suptitle(f"{model_name} — {tag} ({pid}, thr={thr})", fontsize=10.5)
            fig.tight_layout()
            out_p = vis_dir / f"{model_name}_{tag}.png"
            fig.savefig(out_p, dpi=160)
            plt.close(fig)
            saved.append(str(out_p))
    return saved


def update_workbook(
    source_wb: Path | None,
    dest_wb: Path,
    overall_rows: list[dict[str, Any]],
    loso_rows: list[dict[str, Any]],
) -> str | None:
    if source_wb is None or not source_wb.is_file():
        return None
    import openpyxl

    wb = openpyxl.load_workbook(source_wb)
    for name in ("MR08_17 SingleVsIntFusion", "MR08_17 SceneCal_LOSO"):
        if name in wb.sheetnames:
            del wb[name]
    ws1 = wb.create_sheet(title="MR08_17 SingleVsIntFusion")
    c1 = [
        "model", "representation", "gt_frame", "source_threshold", "num_images", "gt_count",
        "AP", "AP50", "AP75", "AR100", "AP_small", "AP_medium",
        "recall", "locked_iou75_recall", "precision", "F1", "fp_per_image",
        "empty_fp_per_image", "recall_small_lt1024", "tp_mean_iou", "tp_median_iou",
        "froc_iou50_at_0425", "froc_iou75_at_0425", "ms_per_image", "fusion_ms_per_image",
    ]
    ws1.append(c1)
    for r in overall_rows:
        ws1.append([r.get(k) for k in c1])

    ws2 = wb.create_sheet(title="MR08_17 SceneCal_LOSO")
    c2 = list(loso_rows[0].keys())
    ws2.append(c2)
    for r in loso_rows:
        ws2.append([r.get(k) for k in c2])

    dest_wb.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dest_wb)
    return str(dest_wb)


def main() -> None:
    default_paths = ProjectPaths.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo-zip", type=Path, default=default_paths.data / "aos/downloads/YOLO.zip")
    parser.add_argument("--fusion-code-zip", type=Path, default=default_paths.data / "aos/fusion_2024/downloads/Code.zip")
    parser.add_argument("--fusion-data-zip", type=Path, default=default_paths.data / "aos/fusion_2024/downloads/Data.zip")
    parser.add_argument("--fusion-code-dir", type=Path, default=default_paths.data / "aos/fusion_2024/code")
    parser.add_argument("--outputs-root", type=Path, default=default_paths.outputs)
    parser.add_argument("--output-dir", type=Path, default=default_paths.outputs / "mr08_mr17_aos_single_integral_fusion")
    parser.add_argument("--yolo-python", type=Path, default=default_paths.outputs.parent / ".venv-yolo/bin/python")
    parser.add_argument("--source-workbook", type=Path, default=default_paths.outputs / "mr18a_aos_image_formation_sensitivity/LogXY_Benchmark_20261211_mr18a.xlsx")
    parser.add_argument("--pairs-per-scene", type=int, default=10)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument("--local-files-only", action="store_true")
    add_wandb_arguments(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output_dir}")

    # 1. Verify archive MD5s & checkpoint SHA-256s
    archive_md5s = {
        "YOLO.zip": verify_digest(args.yolo_zip, EXPECTED_ARCHIVE_MD5["YOLO.zip"], "md5", "YOLO.zip"),
        "Code.zip": verify_digest(args.fusion_code_zip, EXPECTED_ARCHIVE_MD5["Code.zip"], "md5", "Code.zip"),
        "Data.zip": verify_digest(args.fusion_data_zip, EXPECTED_ARCHIVE_MD5["Data.zip"], "md5", "Data.zip"),
    }
    verified_ckpts: dict[str, dict[str, Any]] = {}
    for m_name, spec in MODEL_SPECS.items():
        p = args.outputs_root / spec["relative_output_path"]
        sha = verify_digest(p, spec["expected_sha256"], "sha256", m_name)
        verified_ckpts[m_name] = {**spec, "resolved_path": str(p), "sha256": sha}

    device = select_device(args.device)

    # 2. Mandatory online W&B tracking BEFORE execution
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "mr08_mr17_aos_single_integral_fusion",
            group=tracking.group or "mr08_mr17_aos_single_integral_fusion",
            tags=(*tracking.tags, "mr-08", "mr-17", "aos", "single-vs-integral", "fusion", "thermal"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="mr08_mr17_aos_single_integral_fusion",
        ),
        config={
            "phase": "MR-08 / MR-17",
            "date": "2026-12-11",
            "archive_md5s": archive_md5s,
            "checkpoints": {k: v["sha256"] for k, v in verified_ckpts.items()},
            "allowed_splits": list(ALLOWED_SPLITS),
            "test_split_locked": True,
            "pairs_per_scene": args.pairs_per_scene,
            "zero_retraining": True,
            "device": str(device),
        },
        job_type="eval",
    )

    args.output_dir.mkdir(parents=True)

    # 3. Reproduce Youssef & Bimber (2024) on official demos (MPS & CPU)
    print("=== Reproducing Youssef & Bimber (2024) on 6 official demos ===", flush=True)
    repro_mps = verify_exact_reproduction_on_official_demos(args.fusion_code_dir, device)
    repro_cpu = verify_exact_reproduction_on_official_demos(args.fusion_code_dir, torch.device("cpu"))
    print(f"  Demo repro: {device}={repro_mps['mean_latency_ms']:.1f} ms/img, CPU={repro_cpu['mean_latency_ms']:.1f} ms/img", flush=True)

    # 4. Build label-free registered pairs on TRAIN + VALID (TEST strictly locked)
    print("=== Building label-free FFT phase-correlation aligned (Single, Integral) pairs on TRAIN+VALID ===", flush=True)
    pairs, geom_audit = build_label_free_aligned_pairs(args.yolo_zip, pairs_per_scene=args.pairs_per_scene)
    print(f"  Built {len(pairs)} pairs ({geom_audit['positive_pairs']} positive, {geom_audit['empty_pairs']} empty) in {geom_audit['total_registration_seconds']:.1f}s", flush=True)

    # 5. Materialize aligned common-overlap crops & fused representations (A/B/C/D) locally
    image_dir = args.output_dir / "aligned_images"
    for rep in REPRESENTATIONS:
        (image_dir / rep).mkdir(parents=True, exist_ok=True)

    fusion_engine = BimberVGG19FusionEngine(device, pretrained=True)
    t_simple = 0.0
    t_bimber = 0.0
    image_items: list[dict[str, Any]] = []
    for pair in pairs:
        pid = pair["pair_id"]
        fname = f"{pid.replace(':', '_')}.png"
        s_u8 = pair["single_crop_u8"]
        i_u8 = pair["integral_crop_u8"]

        ts0 = time.perf_counter()
        c_u8 = simple_aligned_fusion(s_u8, i_u8, alpha=0.5)
        t_simple += time.perf_counter() - ts0

        tb0 = time.perf_counter()
        d_u8 = fusion_engine.fuse_thermal_single_and_integral(s_u8, i_u8)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
        t_bimber += time.perf_counter() - tb0

        for rep, arr in (
            ("A_single_thermal", s_u8),
            ("B_integral_thermal", i_u8),
            ("C_simple_fusion", c_u8),
            ("D_bimber_fusion", d_u8),
        ):
            out_p = image_dir / rep / fname
            Image.fromarray(arr, mode="L").save(out_p)
            image_items.append({"key": f"{rep}|{pid}", "rep": rep, "pair_id": pid, "path": str(out_p)})

    fusion_overhead_ms = {
        "A_single_thermal": 0.0,
        "B_integral_thermal": 0.0,
        "C_simple_fusion": (t_simple / len(pairs)) * 1000.0,
        "D_bimber_fusion": (t_bimber / len(pairs)) * 1000.0,
    }
    print(f"  Fusion preprocessing overhead: simple={fusion_overhead_ms['C_simple_fusion']:.2f} ms/img, bimber={fusion_overhead_ms['D_bimber_fusion']:.2f} ms/img", flush=True)

    # 6. Run all 4 thermal detectors across all 320 aligned images
    raw_preds_by_model: dict[str, dict[str, list[EvaluationPrediction]]] = {}
    runtime_by_model: dict[str, dict[str, Any]] = {}

    for m_name in ("thermal_frozen_full_mvr", "thermal_lora_full_mvr"):
        print(f"=== Running {m_name} on {len(image_items)} images ===", flush=True)
        pr, rt = run_dinov3_mvr_on_images(m_name, Path(verified_ckpts[m_name]["resolved_path"]), image_items, device)
        raw_preds_by_model[m_name] = pr
        runtime_by_model[m_name] = rt

    print(f"=== Running thermal_yolo11s (isolated .venv-yolo) on {len(image_items)} images ===", flush=True)
    y_pr, y_rt = run_yolo_on_images(
        args.yolo_python, Path(verified_ckpts["thermal_yolo11s"]["resolved_path"]), image_items, str(device), args.output_dir
    )
    raw_preds_by_model["thermal_yolo11s"] = y_pr
    runtime_by_model["thermal_yolo11s"] = y_rt

    print(f"=== Running dino_unet_pseudo_mask_p16c7 on {len(image_items)} images ===", flush=True)
    u_pr, u_rt = run_dino_unet_on_images(
        Path(verified_ckpts["dino_unet_pseudo_mask_p16c7"]["resolved_path"]),
        image_items,
        device,
        local_files_only=args.local_files_only,
    )
    raw_preds_by_model["dino_unet_pseudo_mask_p16c7"] = u_pr
    runtime_by_model["dino_unet_pseudo_mask_p16c7"] = u_rt

    # Split predictions into (model, rep) -> {pair_id: list[EvaluationPrediction]}
    preds_by_model_rep: dict[tuple[str, str], dict[str, list[EvaluationPrediction]]] = {}
    for m_name in MODEL_SPECS:
        for rep in REPRESENTATIONS:
            preds_by_model_rep[(m_name, rep)] = {
                p["pair_id"]: raw_preds_by_model[m_name][f"{rep}|{p['pair_id']}"]
                for p in pairs
            }

    # GT maps: native per representation (A uses gt_single; B/C/D use gt_aos) + sensitivity check on gt_single
    gt_single_map = {p["pair_id"]: p["gt_single"] for p in pairs}
    gt_aos_map = {p["pair_id"]: p["gt_aos"] for p in pairs}
    all_ids = [p["pair_id"] for p in pairs]
    empty_ids = [p["pair_id"] for p in pairs if p["is_empty"]]
    pos_scenes = ["O1", "O2", "O3", "O4", "O5", "O6"]

    # 7. Protocol 1: Source-locked zero-shot evaluation + sensitivity check + recovered/lost TPs + per-scene paired deltas
    overall_rows: list[dict[str, Any]] = []
    per_scene_rows: list[dict[str, Any]] = []
    tp_delta_rows: list[dict[str, Any]] = []
    paired_scene_summary: list[dict[str, Any]] = []

    for m_name, spec in MODEL_SPECS.items():
        thr = spec["source_threshold"]
        ev_by_rep: dict[str, dict[str, Any]] = {}
        for rep in REPRESENTATIONS:
            gt_native = gt_single_map if rep == "A_single_thermal" else gt_aos_map
            ev = evaluate_representation(all_ids, gt_native, preds_by_model_rep[(m_name, rep)], thr)
            ev_emp = evaluate_representation(empty_ids, gt_native, preds_by_model_rep[(m_name, rep)], thr, include_pycoco=False)
            ev_by_rep[rep] = ev
            overall_rows.append(
                {
                    "model": m_name,
                    "representation": rep,
                    "gt_frame": "native",
                    "source_threshold": thr,
                    **{k: v for k, v in ev.items() if k not in ("matched_gt_ids", "froc50_curve", "froc75_curve")},
                    "empty_fp_per_image": ev_emp["fp_per_image"],
                    "ms_per_image": runtime_by_model[m_name]["ms_per_image"],
                    "fusion_ms_per_image": fusion_overhead_ms[rep],
                    "peak_device_memory_mib": runtime_by_model[m_name]["peak_device_memory_mib"],
                }
            )
            # Sensitivity audit: also evaluate C/D against single-frame GT boxes
            if rep in ("C_simple_fusion", "D_bimber_fusion"):
                ev_alt = evaluate_representation(all_ids, gt_single_map, preds_by_model_rep[(m_name, rep)], thr)
                overall_rows.append(
                    {
                        "model": m_name,
                        "representation": rep,
                        "gt_frame": "single_gt_sensitivity_check",
                        "source_threshold": thr,
                        **{k: v for k, v in ev_alt.items() if k not in ("matched_gt_ids", "froc50_curve", "froc75_curve")},
                        "empty_fp_per_image": ev_emp["fp_per_image"],
                        "ms_per_image": runtime_by_model[m_name]["ms_per_image"],
                        "fusion_ms_per_image": fusion_overhead_ms[rep],
                        "peak_device_memory_mib": runtime_by_model[m_name]["peak_device_memory_mib"],
                    }
                )

            # Per-scene metrics
            for split, scene, is_empty in TRAIN_VALID_SCENES:
                sids = [p["pair_id"] for p in pairs if p["scene"] == scene]
                sev = evaluate_representation(sids, gt_native, preds_by_model_rep[(m_name, rep)], thr, include_pycoco=False)
                per_scene_rows.append(
                    {
                        "model": m_name,
                        "representation": rep,
                        "split": split,
                        "scene": scene,
                        "is_empty": is_empty,
                        **{k: v for k, v in sev.items() if k not in ("matched_gt_ids", "froc50_curve", "froc75_curve")},
                    }
                )

        # Recovered & lost TPs vs Integral (identical gt_aos_map IDs!) and paired 6-scene comparisons vs Single & Integral
        for fus_rep in ("C_simple_fusion", "D_bimber_fusion"):
            b_ids = ev_by_rep["B_integral_thermal"]["matched_gt_ids"]
            f_ids = ev_by_rep[fus_rep]["matched_gt_ids"]
            tp_delta_rows.append(
                {
                    "model": m_name,
                    "fusion_rep": fus_rep,
                    "vs_baseline": "B_integral_thermal",
                    "recovered_tp": len(f_ids - b_ids),
                    "lost_tp": len(b_ids - f_ids),
                    "net_tp_delta": len(f_ids) - len(b_ids),
                    "delta_AP": ev_by_rep[fus_rep]["AP"] - ev_by_rep["B_integral_thermal"]["AP"],
                    "delta_AP75": ev_by_rep[fus_rep]["AP75"] - ev_by_rep["B_integral_thermal"]["AP75"],
                    "delta_fp_per_image": ev_by_rep[fus_rep]["fp_per_image"] - ev_by_rep["B_integral_thermal"]["fp_per_image"],
                }
            )
            for base_rep in ("A_single_thermal", "B_integral_thermal"):
                d_aps, d_ap75s, d_recs, d_fps = [], [], [], []
                for sc in pos_scenes:
                    r_f = next(x for x in per_scene_rows if x["model"] == m_name and x["representation"] == fus_rep and x["scene"] == sc)
                    r_b = next(x for x in per_scene_rows if x["model"] == m_name and x["representation"] == base_rep and x["scene"] == sc)
                    d_aps.append(r_f["AP"] - r_b["AP"])
                    d_ap75s.append(r_f["AP75"] - r_b["AP75"])
                    d_recs.append(r_f["recall"] - r_b["recall"])
                    d_fps.append(r_f["fp_per_image"] - r_b["fp_per_image"])
                paired_scene_summary.append(
                    {
                        "model": m_name,
                        "fusion_rep": fus_rep,
                        "vs_baseline": base_rep,
                        "mean_delta_AP": float(np.mean(d_aps)),
                        "min_delta_AP": float(np.min(d_aps)),
                        "max_delta_AP": float(np.max(d_aps)),
                        "scenes_ap_improved_of_6": int(sum(1 for v in d_aps if v > 0)),
                        "mean_delta_AP75": float(np.mean(d_ap75s)),
                        "mean_delta_recall": float(np.mean(d_recs)),
                        "scenes_rec_improved_of_6": int(sum(1 for v in d_recs if v > 0)),
                        "mean_delta_fp": float(np.mean(d_fps)),
                    }
                )

    # 8. Protocol 2: Bounded scene-disjoint calibration-only threshold optimization (0.425 & 0.30)
    #    (a) Official TRAIN (7 scenes) -> VALID (O6, 1 scene)
    #    (b) 6-fold LOSO across positive scenes O1-O6 (calibrating on 5 other pos scenes + F8 + F10)
    cal_eval_rows: list[dict[str, Any]] = []
    for m_name in MODEL_SPECS:
        for rep in REPRESENTATIONS:
            gt_native = gt_single_map if rep == "A_single_thermal" else gt_aos_map
            pmap = preds_by_model_rep[(m_name, rep)]
            for budget in (0.425, 0.30):
                # (a) Official TRAIN -> VALID/O6
                tr_ids = [p["pair_id"] for p in pairs if p["split"] == "TRAIN"]
                va_ids = [p["pair_id"] for p in pairs if p["split"] == "VALID"]
                thr_tv, cal_r_tv, cal_fp_tv = select_calibration_threshold(tr_ids, gt_native, pmap, budget)
                ev_va = evaluate_representation(va_ids, gt_native, pmap, thr_tv, include_pycoco=False)
                cal_eval_rows.append(
                    {
                        "protocol": "official_TRAIN7_to_VALID_O6",
                        "model": m_name,
                        "representation": rep,
                        "fp_budget": budget,
                        "selected_threshold": thr_tv,
                        "cal_recall": cal_r_tv,
                        "cal_fp_per_image": cal_fp_tv,
                        "eval_recall": ev_va["recall"],
                        "eval_iou75_recall": ev_va["locked_iou75_recall"],
                        "eval_precision": ev_va["precision"],
                        "eval_fp_per_image": ev_va["fp_per_image"],
                        "transfers_under_budget": bool(ev_va["fp_per_image"] <= budget + 1e-12),
                    }
                )
                # (b) 6-fold scene-disjoint LOSO over O1-O6
                fold_recs, fold_r75s, fold_fps, fold_thrs, fold_pass = [], [], [], [], 0
                for held_sc in pos_scenes:
                    cal_ids = [p["pair_id"] for p in pairs if p["scene"] != held_sc]
                    ev_ids = [p["pair_id"] for p in pairs if p["scene"] == held_sc]
                    thr_f, _, _ = select_calibration_threshold(cal_ids, gt_native, pmap, budget)
                    ev_f = evaluate_representation(ev_ids, gt_native, pmap, thr_f, include_pycoco=False)
                    fold_thrs.append(thr_f)
                    fold_recs.append(ev_f["recall"])
                    fold_r75s.append(ev_f["locked_iou75_recall"])
                    fold_fps.append(ev_f["fp_per_image"])
                    if ev_f["fp_per_image"] <= budget + 1e-12:
                        fold_pass += 1
                cal_eval_rows.append(
                    {
                        "protocol": "LOSO_6fold_scene_disjoint",
                        "model": m_name,
                        "representation": rep,
                        "fp_budget": budget,
                        "selected_threshold": float(np.median(fold_thrs)),
                        "cal_recall": None,
                        "cal_fp_per_image": None,
                        "eval_recall": float(np.mean(fold_recs)),
                        "eval_iou75_recall": float(np.mean(fold_r75s)),
                        "eval_precision": None,
                        "eval_fp_per_image": float(np.mean(fold_fps)),
                        "transfers_under_budget": bool(np.mean(fold_fps) <= budget + 1e-12),
                        "folds_under_budget_of_6": fold_pass,
                    }
                )

    # 9. Local visualizations + workbook + online W&B tables & native charts
    vis_files = save_visualizations(pairs, image_dir, preds_by_model_rep, overall_rows, args.output_dir)
    dest_wb = args.output_dir / "LogXY_Benchmark_20261211_mr08_mr17.xlsx"
    wb_path = update_workbook(args.source_workbook, dest_wb, overall_rows, cal_eval_rows)

    native_rows = [r for r in overall_rows if r["gt_frame"] == "native"]
    for r in native_rows:
        prefix = f"{r['model']}/{r['representation']}"
        tracker.log(
            {
                f"{prefix}/AP": r["AP"],
                f"{prefix}/AP50": r["AP50"],
                f"{prefix}/AP75": r["AP75"],
                f"{prefix}/AR100": r["AR100"],
                f"{prefix}/recall": r["recall"],
                f"{prefix}/fp_per_image": r["fp_per_image"],
                f"{prefix}/empty_fp_per_image": r["empty_fp_per_image"],
                f"{prefix}/froc_iou50_at_0425": r["froc_iou50_at_0425"],
            }
        )

    ov_cols = list(native_rows[0].keys())
    tbl_ov = tracker.log_table("mr08_mr17_overall_comparison", columns=ov_cols, rows=[[r[c] for c in ov_cols] for r in overall_rows])
    # Label combining model + rep for native W&B bar charts
    bar_rows = [[f"{r['model'].replace('thermal_', '').replace('_pseudo_mask_p16c7', '')}|{r['representation'][:1]}", r["AP"], r["AP75"], r["recall"], r["fp_per_image"]] for r in native_rows]
    tbl_bar = tracker.log_table("mr08_mr17_bar_summary", columns=["model_rep", "AP", "AP75", "recall", "fp_per_image"], rows=bar_rows)
    tracker.log_native_bar("mr08_mr17_ap", tbl_bar, label="model_rep", value="AP", title="MR-08/17 Single vs Integral vs Fusion — Ranked AP")
    tracker.log_native_bar("mr08_mr17_ap75", tbl_bar, label="model_rep", value="AP75", title="MR-08/17 Single vs Integral vs Fusion — Ranked AP75")
    tracker.log_native_bar("mr08_mr17_recall", tbl_bar, label="model_rep", value="recall", title="MR-08/17 Single vs Integral vs Fusion — Locked Recall")
    tracker.log_native_bar("mr08_mr17_fp", tbl_bar, label="model_rep", value="fp_per_image", title="MR-08/17 Single vs Integral vs Fusion — Locked FP/image")

    tracker.log_table("mr08_mr17_paired_scene_deltas", columns=list(paired_scene_summary[0].keys()), rows=[[r[c] for c in paired_scene_summary[0].keys()] for r in paired_scene_summary])
    tracker.log_table("mr08_mr17_tp_recovery_vs_integral", columns=list(tp_delta_rows[0].keys()), rows=[[r[c] for c in tp_delta_rows[0].keys()] for r in tp_delta_rows])
    cal_cols = sorted({k for r in cal_eval_rows for k in r.keys()})
    tracker.log_table("mr08_mr17_scene_disjoint_calibration", columns=cal_cols, rows=[[r.get(c) for c in cal_cols] for r in cal_eval_rows])

    tracker.update_summary(
        {
            "pairs_total": len(pairs),
            "test_split_locked": True,
            "bimber_fusion_ms_per_image": fusion_overhead_ms["D_bimber_fusion"],
            "best_overall_AP": max(r["AP"] for r in native_rows if r["AP"] is not None),
            "best_overall_AP75": max(r["AP75"] for r in native_rows if r["AP75"] is not None),
        }
    )
    wandb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
    tracker.finish()

    # 10. Save local JSON & CSVs (excluding large image arrays from aggregate JSON)
    pair_manifest_clean = [
        {k: v for k, v in p.items() if k not in ("single_crop_u8", "integral_crop_u8", "gt_single", "gt_aos")}
        for p in pairs
    ]
    aggregate = {
        "phase": "MR-08 / MR-17",
        "date": "2026-12-11",
        "archive_md5s": archive_md5s,
        "checkpoints": {k: {fk: fv for fk, fv in v.items() if fk != "resolved_path"} for k, v in verified_ckpts.items()},
        "official_demo_reproduction": {"mps": repro_mps, "cpu": repro_cpu},
        "geometry_audit": geom_audit,
        "fusion_overhead_ms": fusion_overhead_ms,
        "runtime": runtime_by_model,
        "overall_comparison": overall_rows,
        "paired_scene_deltas": paired_scene_summary,
        "tp_recovery_vs_integral": tp_delta_rows,
        "per_scene_breakdown": per_scene_rows,
        "scene_disjoint_calibration": cal_eval_rows,
        "pair_manifest": pair_manifest_clean,
        "visualizations": vis_files,
        "workbook": wb_path,
        "wandb": wandb_meta,
    }
    (args.output_dir / "aggregate.json").write_text(json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for fname, rows_list in (
        ("overall_comparison.csv", overall_rows),
        ("paired_scene_deltas.csv", paired_scene_summary),
        ("tp_recovery_vs_integral.csv", tp_delta_rows),
        ("per_scene_breakdown.csv", per_scene_rows),
        ("scene_disjoint_calibration.csv", cal_eval_rows),
    ):
        cols = list(rows_list[0].keys())
        if fname == "scene_disjoint_calibration.csv":
            cols = sorted({k for r in rows_list for k in r.keys()})
        with (args.output_dir / fname).open("w", newline="", encoding="utf-8") as handle:
            w = csv.DictWriter(handle, fieldnames=cols)
            w.writeheader()
            w.writerows(rows_list)

    print(
        json.dumps(
            {
                "wandb": wandb_meta,
                "workbook": wb_path,
                "native_overall": [
                    {k: r[k] for k in ("model", "representation", "AP", "AP50", "AP75", "AR100", "recall", "precision", "fp_per_image", "empty_fp_per_image", "tp_mean_iou", "froc_iou50_at_0425")}
                    for r in native_rows
                ],
                "paired_scene_deltas": paired_scene_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
