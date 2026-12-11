#!/usr/bin/env python3
"""Phase 16C.7 (MR-02): DinoUNetInspired thermal pseudo-mask calibration-only inference HPO.

Reuses the unchanged Phase 16C.6 box-mask and thermal pseudo-mask checkpoints with zero
retraining, caches FP32 probability maps, runs a prespecified deterministic calibration-only
grid search on ForestPersonsIR calibration100 (under 0.425 and 0.30 FP/image caps), and
evaluates locked configurations once on val600 (protected test1376 strictly untouched).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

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
from forestpersons.segmentation import (
    load_coco_split,
    load_dino_unet_inspired,
    mask_probabilities_to_detections,
    verify_split_sequences,
)
from forestpersons.segmentation.proposals import (
    VALID_SCORE_AGGREGATIONS,
    _components,
    aggregate_component_confidence,
)


EXPECTED_BOX_SHA256 = "4810e3633e019fa84ba8d9c1e01309258080520439a8d1ef6374d1d3ccc92b15"
EXPECTED_PSEUDO_SHA256 = "2fede9b939e6fc2b52830b2750c18cf700e76d70061ee8a20bc2513236166161"

# Prespecified frozen search space (per MASTER_RESEARCH_ROADMAP_2026-12-10.md Section 4)
MASK_THRESHOLDS: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
MIN_AREAS: tuple[int, ...] = (8, 16, 24, 32, 48, 64)
SCORE_AGGREGATIONS: tuple[str, ...] = VALID_SCORE_AGGREGATIONS
SCORE_THRESHOLDS: tuple[float, ...] = (
    0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70,
    0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99,
)
CALIBRATION_FP_BUDGETS: tuple[float, ...] = (0.425, 0.30)
FROC_GRID_FP_RATES: tuple[float, ...] = (
    0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.425, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0,
)

# Exact Phase 16C.6 verified operating points (from docs/benchmarks/phase16c6_dino_unet_thermal_2026-12-10.json)
ORIGINAL_PHASE16C6_CONFIGS: dict[str, dict[str, Any]] = {
    "dino_unet_box_mask": {
        "mask_threshold": 0.70,
        "min_area": 8,
        "score_aggregation": "mean",
        "score_threshold": 0.05,
        "expected_val600": {
            "AP": 0.46098887287176626,
            "AP75": 0.34494154905399205,
            "recall": 0.9783333333333334,
            "fp_per_image": 1.0266666666666666,
        },
    },
    "dino_unet_pseudo_mask": {
        "mask_threshold": 0.30,
        "min_area": 8,
        "score_aggregation": "mean",
        "score_threshold": 0.60,
        "expected_val600": {
            "AP": 0.6808875026657903,
            "AP75": 0.8119481417014561,
            "recall": 0.955,
            "fp_per_image": 2.77,
        },
    },
}

HISTORICAL_EXPOSURE_CAVEAT = (
    "Both ForestPersonsIR calibration100 (seq 056_FPV_Person_summer_forest) and val600 "
    "(seqs 052/073/077) were previously observed in Phase 16C.6. Phase 16C.7 results are "
    "strictly a development calibration diagnostic; protected test1376 remains untouched and "
    "multi-sequence calibration is required before any locked test1376 or deployment claim."
)


class ThermalInferenceDataset(Dataset[dict[str, Any]]):
    """Exact Phase 16C.6 inference preprocessing: grayscale bilinear resize to 256x320 replicated to 3ch FP32."""

    def __init__(
        self,
        dataset_root: Path,
        split: str,
        image_size: tuple[int, int] = (256, 320),
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.image_size = tuple(map(int, image_size))
        data = load_coco_split(self.dataset_root, split)
        self.images = sorted(data["images"], key=lambda item: int(item["id"]))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.images[index]
        with Image.open(self.dataset_root / "images" / rec["file_name"]) as img:
            gray = img.convert("L")
            source_size = gray.size
            resized = gray.resize(
                (self.image_size[1], self.image_size[0]),
                Image.Resampling.BILINEAR,
            )
        gray_np = np.asarray(resized, dtype=np.float32) / 255.0
        rgb_np = np.stack([gray_np, gray_np, gray_np], axis=0)
        return {
            "image": torch.from_numpy(rgb_np),
            "image_id": int(rec["id"]),
            "file_name": str(rec["file_name"]),
            "source_width": int(source_size[0]),
            "source_height": int(source_size[1]),
        }


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_hash(path: Path, expected_sha256: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} checkpoint: {path}")
    actual = compute_sha256(path)
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {label} checkpoint ({path}): "
            f"expected {expected_sha256}, got {actual}"
        )
    return actual


def process_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    return int(usage if sys.platform == "darwin" else usage * 1024)


def load_eval_gt_with_sequences(
    dataset_root: Path,
    split: str,
) -> tuple[
    list[int],
    dict[int, list[EvaluationGroundTruth]],
    list[EvaluationGroundTruth],
    dict[int, str],
]:
    data = load_coco_split(dataset_root, split)
    sorted_imgs = sorted(data["images"], key=lambda r: int(r["id"]))
    ids = [int(img["id"]) for img in sorted_imgs]
    seq_by_id = {
        int(img["id"]): str(img["file_name"]).split("/")[0]
        for img in sorted_imgs
    }
    gt_map: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for ann in data["annotations"]:
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            continue
        vis = ann.get("visibility_level")
        if vis is None and isinstance(ann.get("attributes"), dict):
            vis = ann["attributes"].get("visibility")
        gt_map[int(ann["image_id"])].append(
            EvaluationGroundTruth(
                int(ann["image_id"]),
                int(ann["id"]),
                [x, y, x + w, y + h],
                int(vis) if vis is not None else None,
            )
        )
    flat = [g for iid in ids for g in gt_map[iid]]
    return ids, gt_map, flat, seq_by_id


def infer_and_cache_fp32_probs(
    model: torch.nn.Module,
    dataset: ThermalInferenceDataset,
    device: torch.device,
    cache_path: Path,
    *,
    checkpoint_sha256: str,
    batch_size: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run FP32 forward inference and persist cached 256x320 probability maps."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs_list: list[np.ndarray] = []
    image_ids: list[int] = []
    source_widths: list[int] = []
    source_heights: list[int] = []
    file_names: list[str] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elapsed = 0.0
    peak_device_bytes = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device=device, dtype=torch.float32)
            t0 = time.perf_counter()
            probs = torch.sigmoid(model(images)).squeeze(1).cpu().numpy().astype(np.float32, copy=False)
            if device.type == "mps":
                torch.mps.synchronize()
                peak_device_bytes = max(peak_device_bytes, int(torch.mps.driver_allocated_memory()))
            elif device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_device_bytes = max(peak_device_bytes, int(torch.cuda.max_memory_allocated(device)))
            elapsed += time.perf_counter() - t0
            for idx in range(probs.shape[0]):
                probs_list.append(probs[idx])
                image_ids.append(int(batch["image_id"][idx]))
                source_widths.append(int(batch["source_width"][idx]))
                source_heights.append(int(batch["source_height"][idx]))
                file_names.append(str(batch["file_name"][idx]))

    prob_stack = np.stack(probs_list, axis=0).astype(np.float32, copy=False)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        probs=prob_stack,
        image_ids=np.asarray(image_ids, dtype=np.int64),
        source_widths=np.asarray(source_widths, dtype=np.int32),
        source_heights=np.asarray(source_heights, dtype=np.int32),
        file_names=np.asarray(file_names),
        checkpoint_sha256=np.asarray(checkpoint_sha256),
    )

    items = [
        {
            "image_id": image_ids[i],
            "source_size": (source_widths[i], source_heights[i]),
            "file_name": file_names[i],
            "prob": prob_stack[i],
        }
        for i in range(len(image_ids))
    ]
    stats = {
        "split": dataset.split,
        "num_images": len(image_ids),
        "prob_shape": list(prob_stack.shape),
        "dtype": str(prob_stack.dtype),
        "forward_ms_per_image": (elapsed / max(1, len(image_ids))) * 1000.0,
        "forward_total_seconds": elapsed,
        "peak_device_memory_bytes": peak_device_bytes,
        "peak_device_memory_mib": peak_device_bytes / (1024.0 * 1024.0),
        "process_max_rss_mib": process_rss_bytes() / (1024.0 * 1024.0),
        "cache_path": str(cache_path),
        "cache_size_mib": cache_path.stat().st_size / (1024.0 * 1024.0),
    }
    return items, stats


def extract_component_records(
    prob_items: list[dict[str, Any]],
    mask_threshold: float,
) -> dict[int, list[dict[str, Any]]]:
    """Extract all 8-connected components once per mask_threshold with mean/p90/max scores."""
    records_by_img: dict[int, list[dict[str, Any]]] = {}
    for item in prob_items:
        iid = int(item["image_id"])
        prob = np.asarray(item["prob"], dtype=np.float32)
        source_width, source_height = item["source_size"]
        height, width = prob.shape
        scale_x = source_width / width
        scale_y = source_height / height
        recs: list[dict[str, Any]] = []
        for component in _components(prob >= mask_threshold):
            area = int(len(component))
            rows, cols = component[:, 0], component[:, 1]
            left, right = int(cols.min()), int(cols.max()) + 1
            top, bottom = int(rows.min()), int(rows.max()) + 1
            vals = prob[rows, cols]
            recs.append(
                {
                    "box": [
                        max(0.0, left * scale_x),
                        max(0.0, top * scale_y),
                        min(float(source_width), right * scale_x),
                        min(float(source_height), bottom * scale_y),
                    ],
                    "area": area,
                    "scores": {
                        agg: aggregate_component_confidence(vals, agg)
                        for agg in SCORE_AGGREGATIONS
                    },
                }
            )
        records_by_img[iid] = recs
    return records_by_img


def records_to_predictions(
    component_records: dict[int, list[dict[str, Any]]],
    *,
    min_area: int,
    score_aggregation: str,
) -> dict[int, list[EvaluationPrediction]]:
    by_img: dict[int, list[EvaluationPrediction]] = {}
    for iid, recs in component_records.items():
        preds = [
            EvaluationPrediction(iid, list(rec["box"]), float(rec["scores"][score_aggregation]))
            for rec in recs
            if int(rec["area"]) >= min_area
        ]
        preds.sort(key=lambda item: item.confidence, reverse=True)
        by_img[iid] = preds
    return by_img


def run_calibration_grid_search(
    arm_name: str,
    cal_probs: list[dict[str, Any]],
    cal_ids: list[int],
    cal_gt_map: dict[int, list[EvaluationGroundTruth]],
    *,
    mask_thresholds: tuple[float, ...] = MASK_THRESHOLDS,
    min_areas: tuple[int, ...] = MIN_AREAS,
    score_aggregations: tuple[str, ...] = SCORE_AGGREGATIONS,
    score_thresholds: tuple[float, ...] = SCORE_THRESHOLDS,
    fp_budgets: tuple[float, ...] = CALIBRATION_FP_BUDGETS,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Deterministic calibration-only grid search with prespecified tie-breaking.

    Selection key for each fp_budget (strictly on calibration100):
      filter cal_fp_per_image <= budget, then maximize:
      (cal_iou50_recall, -cal_fp_per_image, cal_iou75_recall, min_area, mask_threshold, score_threshold)
    """
    grid_rows: list[dict[str, Any]] = []
    best_by_budget: dict[str, dict[str, Any] | None] = {str(b): None for b in fp_budgets}
    best_key_by_budget: dict[str, tuple[float, ...]] = {}

    for mthr in mask_thresholds:
        comp_records = extract_component_records(cal_probs, float(mthr))
        for min_area in min_areas:
            for agg in score_aggregations:
                preds_by_img = records_to_predictions(
                    comp_records,
                    min_area=int(min_area),
                    score_aggregation=agg,
                )
                sweep_points: list[dict[str, Any]] = []
                for sthr in score_thresholds:
                    m50 = evaluate_custom_metrics(cal_gt_map, preds_by_img, cal_ids, float(sthr), 0.50)
                    m75 = evaluate_custom_metrics(cal_gt_map, preds_by_img, cal_ids, float(sthr), 0.75)
                    sweep_points.append(
                        {
                            "score_threshold": float(sthr),
                            "cal_recall_iou50": float(m50["overall"]["recall"]),
                            "cal_precision_iou50": float(m50["overall"]["precision"]),
                            "cal_fp_per_image": float(m50["false_positives_per_image"]),
                            "cal_tp_iou50": int(m50["overall"]["true_positives"]),
                            "cal_fp_iou50": int(m50["overall"]["false_positives"]),
                            "cal_recall_iou75": float(m75["overall"]["recall"]),
                        }
                    )

                row_entry: dict[str, Any] = {
                    "arm": arm_name,
                    "mask_threshold": float(mthr),
                    "min_area": int(min_area),
                    "score_aggregation": agg,
                    "total_cal_components": sum(len(v) for v in preds_by_img.values()),
                }

                for budget in fp_budgets:
                    b_key = str(budget)
                    eligible = [pt for pt in sweep_points if pt["cal_fp_per_image"] <= budget + 1e-12]
                    if not eligible:
                        row_entry[f"feasible_{b_key}"] = False
                        row_entry[f"best_score_thr_{b_key}"] = None
                        row_entry[f"cal_recall50_{b_key}"] = None
                        row_entry[f"cal_recall75_{b_key}"] = None
                        row_entry[f"cal_fp_{b_key}"] = None
                        continue

                    chosen = max(
                        eligible,
                        key=lambda pt: (
                            round(pt["cal_recall_iou50"], 12),
                            round(-pt["cal_fp_per_image"], 12),
                            round(pt["cal_recall_iou75"], 12),
                            pt["score_threshold"],
                        ),
                    )
                    row_entry[f"feasible_{b_key}"] = True
                    row_entry[f"best_score_thr_{b_key}"] = chosen["score_threshold"]
                    row_entry[f"cal_recall50_{b_key}"] = chosen["cal_recall_iou50"]
                    row_entry[f"cal_recall75_{b_key}"] = chosen["cal_recall_iou75"]
                    row_entry[f"cal_fp_{b_key}"] = chosen["cal_fp_per_image"]

                    global_key = (
                        round(chosen["cal_recall_iou50"], 12),
                        round(-chosen["cal_fp_per_image"], 12),
                        round(chosen["cal_recall_iou75"], 12),
                        int(min_area),
                        float(mthr),
                        float(chosen["score_threshold"]),
                    )
                    if best_by_budget[b_key] is None or global_key > best_key_by_budget[b_key]:
                        best_key_by_budget[b_key] = global_key
                        best_by_budget[b_key] = {
                            "arm": arm_name,
                            "calibration_fp_budget": float(budget),
                            "mask_threshold": float(mthr),
                            "min_area": int(min_area),
                            "score_aggregation": agg,
                            "score_threshold": float(chosen["score_threshold"]),
                            "calibration_recall_iou50": float(chosen["cal_recall_iou50"]),
                            "calibration_recall_iou75": float(chosen["cal_recall_iou75"]),
                            "calibration_precision_iou50": float(chosen["cal_precision_iou50"]),
                            "calibration_fp_per_image": float(chosen["cal_fp_per_image"]),
                            "calibration_tp_iou50": int(chosen["cal_tp_iou50"]),
                            "calibration_fp_iou50": int(chosen["cal_fp_iou50"]),
                        }
                grid_rows.append(row_entry)

    selected: dict[str, dict[str, Any]] = {}
    for budget in fp_budgets:
        b_key = str(budget)
        if best_by_budget[b_key] is None:
            raise RuntimeError(f"No feasible calibration config found for {arm_name} at FP <= {budget}")
        selected[b_key] = best_by_budget[b_key]  # type: ignore[assignment]
    return grid_rows, selected


def compute_exact_froc(
    gt_map: dict[int, list[EvaluationGroundTruth]],
    preds_by_img: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
    iou_threshold: float,
    fp_targets: tuple[float, ...] = FROC_GRID_FP_RATES,
) -> dict[str, Any]:
    """Exact descriptive FROC from full unthresholded ranked predictions (one-to-one greedy per image)."""
    total_gt = sum(len(gt_map.get(iid, [])) for iid in image_ids)
    num_images = max(1, len(image_ids))
    events: list[tuple[float, int]] = []  # (confidence, is_tp)

    for iid in image_ids:
        gts = gt_map.get(iid, [])
        preds = sorted(preds_by_img.get(iid, []), key=lambda p: p.confidence, reverse=True)
        matched: set[int] = set()
        for pred in preds:
            best_iou = 0.0
            best_idx = -1
            for gi, gt in enumerate(gts):
                if gi in matched:
                    continue
                iou = box_iou(gt.box, pred.box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_idx >= 0 and best_iou >= iou_threshold:
                matched.add(best_idx)
                events.append((float(pred.confidence), 1))
            else:
                events.append((float(pred.confidence), 0))

    events.sort(key=lambda item: item[0], reverse=True)
    # Collapse ties at identical confidence thresholds so thresholds correspond to >= score
    tp_cum = 0
    fp_cum = 0
    points: list[tuple[float, float, float]] = []  # (fp_per_img, recall, score_thr)
    idx = 0
    n = len(events)
    while idx < n:
        score = events[idx][0]
        while idx < n and events[idx][0] == score:
            if events[idx][1] == 1:
                tp_cum += 1
            else:
                fp_cum += 1
            idx += 1
        points.append((fp_cum / num_images, tp_cum / max(1, total_gt), score))

    at_budgets: dict[str, dict[str, float | None]] = {}
    for target in fp_targets:
        eligible = [pt for pt in points if pt[0] <= target + 1e-12]
        if eligible:
            best = max(eligible, key=lambda pt: (pt[1], -pt[0]))
            at_budgets[str(target)] = {
                "recall": float(best[1]),
                "achieved_fp_per_image": float(best[0]),
                "descriptive_score_threshold": float(best[2]),
            }
        else:
            at_budgets[str(target)] = {
                "recall": 0.0,
                "achieved_fp_per_image": 0.0,
                "descriptive_score_threshold": None,
            }

    return {
        "iou_threshold": float(iou_threshold),
        "total_gt": int(total_gt),
        "max_recall": float(points[-1][1]) if points else 0.0,
        "max_fp_per_image": float(points[-1][0]) if points else 0.0,
        "at_fp_budgets": at_budgets,
    }


def match_gt_details_at_threshold(
    gt_map: dict[int, list[EvaluationGroundTruth]],
    preds_by_img: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
    confidence_threshold: float,
    iou_threshold: float,
) -> dict[int, dict[str, Any]]:
    """Return per-GT-annotation match status and matched IoU at a locked score threshold."""
    details: dict[int, dict[str, Any]] = {}
    for iid in image_ids:
        gts = gt_map.get(iid, [])
        preds = [
            p
            for p in sorted(preds_by_img.get(iid, []), key=lambda x: x.confidence, reverse=True)
            if p.confidence >= confidence_threshold
        ]
        matched_gt: dict[int, float] = {}
        for pred in preds:
            best_iou = 0.0
            best_idx = -1
            for gi, gt in enumerate(gts):
                if gi in matched_gt:
                    continue
                iou = box_iou(gt.box, pred.box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_idx >= 0 and best_iou >= iou_threshold:
                matched_gt[best_idx] = float(best_iou)

        for gi, gt in enumerate(gts):
            ann_id = int(gt.annotation_id) if gt.annotation_id is not None else (iid * 10000 + gi)
            w = max(0.0, gt.box[2] - gt.box[0])
            h = max(0.0, gt.box[3] - gt.box[1])
            area = w * h
            size_bucket = "small" if area < 32.0 * 32.0 else ("medium" if area < 96.0 * 96.0 else "large")
            details[ann_id] = {
                "image_id": iid,
                "visibility": str(gt.visibility_level) if gt.visibility_level is not None else "unknown",
                "area": float(area),
                "size_bucket": size_bucket,
                "matched": gi in matched_gt,
                "matched_iou": float(matched_gt.get(gi, 0.0)),
            }
    return details


def analyze_error_and_localization_delta(
    baseline_eval: dict[str, Any],
    candidate_eval: dict[str, Any],
    gt_map: dict[int, list[EvaluationGroundTruth]],
    baseline_preds: dict[int, list[EvaluationPrediction]],
    candidate_preds: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
) -> dict[str, Any]:
    """Paired GT-level FP reduction, lost-TP breakdown, and localization shift analysis."""
    b50 = match_gt_details_at_threshold(
        gt_map, baseline_preds, image_ids, baseline_eval["score_threshold"], 0.50
    )
    c50 = match_gt_details_at_threshold(
        gt_map, candidate_preds, image_ids, candidate_eval["score_threshold"], 0.50
    )
    b75 = match_gt_details_at_threshold(
        gt_map, baseline_preds, image_ids, baseline_eval["score_threshold"], 0.75
    )
    c75 = match_gt_details_at_threshold(
        gt_map, candidate_preds, image_ids, candidate_eval["score_threshold"], 0.75
    )

    lost_50 = [gid for gid in b50 if b50[gid]["matched"] and not c50[gid]["matched"]]
    gained_50 = [gid for gid in b50 if (not b50[gid]["matched"]) and c50[gid]["matched"]]
    shared_50 = [gid for gid in b50 if b50[gid]["matched"] and c50[gid]["matched"]]

    lost_75 = [gid for gid in b75 if b75[gid]["matched"] and not c75[gid]["matched"]]
    gained_75 = [gid for gid in b75 if (not b75[gid]["matched"]) and c75[gid]["matched"]]

    lost_by_vis: dict[str, int] = defaultdict(int)
    lost_by_size: dict[str, int] = defaultdict(int)
    for gid in lost_50:
        lost_by_vis[b50[gid]["visibility"]] += 1
        lost_by_size[b50[gid]["size_bucket"]] += 1

    base_ious = [b50[gid]["matched_iou"] for gid in shared_50]
    cand_ious = [c50[gid]["matched_iou"] for gid in shared_50]
    base_mean_iou = float(np.mean(base_ious)) if base_ious else 0.0
    cand_mean_iou = float(np.mean(cand_ious)) if cand_ious else 0.0
    base_med_iou = float(np.median(base_ious)) if base_ious else 0.0
    cand_med_iou = float(np.median(cand_ious)) if cand_ious else 0.0

    base_fp = int(baseline_eval["false_positives"])
    cand_fp = int(candidate_eval["false_positives"])
    fp_red_pct = ((base_fp - cand_fp) / base_fp * 100.0) if base_fp > 0 else 0.0

    return {
        "baseline_id": baseline_eval["config_id"],
        "candidate_id": candidate_eval["config_id"],
        "arm": candidate_eval["arm"],
        "calibration_fp_budget": candidate_eval["calibration_fp_budget"],
        "baseline_fp_per_image": baseline_eval["fp_per_image"],
        "candidate_fp_per_image": candidate_eval["fp_per_image"],
        "delta_fp_per_image": candidate_eval["fp_per_image"] - baseline_eval["fp_per_image"],
        "delta_fp_count": cand_fp - base_fp,
        "fp_reduction_pct": fp_red_pct,
        "transfers_under_0425": bool(candidate_eval["fp_per_image"] <= 0.425 + 1e-12),
        "transfers_under_030": bool(candidate_eval["fp_per_image"] <= 0.30 + 1e-12),
        "delta_recall_iou50": candidate_eval["recall"] - baseline_eval["recall"],
        "delta_tp_iou50": candidate_eval["true_positives"] - baseline_eval["true_positives"],
        "lost_tp_count_iou50": len(lost_50),
        "gained_tp_count_iou50": len(gained_50),
        "lost_tp_by_visibility": dict(sorted(lost_by_vis.items())),
        "lost_tp_by_size": dict(sorted(lost_by_size.items())),
        "delta_recall_iou75": candidate_eval["locked_iou75_recall"] - baseline_eval["locked_iou75_recall"],
        "lost_tp_count_iou75": len(lost_75),
        "gained_tp_count_iou75": len(gained_75),
        "shared_tp_count_iou50": len(shared_50),
        "baseline_shared_mean_iou": base_mean_iou,
        "candidate_shared_mean_iou": cand_mean_iou,
        "delta_shared_mean_iou": cand_mean_iou - base_mean_iou,
        "baseline_shared_median_iou": base_med_iou,
        "candidate_shared_median_iou": cand_med_iou,
        "delta_AP": candidate_eval["AP"] - baseline_eval["AP"],
        "delta_AP50": candidate_eval["AP50"] - baseline_eval["AP50"],
        "delta_AP75": candidate_eval["AP75"] - baseline_eval["AP75"],
        "delta_AR100": candidate_eval["AR100"] - baseline_eval["AR100"],
    }


def evaluate_locked_config_on_val600(
    config_id: str,
    arm_name: str,
    selection_label: str,
    calibration_fp_budget: float | None,
    *,
    mask_threshold: float,
    min_area: int,
    score_aggregation: str,
    score_threshold: float,
    calibration_stats: dict[str, Any] | None,
    val_probs: list[dict[str, Any]],
    val_ids: list[int],
    val_gt_map: dict[int, list[EvaluationGroundTruth]],
    val_gt_flat: list[EvaluationGroundTruth],
    val_seq_by_id: dict[int, str],
    forward_stats: dict[str, Any],
) -> tuple[dict[str, Any], dict[int, list[EvaluationPrediction]], dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a locked post-processing & score-threshold configuration on val600."""
    # Generate unthresholded (low-threshold) predictions directly via maintained mask_probabilities_to_detections
    # and time exact post-processing latency.
    t0 = time.perf_counter()
    preds_by_img: dict[int, list[EvaluationPrediction]] = {}
    for item in val_probs:
        iid = int(item["image_id"])
        dets = mask_probabilities_to_detections(
            item["prob"],
            source_size=item["source_size"],
            mask_threshold=float(mask_threshold),
            minimum_area=int(min_area),
            score_aggregation=score_aggregation,
        )
        preds_by_img[iid] = [
            EvaluationPrediction(iid, list(d["box"]), float(d["confidence"]))
            for d in dets
        ]
    postproc_elapsed = time.perf_counter() - t0
    postproc_ms_per_image = (postproc_elapsed / max(1, len(val_probs))) * 1000.0

    # 1. Ranked AP / AR from full unthresholded (low-threshold) predictions — strictly separate from locked operating metrics
    preds_flat = [p for iid in val_ids for p in preds_by_img[iid]]
    coco_local = evaluate_coco_style(val_gt_flat, preds_flat, val_ids)
    coco_pycoco = evaluate_pycocotools(val_gt_flat, preds_flat, val_ids)

    # 2. Locked operating-point metrics at calibration-selected score_threshold
    op50 = evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, float(score_threshold), 0.50)
    op75 = evaluate_custom_metrics(val_gt_map, preds_by_img, val_ids, float(score_threshold), 0.75)
    precision = float(op50["overall"]["precision"])
    recall = float(op50["overall"]["recall"])
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    by_vis = op50.get("by_visibility", {})

    # 3. Descriptive FROC from full unthresholded ranked predictions
    froc50 = compute_exact_froc(val_gt_map, preds_by_img, val_ids, 0.50)
    froc75 = compute_exact_froc(val_gt_map, preds_by_img, val_ids, 0.75)

    # 4. Per-sequence locked breakdown (seqs 052, 073, 077)
    per_seq_rows: list[dict[str, Any]] = []
    for seq_name in sorted(set(val_seq_by_id.values())):
        seq_ids = [iid for iid in val_ids if val_seq_by_id[iid] == seq_name]
        seq_op50 = evaluate_custom_metrics(val_gt_map, preds_by_img, seq_ids, float(score_threshold), 0.50)
        seq_op75 = evaluate_custom_metrics(val_gt_map, preds_by_img, seq_ids, float(score_threshold), 0.75)
        per_seq_rows.append(
            {
                "config_id": config_id,
                "arm": arm_name,
                "sequence": seq_name,
                "num_images": len(seq_ids),
                "gt_count": int(seq_op50["overall"]["ground_truth"]),
                "recall_iou50": float(seq_op50["overall"]["recall"]),
                "recall_iou75": float(seq_op75["overall"]["recall"]),
                "precision_iou50": float(seq_op50["overall"]["precision"]),
                "fp_per_image": float(seq_op50["false_positives_per_image"]),
                "true_positives": int(seq_op50["overall"]["true_positives"]),
                "false_positives": int(seq_op50["overall"]["false_positives"]),
                "false_negatives": int(seq_op50["overall"]["false_negatives"]),
            }
        )

    ap_primary = float(coco_pycoco["AP"]) if coco_pycoco.get("available") else float(coco_local["AP"])
    ap50_primary = float(coco_pycoco["AP50"]) if coco_pycoco.get("available") else float(coco_local["AP50"])
    ap75_primary = float(coco_pycoco["AP75"]) if coco_pycoco.get("available") else float(coco_local["AP75"])
    ar100_primary = float(coco_pycoco["AR@100"]) if coco_pycoco.get("available") else float(coco_local["AR_by_max_dets"]["100"])

    summary = {
        "config_id": config_id,
        "arm": arm_name,
        "selection_label": selection_label,
        "calibration_fp_budget": calibration_fp_budget,
        "mask_threshold": float(mask_threshold),
        "min_area": int(min_area),
        "score_aggregation": score_aggregation,
        "score_threshold": float(score_threshold),
        "cal_recall_iou50": (
            float(calibration_stats["calibration_recall_iou50"]) if calibration_stats else None
        ),
        "cal_recall_iou75": (
            float(calibration_stats["calibration_recall_iou75"]) if calibration_stats else None
        ),
        "cal_fp_per_image": (
            float(calibration_stats["calibration_fp_per_image"]) if calibration_stats else None
        ),
        "unthresholded_val_predictions": len(preds_flat),
        "locked_val_predictions": int(op50["predictions"]),
        "AP": ap_primary,
        "AP50": ap50_primary,
        "AP75": ap75_primary,
        "AR100": ar100_primary,
        "AP_local": float(coco_local["AP"]),
        "AP75_local": float(coco_local["AP75"]),
        "AP_small": float(coco_pycoco["AP_small"]) if coco_pycoco.get("available") else None,
        "AP_medium": float(coco_pycoco["AP_medium"]) if coco_pycoco.get("available") else None,
        "AP_large": float(coco_pycoco["AP_large"]) if coco_pycoco.get("available") else None,
        "recall": recall,
        "precision": precision,
        "F1": f1,
        "R20": float(by_vis.get("20", {}).get("recall", 0.0)),
        "R40": float(by_vis.get("40", {}).get("recall", 0.0)),
        "R70": float(by_vis.get("70", {}).get("recall", 0.0)),
        "R100": float(by_vis.get("100", {}).get("recall", 0.0)),
        "fp_per_image": float(op50["false_positives_per_image"]),
        "true_positives": int(op50["overall"]["true_positives"]),
        "false_positives": int(op50["overall"]["false_positives"]),
        "false_negatives": int(op50["overall"]["false_negatives"]),
        "locked_iou75_recall": float(op75["overall"]["recall"]),
        "locked_iou75_tp": int(op75["overall"]["true_positives"]),
        "froc_iou50_at_0425": float(froc50["at_fp_budgets"]["0.425"]["recall"]),
        "froc_iou75_at_0425": float(froc75["at_fp_budgets"]["0.425"]["recall"]),
        "froc_iou50_at_030": float(froc50["at_fp_budgets"]["0.3"]["recall"]),
        "froc_iou75_at_030": float(froc75["at_fp_budgets"]["0.3"]["recall"]),
        "froc_iou50_thr_at_0425": froc50["at_fp_budgets"]["0.425"]["descriptive_score_threshold"],
        "froc_iou75_thr_at_0425": froc75["at_fp_budgets"]["0.425"]["descriptive_score_threshold"],
        "forward_ms_per_image": float(forward_stats["forward_ms_per_image"]),
        "postproc_ms_per_image": float(postproc_ms_per_image),
        "total_ms_per_image": float(forward_stats["forward_ms_per_image"]) + float(postproc_ms_per_image),
        "peak_device_memory_mib": float(forward_stats["peak_device_memory_mib"]),
        "process_max_rss_mib": float(process_rss_bytes() / (1024.0 * 1024.0)),
    }
    froc_bundle = {"iou50": froc50, "iou75": froc75}
    return summary, preds_by_img, froc_bundle, per_seq_rows


def make_charts(
    summaries: list[dict[str, Any]],
    froc_by_config: dict[str, dict[str, Any]],
    out_dir: Path,
) -> list[str]:
    labels = [s["config_id"].replace("_", "\n") for s in summaries]
    x = np.arange(len(summaries))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    axes[0].bar(x - w / 2, [s["AP"] for s in summaries], width=w, label="AP", color="#0F766E")
    axes[0].bar(x + w / 2, [s["AP75"] for s in summaries], width=w, label="AP75", color="#2563EB")
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].set_ylim(0, 0.95)
    axes[0].set_title("Ranked Detection Quality (Unthresholded, IR val600)")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - w / 2, [s["recall"] for s in summaries], width=w, label="Locked IoU50 Recall", color="#7C3AED")
    axes[1].bar(x + w / 2, [s["locked_iou75_recall"] for s in summaries], width=w, label="Locked IoU75 Recall", color="#D97706")
    axes[1].set_xticks(x, labels, fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Locked Operating Recall (IR val600)")
    axes[1].legend(fontsize=8)

    colors = ["#DC2626" if s["fp_per_image"] > 0.425 else "#059669" for s in summaries]
    axes[2].bar(x, [s["fp_per_image"] for s in summaries], width=0.5, color=colors)
    axes[2].axhline(0.425, color="#DC2626", ls="--", lw=1.2, label="0.425 budget")
    axes[2].axhline(0.30, color="#2563EB", ls=":", lw=1.2, label="0.30 conservative")
    axes[2].set_xticks(x, labels, fontsize=8)
    axes[2].set_title("Transferred Locked FP / image (IR val600)")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    p1 = out_dir / "phase16c7_calibration_comparison.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # Descriptive FROC curves (IoU50 and IoU75)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    palette = ["#7C3AED", "#0F766E", "#2563EB", "#9CA3AF", "#D97706", "#059669"]
    for idx, s in enumerate(summaries):
        cid = s["config_id"]
        color = palette[idx % len(palette)]
        for ax, key, title in (
            (axes[0], "iou50", "Descriptive FROC — IoU ≥ 0.50 (val600)"),
            (axes[1], "iou75", "Descriptive FROC — IoU ≥ 0.75 (val600)"),
        ):
            bud = froc_by_config[cid][key]["at_fp_budgets"]
            xs = [float(fp) for fp in FROC_GRID_FP_RATES]
            ys = [float(bud[str(fp)]["recall"]) for fp in FROC_GRID_FP_RATES]
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.6, label=cid, color=color)
            ax.axvline(0.425, color="#DC2626", ls="--", lw=0.9)
            ax.axvline(0.30, color="#2563EB", ls=":", lw=0.9)
            ax.set_xlabel("False Positives / Image")
            ax.set_ylabel("Recall")
            ax.set_xlim(0.0, 2.0)
            ax.set_ylim(0.0, 1.02)
            ax.set_title(title)
            ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    p2 = out_dir / "phase16c7_froc_curves.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    return [str(p1), str(p2)]


def update_cumulative_workbook(
    source_workbook: Path | None,
    dest_workbook: Path,
    summaries: list[dict[str, Any]],
    deltas: list[dict[str, Any]],
) -> str | None:
    if source_workbook is None or not source_workbook.is_file():
        return None
    import openpyxl

    wb = openpyxl.load_workbook(source_workbook)
    sheet_name = "Phase16C7 DinoUNetCal"
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]
    ws = wb.create_sheet(title=sheet_name)
    cols = [
        "config_id", "arm", "selection_label", "calibration_fp_budget",
        "mask_threshold", "min_area", "score_aggregation", "score_threshold",
        "cal_recall_iou50", "cal_fp_per_image",
        "AP", "AP50", "AP75", "AR100",
        "recall", "locked_iou75_recall", "precision", "F1",
        "R20", "R40", "R70", "R100",
        "fp_per_image", "true_positives", "false_positives", "false_negatives",
        "froc_iou50_at_0425", "froc_iou75_at_0425",
        "forward_ms_per_image", "postproc_ms_per_image", "total_ms_per_image",
        "peak_device_memory_mib",
    ]
    ws.append(cols)
    for row in summaries:
        ws.append([row.get(c) for c in cols])

    ws.append([])
    ws.append(["Paired Error & Localization Delta vs Original Phase 16C.6 Baseline"])
    dcols = [
        "candidate_id", "baseline_id", "calibration_fp_budget",
        "baseline_fp_per_image", "candidate_fp_per_image", "delta_fp_per_image",
        "fp_reduction_pct", "transfers_under_0425", "transfers_under_030",
        "delta_recall_iou50", "lost_tp_count_iou50", "gained_tp_count_iou50",
        "delta_recall_iou75", "lost_tp_count_iou75", "gained_tp_count_iou75",
        "baseline_shared_mean_iou", "candidate_shared_mean_iou", "delta_shared_mean_iou",
        "delta_AP", "delta_AP75",
    ]
    ws.append(dcols)
    for d in deltas:
        ws.append([d.get(c) for c in dcols])

    dest_workbook.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dest_workbook)
    return str(dest_workbook)


def main() -> None:
    default_paths = ProjectPaths.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=default_paths.data / "forestpersons_ir/pilot_400_100_600_20261110",
    )
    parser.add_argument(
        "--pseudo-checkpoint",
        type=Path,
        default=default_paths.outputs / "phase16c6_dino_unet_thermal/dino_unet_pseudo_mask/dino_unet_trainable.pt",
    )
    parser.add_argument(
        "--box-checkpoint",
        type=Path,
        default=default_paths.outputs / "phase16c6_dino_unet_thermal/dino_unet_box_mask/dino_unet_trainable.pt",
    )
    parser.add_argument("--expected-pseudo-sha256", default=EXPECTED_PSEUDO_SHA256)
    parser.add_argument("--expected-box-sha256", default=EXPECTED_BOX_SHA256)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_paths.outputs / "phase16c7_dino_unet_calibration",
    )
    parser.add_argument(
        "--source-workbook",
        type=Path,
        default=default_paths.outputs / "phase16c6_dino_unet_thermal/LogXY_Benchmark_20261210_phase16c6.xlsx",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require pretrained DINOv3 weights to exist in the local Hugging Face cache",
    )
    add_wandb_arguments(parser)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output_dir}")

    # 1. Verify split isolation (protected test1376 is NOT loaded or touched) and checkpoint hashes
    split_sequences = verify_split_sequences(args.dataset_root, ("calibration", "val"))
    pseudo_sha = verify_checkpoint_hash(args.pseudo_checkpoint, args.expected_pseudo_sha256, "thermal_pseudo_mask")
    box_sha = verify_checkpoint_hash(args.box_checkpoint, args.expected_box_sha256, "box_mask")
    device = select_device(args.device)

    frozen_protocol = {
        "phase": "16C.7",
        "roadmap_id": "MR-02",
        "date": "2026-12-11",
        "dataset": "ForestPersonsIR pilot calibration100 -> val600 (protected test1376 untouched)",
        "split_sequences": split_sequences,
        "historical_exposure_caveat": HISTORICAL_EXPOSURE_CAVEAT,
        "zero_retraining": True,
        "checkpoints": {
            "dino_unet_pseudo_mask": {"path": str(args.pseudo_checkpoint), "sha256": pseudo_sha},
            "dino_unet_box_mask": {"path": str(args.box_checkpoint), "sha256": box_sha},
        },
        "search_space": {
            "mask_thresholds": list(MASK_THRESHOLDS),
            "min_areas": list(MIN_AREAS),
            "score_aggregations": list(SCORE_AGGREGATIONS),
            "score_thresholds": list(SCORE_THRESHOLDS),
            "calibration_fp_budgets": list(CALIBRATION_FP_BUDGETS),
            "configs_per_arm": len(MASK_THRESHOLDS) * len(MIN_AREAS) * len(SCORE_AGGREGATIONS),
            "operating_points_per_arm": (
                len(MASK_THRESHOLDS) * len(MIN_AREAS) * len(SCORE_AGGREGATIONS) * len(SCORE_THRESHOLDS)
            ),
        },
        "selection_rule": (
            "Strictly on calibration100 (seq 056) before inspecting val600: filter to operating points "
            "with cal_fp_per_image <= budget, then maximize (cal_iou50_recall, -cal_fp_per_image, "
            "cal_iou75_recall, min_area, mask_threshold, score_threshold)."
        ),
        "ranked_ap_protocol": (
            "COCO AP/AP50/AP75/AR@100 computed from full unthresholded (all retained components, "
            "no operating score filter) predictions, kept strictly separate from locked operating-point metrics."
        ),
        "original_phase16c6_baselines": ORIGINAL_PHASE16C6_CONFIGS,
        "device": str(device),
    }

    # 2. Mandatory online W&B initialization BEFORE any inference or evaluation
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode,
            project=tracking.project,
            entity=tracking.entity,
            run_name=tracking.run_name or "phase16c7_dino_unet_calibration_hpo",
            group=tracking.group or "phase16c7_dino_unet_calibration",
            tags=(*tracking.tags, "phase16c7", "mr-02", "dino-unet", "calibration", "hpo", "thermal"),
            directory=tracking.directory,
            local_root=tracking.local_root,
            phase="phase16c7_dino_unet_calibration",
        ),
        config=frozen_protocol,
        job_type="eval",
    )

    args.output_dir.mkdir(parents=True)
    # Persist frozen protocol BEFORE inspecting val600
    (args.output_dir / "frozen_protocol.json").write_text(
        json.dumps(frozen_protocol, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("Verified checkpoint SHA-256 hashes and froze Phase 16C.7 protocol.", flush=True)

    # 3. Cache FP32 probability maps for both unchanged checkpoints
    cal_ds = ThermalInferenceDataset(args.dataset_root, "calibration")
    val_ds = ThermalInferenceDataset(args.dataset_root, "val")
    cal_ids, cal_gt_map, _, _ = load_eval_gt_with_sequences(args.dataset_root, "calibration")
    val_ids, val_gt_map, val_gt_flat, val_seq_by_id = load_eval_gt_with_sequences(args.dataset_root, "val")

    model = load_dino_unet_inspired(local_files_only=args.local_files_only)
    model.to(device)

    prob_cache_dir = args.output_dir / "prob_cache"
    cached_probs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    forward_stats_by_arm: dict[str, dict[str, Any]] = {}

    for arm_name, ckpt_path, ckpt_sha in (
        ("dino_unet_pseudo_mask", args.pseudo_checkpoint, pseudo_sha),
        ("dino_unet_box_mask", args.box_checkpoint, box_sha),
    ):
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        trainable_state = payload["trainable_state"] if "trainable_state" in payload else payload
        model.load_trainable_state_dict(trainable_state)
        model.to(device)
        print(f"Extracting & caching FP32 probability maps for {arm_name}...", flush=True)
        cal_probs, cal_fstats = infer_and_cache_fp32_probs(
            model,
            cal_ds,
            device,
            prob_cache_dir / f"{arm_name}_calibration100_fp32.npz",
            checkpoint_sha256=ckpt_sha,
            batch_size=args.batch_size,
        )
        val_probs, val_fstats = infer_and_cache_fp32_probs(
            model,
            val_ds,
            device,
            prob_cache_dir / f"{arm_name}_val600_fp32.npz",
            checkpoint_sha256=ckpt_sha,
            batch_size=args.batch_size,
        )
        cached_probs[arm_name] = {"calibration": cal_probs, "val": val_probs}
        forward_stats_by_arm[arm_name] = {"calibration": cal_fstats, "val": val_fstats}
        print(
            f"  [{arm_name}] val600 forward={val_fstats['forward_ms_per_image']:.2f} ms/img, "
            f"peak_dev={val_fstats['peak_device_memory_mib']:.1f} MiB, "
            f"cache={val_fstats['cache_size_mib']:.1f} MiB",
            flush=True,
        )

    # 4. Deterministic calibration-only grid search STRICTLY on calibration100 (before val600 eval)
    all_grid_rows: list[dict[str, Any]] = []
    locked_selections: dict[str, dict[str, dict[str, Any]]] = {}
    for arm_name in ("dino_unet_pseudo_mask", "dino_unet_box_mask"):
        print(f"Running deterministic calibration100 grid search for {arm_name} (108 configs x 22 score thrs)...", flush=True)
        grid_rows, selected = run_calibration_grid_search(
            arm_name,
            cached_probs[arm_name]["calibration"],
            cal_ids,
            cal_gt_map,
        )
        all_grid_rows.extend(grid_rows)
        locked_selections[arm_name] = selected
        for b_key, sel in selected.items():
            print(
                f"  [{arm_name} | cal<= {b_key}] mask_thr={sel['mask_threshold']:.2f}, "
                f"min_area={sel['min_area']}, agg={sel['score_aggregation']}, "
                f"score_thr={sel['score_threshold']:.2f} -> "
                f"cal_R50={sel['calibration_recall_iou50']:.4f}, "
                f"cal_R75={sel['calibration_recall_iou75']:.4f}, "
                f"cal_FP={sel['calibration_fp_per_image']:.4f}",
                flush=True,
            )

    # Save calibration grid CSV and locked selections BEFORE touching val600
    with (args.output_dir / "calibration_grid.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_grid_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_grid_rows)
    (args.output_dir / "locked_calibration_selections.json").write_text(
        json.dumps(locked_selections, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # 5. Evaluate original Phase 16C.6 baselines (verifying reproduction) + locked HPO configs on val600
    eval_specs: list[dict[str, Any]] = []
    for arm_name, short in (("dino_unet_pseudo_mask", "pseudo"), ("dino_unet_box_mask", "box")):
        orig = ORIGINAL_PHASE16C6_CONFIGS[arm_name]
        # Also measure exact cal100 stats of original baseline for transparency
        orig_cal_preds = records_to_predictions(
            extract_component_records(cached_probs[arm_name]["calibration"], orig["mask_threshold"]),
            min_area=orig["min_area"],
            score_aggregation=orig["score_aggregation"],
        )
        orig_cal_m50 = evaluate_custom_metrics(cal_gt_map, orig_cal_preds, cal_ids, orig["score_threshold"], 0.50)
        orig_cal_m75 = evaluate_custom_metrics(cal_gt_map, orig_cal_preds, cal_ids, orig["score_threshold"], 0.75)
        eval_specs.append(
            {
                "config_id": f"{short}_orig_p16c6",
                "arm": arm_name,
                "selection_label": "phase16c6_original",
                "calibration_fp_budget": 0.425,
                "mask_threshold": orig["mask_threshold"],
                "min_area": orig["min_area"],
                "score_aggregation": orig["score_aggregation"],
                "score_threshold": orig["score_threshold"],
                "calibration_stats": {
                    "calibration_recall_iou50": float(orig_cal_m50["overall"]["recall"]),
                    "calibration_recall_iou75": float(orig_cal_m75["overall"]["recall"]),
                    "calibration_fp_per_image": float(orig_cal_m50["false_positives_per_image"]),
                },
            }
        )
        for budget, tag in ((0.425, "cal_0425"), (0.30, "cal_030")):
            sel = locked_selections[arm_name][str(budget)]
            eval_specs.append(
                {
                    "config_id": f"{short}_{tag}",
                    "arm": arm_name,
                    "selection_label": f"cal_hpo_fp_{budget}",
                    "calibration_fp_budget": float(budget),
                    "mask_threshold": sel["mask_threshold"],
                    "min_area": sel["min_area"],
                    "score_aggregation": sel["score_aggregation"],
                    "score_threshold": sel["score_threshold"],
                    "calibration_stats": sel,
                }
            )

    summaries: list[dict[str, Any]] = []
    preds_by_config: dict[str, dict[int, list[EvaluationPrediction]]] = {}
    froc_by_config: dict[str, dict[str, Any]] = {}
    all_per_seq_rows: list[dict[str, Any]] = []

    print("Evaluating locked configurations once on val600...", flush=True)
    for spec in eval_specs:
        arm_name = spec["arm"]
        summary, preds_by_img, froc_bundle, per_seq_rows = evaluate_locked_config_on_val600(
            spec["config_id"],
            arm_name,
            spec["selection_label"],
            spec["calibration_fp_budget"],
            mask_threshold=spec["mask_threshold"],
            min_area=spec["min_area"],
            score_aggregation=spec["score_aggregation"],
            score_threshold=spec["score_threshold"],
            calibration_stats=spec["calibration_stats"],
            val_probs=cached_probs[arm_name]["val"],
            val_ids=val_ids,
            val_gt_map=val_gt_map,
            val_gt_flat=val_gt_flat,
            val_seq_by_id=val_seq_by_id,
            forward_stats=forward_stats_by_arm[arm_name]["val"],
        )
        summaries.append(summary)
        preds_by_config[spec["config_id"]] = preds_by_img
        froc_by_config[spec["config_id"]] = froc_bundle
        all_per_seq_rows.extend(per_seq_rows)

        # Save local unthresholded val600 predictions (never uploaded to W&B or Git)
        pred_dir = args.output_dir / "val600_predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        flat_preds = [p for iid in val_ids for p in preds_by_img[iid]]
        (pred_dir / f"{spec['config_id']}_val600_predictions.json").write_text(
            json.dumps(predictions_to_coco_results(flat_preds), indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"  [{spec['config_id']}] AP={summary['AP']:.4f} AP75={summary['AP75']:.4f} "
            f"AR100={summary['AR100']:.4f} | Locked R50={summary['recall']:.4f} "
            f"R75={summary['locked_iou75_recall']:.4f} P={summary['precision']:.4f} "
            f"FP/img={summary['fp_per_image']:.4f} | FROC75@0.425={summary['froc_iou75_at_0425']:.4f}",
            flush=True,
        )

    # 6. Verify exact reproduction of Phase 16C.6 original metrics
    reproduction_checks: dict[str, dict[str, Any]] = {}
    for arm_name, short in (("dino_unet_pseudo_mask", "pseudo"), ("dino_unet_box_mask", "box")):
        s = next(row for row in summaries if row["config_id"] == f"{short}_orig_p16c6")
        exp = ORIGINAL_PHASE16C6_CONFIGS[arm_name]["expected_val600"]
        diffs = {
            "AP_abs_diff": abs(s["AP_local"] - exp["AP"]),
            "AP75_abs_diff": abs(s["AP75_local"] - exp["AP75"]),
            "recall_abs_diff": abs(s["recall"] - exp["recall"]),
            "fp_per_image_abs_diff": abs(s["fp_per_image"] - exp["fp_per_image"]),
        }
        reproduced = all(v < 1e-4 for v in diffs.values())
        reproduction_checks[arm_name] = {"reproduced_within_1e4": reproduced, **diffs}
        print(f"  Reproduction check [{arm_name}]: {reproduction_checks[arm_name]}", flush=True)

    # 7. Paired error, lost-TP, and localization-shift analysis vs original Phase 16C.6 baselines
    delta_analyses: list[dict[str, Any]] = []
    for short in ("pseudo", "box"):
        base_summary = next(row for row in summaries if row["config_id"] == f"{short}_orig_p16c6")
        for tag in ("cal_0425", "cal_030"):
            cand_summary = next(row for row in summaries if row["config_id"] == f"{short}_{tag}")
            delta = analyze_error_and_localization_delta(
                base_summary,
                cand_summary,
                val_gt_map,
                preds_by_config[base_summary["config_id"]],
                preds_by_config[cand_summary["config_id"]],
                val_ids,
            )
            delta_analyses.append(delta)

    # 8. Charts + Cumulative Workbook + Online W&B tables & native charts
    charts = make_charts(summaries, froc_by_config, args.output_dir)
    dest_wb = args.output_dir / "LogXY_Benchmark_20261211_phase16c7.xlsx"
    workbook_path = update_cumulative_workbook(args.source_workbook, dest_wb, summaries, delta_analyses)

    # Log to online W&B (aggregate metrics, tables & native charts ONLY; zero images/datasets/weights)
    for s in summaries:
        tracker.log(
            {
                f"val600/{s['config_id']}/AP": s["AP"],
                f"val600/{s['config_id']}/AP50": s["AP50"],
                f"val600/{s['config_id']}/AP75": s["AP75"],
                f"val600/{s['config_id']}/AR100": s["AR100"],
                f"val600/{s['config_id']}/recall": s["recall"],
                f"val600/{s['config_id']}/locked_iou75_recall": s["locked_iou75_recall"],
                f"val600/{s['config_id']}/precision": s["precision"],
                f"val600/{s['config_id']}/F1": s["F1"],
                f"val600/{s['config_id']}/R20": s["R20"],
                f"val600/{s['config_id']}/R40": s["R40"],
                f"val600/{s['config_id']}/fp_per_image": s["fp_per_image"],
                f"val600/{s['config_id']}/froc_iou50_at_0425": s["froc_iou50_at_0425"],
                f"val600/{s['config_id']}/froc_iou75_at_0425": s["froc_iou75_at_0425"],
                f"val600/{s['config_id']}/total_ms_per_image": s["total_ms_per_image"],
            }
        )

    sum_cols = [
        "config_id", "arm", "selection_label", "calibration_fp_budget",
        "mask_threshold", "min_area", "score_aggregation", "score_threshold",
        "cal_recall_iou50", "cal_fp_per_image",
        "AP", "AP50", "AP75", "AR100",
        "recall", "locked_iou75_recall", "precision", "F1", "R20", "R40",
        "fp_per_image", "froc_iou50_at_0425", "froc_iou75_at_0425",
        "forward_ms_per_image", "postproc_ms_per_image", "total_ms_per_image",
        "peak_device_memory_mib",
    ]
    tbl_val = tracker.log_table(
        "phase16c7_val600_locked_comparison",
        columns=sum_cols,
        rows=[[s[c] for c in sum_cols] for s in summaries],
    )
    tracker.log_native_bar("phase16c7_ap", tbl_val, label="config_id", value="AP", title="Phase 16C.7 Dino U-Net IR val600 Ranked AP")
    tracker.log_native_bar("phase16c7_ap75", tbl_val, label="config_id", value="AP75", title="Phase 16C.7 Dino U-Net IR val600 Ranked AP75")
    tracker.log_native_bar("phase16c7_recall", tbl_val, label="config_id", value="recall", title="Phase 16C.7 Dino U-Net IR val600 Locked Recall")
    tracker.log_native_bar("phase16c7_fp_per_image", tbl_val, label="config_id", value="fp_per_image", title="Phase 16C.7 Dino U-Net IR val600 Transferred FP/image")
    tracker.log_native_bar("phase16c7_froc_iou75_0425", tbl_val, label="config_id", value="froc_iou75_at_0425", title="Phase 16C.7 Descriptive FROC IoU75 @ 0.425 FP/img")

    grid_cols = list(all_grid_rows[0].keys())
    tracker.log_table(
        "phase16c7_calibration100_grid",
        columns=grid_cols,
        rows=[[r[c] for c in grid_cols] for r in all_grid_rows],
    )
    delta_cols = [
        "candidate_id", "baseline_id", "calibration_fp_budget",
        "baseline_fp_per_image", "candidate_fp_per_image", "delta_fp_per_image",
        "fp_reduction_pct", "transfers_under_0425", "transfers_under_030",
        "delta_recall_iou50", "lost_tp_count_iou50", "gained_tp_count_iou50",
        "delta_recall_iou75", "lost_tp_count_iou75", "gained_tp_count_iou75",
        "baseline_shared_mean_iou", "candidate_shared_mean_iou", "delta_shared_mean_iou",
        "delta_AP", "delta_AP75",
    ]
    tracker.log_table(
        "phase16c7_fp_tp_localization_analysis",
        columns=delta_cols,
        rows=[[d[c] for c in delta_cols] for d in delta_analyses],
    )
    seq_cols = list(all_per_seq_rows[0].keys())
    tracker.log_table(
        "phase16c7_per_sequence_transfer",
        columns=seq_cols,
        rows=[[r[c] for c in seq_cols] for r in all_per_seq_rows],
    )

    froc_rows: list[list[Any]] = []
    for s in summaries:
        cid = s["config_id"]
        for fp_rate in FROC_GRID_FP_RATES:
            froc_rows.append(
                [
                    cid,
                    float(fp_rate),
                    float(froc_by_config[cid]["iou50"]["at_fp_budgets"][str(fp_rate)]["recall"]),
                    float(froc_by_config[cid]["iou75"]["at_fp_budgets"][str(fp_rate)]["recall"]),
                ]
            )
    tracker.log_table(
        "phase16c7_froc_curves",
        columns=["config_id", "fp_per_image_budget", "froc_iou50_recall", "froc_iou75_recall"],
        rows=froc_rows,
    )

    pseudo_0425 = next(r for r in summaries if r["config_id"] == "pseudo_cal_0425")
    pseudo_030 = next(r for r in summaries if r["config_id"] == "pseudo_cal_030")
    tracker.update_summary(
        {
            "pseudo_checkpoint_sha256": pseudo_sha,
            "box_checkpoint_sha256": box_sha,
            "pseudo_cal_0425_val_fp_per_image": pseudo_0425["fp_per_image"],
            "pseudo_cal_0425_val_recall": pseudo_0425["recall"],
            "pseudo_cal_0425_val_AP75": pseudo_0425["AP75"],
            "pseudo_cal_030_val_fp_per_image": pseudo_030["fp_per_image"],
            "pseudo_cal_030_val_recall": pseudo_030["recall"],
            "pseudo_cal_030_val_AP75": pseudo_030["AP75"],
            "pseudo_0425_transfers_under_budget": bool(pseudo_0425["fp_per_image"] <= 0.425),
            "pseudo_030_transfers_under_0425": bool(pseudo_030["fp_per_image"] <= 0.425),
            "reproduction_verified": all(v["reproduced_within_1e4"] for v in reproduction_checks.values()),
        }
    )
    wandb_meta = {"run_id": tracker.run_id, "run_url": tracker.run_url}
    tracker.finish()

    # 9. Export aggregate JSON and CSVs locally
    aggregate = {
        "phase": "16C.7",
        "roadmap_id": "MR-02",
        "date": "2026-12-11",
        "frozen_protocol": frozen_protocol,
        "forward_stats": forward_stats_by_arm,
        "reproduction_checks": reproduction_checks,
        "locked_calibration_selections": locked_selections,
        "val600_summaries": summaries,
        "error_and_localization_deltas": delta_analyses,
        "per_sequence_transfer": all_per_seq_rows,
        "froc_curves": froc_by_config,
        "charts": charts,
        "workbook": workbook_path,
        "wandb": wandb_meta,
    }
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    with (args.output_dir / "per_sequence_transfer.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_per_seq_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_per_seq_rows)

    print(
        json.dumps(
            {
                "wandb": wandb_meta,
                "reproduction_checks": reproduction_checks,
                "workbook": workbook_path,
                "summaries": [
                    {
                        k: s[k]
                        for k in (
                            "config_id",
                            "mask_threshold",
                            "min_area",
                            "score_aggregation",
                            "score_threshold",
                            "cal_fp_per_image",
                            "AP",
                            "AP50",
                            "AP75",
                            "AR100",
                            "recall",
                            "locked_iou75_recall",
                            "R20",
                            "R40",
                            "precision",
                            "fp_per_image",
                            "froc_iou75_at_0425",
                            "total_ms_per_image",
                        )
                    }
                    for s in summaries
                ],
                "deltas": delta_analyses,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
