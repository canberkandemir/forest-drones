#!/usr/bin/env python3
"""Bounded thermal-only 2x2 tiled-inference pilot for RGBTDronePerson.

The detector weights are unchanged.  Tiles are resized before DINOv3 feature
extraction, so this experiment adds genuine input sampling density rather than
interpolating a stride-16 feature map.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forestpersons.detection import box_iou  # noqa: E402
from forestpersons.dinov3_detector import (  # noqa: E402
    DINOv3FCOSHead,
    DINOv3MVRFCOSHead,
    extract_mvr_and_final_patch_features,
    load_dinov3,
)
from forestpersons.evaluation import (  # noqa: E402
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from forestpersons.mvr_postprocessing import decode_raw_candidate_arrays  # noqa: E402
from forestpersons.mvr_tiling import grid_tiles, suppress_duplicates  # noqa: E402
from forestpersons.tiny_object_tiling import (  # noqa: E402
    effective_tile_scale,
    map_candidate_arrays,
    object_size_bin,
    select_scored_candidates,
)
from scripts.run_rgbtdroneperson_fusion_pilot import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    _filter_ignore,
    _ground_truth,
    _group,
    _info_from_dict,
    _load_cache,
    _records_for_role,
)


DEFAULT_PREPARED = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "full_mvr_fusion_pilot_20261104/prepared"
)
DEFAULT_TRAINING = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "full_mvr_fusion_pilot_20261104/training"
)
DEFAULT_BASELINE_EVAL = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "full_mvr_fusion_pilot_20261104/evaluation"
)
DEFAULT_OUTPUT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "thermal_tiny_object_tiling_pilot_20261104"
)


def _load_models(
    manifest: dict[str, Any], training_dir: Path, device: torch.device
) -> tuple[Any, torch.nn.Module, torch.nn.Module, DINOv3FCOSHead]:
    processor, backbone = load_dinov3(device)
    mvr_payload = torch.load(manifest["mvr_checkpoint"], map_location="cpu", weights_only=False)
    full = DINOv3MVRFCOSHead()
    full.load_state_dict(mvr_payload["model_state"], strict=True)
    readout = full.readout.to(device).eval()
    thermal_payload = torch.load(
        training_dir / "thermal" / "fcos_head.pt", map_location="cpu", weights_only=False
    )
    head = DINOv3FCOSHead().to(device).eval()
    head.load_state_dict(thermal_payload["head_state_dict"], strict=True)
    for module in (backbone, readout, head):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return processor, backbone, readout, head


def _best_iou(box: list[float], proposals: list[dict[str, Any]]) -> float:
    return max((box_iou(box, row["box"]) for row in proposals), default=0.0)


def _full_pre_nms(
    record: dict[str, Any], head: DINOv3FCOSHead, device: torch.device,
    candidate_floor: float, topk: int,
) -> list[dict[str, Any]]:
    features, info = _load_cache(record, "thermal", device)
    with torch.inference_mode():
        raw = decode_raw_candidate_arrays(*head(features), info)
    boxes, scores = select_scored_candidates(raw, score_floor=candidate_floor, topk=topk)
    return [
        {"box": box.tolist(), "confidence": float(score)}
        for box, score in zip(boxes, scores)
    ]


def _tiled_image(
    record: dict[str, Any], processor: Any, backbone: torch.nn.Module,
    readout: torch.nn.Module, head: DINOv3FCOSHead, device: torch.device,
    short_side: int, overlap: float, candidate_floor: float, topk: int,
    max_detections: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    with Image.open(record["thermal_path"]) as opened:
        image = opened.convert("L").convert("RGB")
    tiles = grid_tiles(image.width, image.height, 2, overlap_fraction=overlap)
    pre_nms: list[dict[str, Any]] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for tile in tiles:
            crop = image.crop((tile.x0, tile.y0, tile.x1, tile.y1))
            intermediate, final, info = extract_mvr_and_final_patch_features(
                crop, processor, backbone, device, short_side, (3, 6, 9)
            )
            features = readout(torch.cat((intermediate, final.unsqueeze(0)), dim=0))
            raw = decode_raw_candidate_arrays(*head(features), info)
            boxes, scores = select_scored_candidates(
                raw, score_floor=candidate_floor, topk=topk
            )
            pre_nms.extend(
                map_candidate_arrays(boxes, scores, tile, image.width, image.height)
            )
    final_rows, removed = suppress_duplicates(
        pre_nms, nms_iou=0.5, max_detections=max_detections
    )
    if device.type == "mps":
        torch.mps.synchronize()
    return final_rows, pre_nms, {
        "seconds": time.perf_counter() - started,
        "tiles": float(len(tiles)),
        "pre_nms": float(len(pre_nms)),
        "post_nms": float(len(final_rows)),
        "nms_removed": float(removed),
        "minimum_tile_scale": min(effective_tile_scale(tile, short_side) for tile in tiles),
    }


def _load_baseline_predictions(path: Path) -> list[EvaluationPrediction]:
    rows = json.loads(path.read_text())
    return [
        EvaluationPrediction(
            image_id=int(row["image_id"]),
            box=[float(value) for value in row["bbox_xyxy"]],
            confidence=float(row["score"]),
        )
        for row in rows
    ]


def _greedy_matches(
    records: list[dict[str, Any]], predictions: list[EvaluationPrediction], threshold: float
) -> set[int]:
    by_prediction = _group([row for row in predictions if row.confidence >= threshold])
    matched: set[int] = set()
    for record in records:
        gt = record["human_boxes"]
        used: set[int] = set()
        for prediction in sorted(
            by_prediction.get(record["image_id"], []),
            key=lambda row: row.confidence, reverse=True,
        ):
            candidates = [
                (box_iou(prediction.box, item["box"]), index)
                for index, item in enumerate(gt) if index not in used
            ]
            if candidates:
                overlap, index = max(candidates)
                if overlap >= 0.5:
                    used.add(index)
                    matched.add(int(gt[index]["annotation_id"]))
    return matched


def _size_recall(
    records: list[dict[str, Any]], matched_ids: set[int]
) -> dict[str, dict[str, float | int]]:
    totals: dict[str, int] = defaultdict(int)
    hits: dict[str, int] = defaultdict(int)
    for record in records:
        for item in record["human_boxes"]:
            group = object_size_bin(item["box"])
            totals[group] += 1
            hits[group] += int(int(item["annotation_id"]) in matched_ids)
    return {
        group: {
            "gt": totals[group], "tp": hits[group],
            "recall": hits[group] / totals[group] if totals[group] else 0.0,
        }
        for group in ("tiny_lt16", "small_16_32", "larger_gt32")
    }


def _metrics(
    records: list[dict[str, Any]], predictions: list[EvaluationPrediction], threshold: float
) -> dict[str, Any]:
    gt = _ground_truth(records)
    ids = [record["image_id"] for record in records]
    custom = evaluate_custom_metrics(_group(gt), _group(predictions), ids, threshold, 0.5)
    coco = evaluate_coco_style(gt, predictions, ids, max_dets=(1, 10, 100))
    matched = _greedy_matches(records, predictions, threshold)
    return {
        "images": len(records), "gt": len(gt), "threshold": threshold,
        "ap": coco["AP"], "ap50": coco["AP50"], "ap75": coco["AP75"],
        "ar100": coco["AR_by_max_dets"]["100"],
        "recall": custom["overall"]["recall"],
        "precision": custom["overall"]["precision"],
        "tp": custom["overall"]["true_positives"],
        "fp": custom["overall"]["false_positives"],
        "fn": custom["overall"]["false_negatives"],
        "fp_per_image": custom["false_positives_per_image"],
        "size_recall": _size_recall(records, matched),
        "matched_annotation_ids": sorted(matched),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument("--baseline-eval-dir", type=Path, default=DEFAULT_BASELINE_EVAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--candidate-floor", type=float, default=0.001)
    parser.add_argument("--pre-nms-topk", type=int, default=300)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--calibration-limit", type=int)
    parser.add_argument("--evaluation-limit", type=int)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    manifest = json.loads((args.prepared_dir / "manifest.json").read_text())
    calibration = _records_for_role(manifest, "calibration")[: args.calibration_limit]
    evaluation = _records_for_role(manifest, "evaluation_filtered")[: args.evaluation_limit]
    if args.calibration_limit is None and len(calibration) != 100:
        raise ValueError("Expected locked 100-image calibration set")
    if args.evaluation_limit is None and len(evaluation) != 1172:
        raise ValueError("Expected locked 1172-image filtered validation set")
    if set(row["uid"] for row in calibration) & set(row["uid"] for row in evaluation):
        raise ValueError("Calibration/evaluation overlap")
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    if device.type == "mps" and hasattr(torch.mps, "reset_peak_memory_stats"):
        torch.mps.reset_peak_memory_stats()
    processor, backbone, readout, head = _load_models(manifest, args.training_dir, device)

    tiled_predictions: dict[str, list[EvaluationPrediction]] = {}
    per_image: list[dict[str, Any]] = []
    per_gt: list[dict[str, Any]] = []
    for role, records in (("calibration", calibration), ("evaluation", evaluation)):
        role_predictions: list[EvaluationPrediction] = []
        for position, record in enumerate(records, start=1):
            tiled, tiled_pre, timing = _tiled_image(
                record, processor, backbone, readout, head, device,
                args.short_side, args.overlap, args.candidate_floor,
                args.pre_nms_topk, args.max_detections,
            )
            role_predictions.extend(
                EvaluationPrediction(
                    image_id=record["image_id"], box=row["box"],
                    confidence=float(row["confidence"]),
                )
                for row in tiled
            )
            full_pre = _full_pre_nms(
                record, head, device, args.candidate_floor, args.pre_nms_topk
            )
            per_image.append({"role": role, "image_id": record["image_id"], **timing})
            for item in record["human_boxes"]:
                width = item["box"][2] - item["box"][0]
                height = item["box"][3] - item["box"][1]
                per_gt.append({
                    "role": role, "image_id": record["image_id"],
                    "annotation_id": item["annotation_id"],
                    "width": width, "height": height, "area": width * height,
                    "size_bin": object_size_bin(item["box"]),
                    "full_pre_nms_best_iou": _best_iou(item["box"], full_pre),
                    "tiled_pre_nms_best_iou": _best_iou(item["box"], tiled_pre),
                })
            if position % 25 == 0 or position == len(records):
                print(f"{role}: {position}/{len(records)}", flush=True)
        tiled_predictions[role] = _filter_ignore(role_predictions, records)

    calibration_gt = _ground_truth(calibration)
    sweep = evaluate_confidence_sweep(
        _group(calibration_gt), _group(tiled_predictions["calibration"]),
        [row["image_id"] for row in calibration],
        confidence_thresholds=DEFAULT_THRESHOLDS, iou_threshold=0.5,
        fp_budgets=(args.fp_budget,),
    )
    operating = sweep["matched_false_positive_budgets"].get(str(args.fp_budget))
    if operating is None:
        operating = min(sweep["rows"], key=lambda row: row["false_positives_per_image"])
    tiled_threshold = float(operating["confidence_threshold"])

    training_summary = json.loads((args.training_dir / "matched_training_summary.json").read_text())
    baseline_threshold = next(
        float(row["calibration_threshold"])
        for row in training_summary["arms"] if row["arm"] == "thermal"
    )
    baseline_predictions = _load_baseline_predictions(
        args.baseline_eval_dir / "evaluation_filtered_thermal_predictions.json"
    )
    evaluation_ids = {row["image_id"] for row in evaluation}
    baseline_predictions = [row for row in baseline_predictions if row.image_id in evaluation_ids]
    baseline_metrics = _metrics(evaluation, baseline_predictions, baseline_threshold)
    tiled_metrics = _metrics(evaluation, tiled_predictions["evaluation"], tiled_threshold)

    evaluation_gt_rows = [row for row in per_gt if row["role"] == "evaluation"]
    proposal_coverage = {}
    for name in ("full_pre_nms_best_iou", "tiled_pre_nms_best_iou"):
        proposal_coverage[name.removesuffix("_best_iou")] = {
            "iou50": sum(row[name] >= 0.5 for row in evaluation_gt_rows) / len(evaluation_gt_rows),
            "iou75": sum(row[name] >= 0.75 for row in evaluation_gt_rows) / len(evaluation_gt_rows),
            "median_best_iou": float(np.median([row[name] for row in evaluation_gt_rows])),
        }
    elapsed = sum(row["seconds"] for row in per_image if row["role"] == "evaluation")
    payload = {
        "protocol": {
            "method": "thermal-only 2x2 overlapping tiled inference; no training or weight changes",
            "grid": [2, 2], "overlap": args.overlap, "short_side": args.short_side,
            "candidate_floor": args.candidate_floor,
            "pre_nms_topk_per_full_image_or_tile": args.pre_nms_topk,
            "cross_tile_nms_iou": 0.5, "max_detections": args.max_detections,
            "threshold_selection": "train-derived calibration100 only",
            "evaluation": "near-duplicate-filtered val1172; not verified scene-disjoint",
            "thermal_checkpoint": str((args.training_dir / "thermal" / "fcos_head.pt").resolve()),
            "mvr_checkpoint": manifest["mvr_checkpoint"],
        },
        "calibration_operating_point": operating,
        "baseline_full_image": baseline_metrics,
        "tiled_2x2": tiled_metrics,
        "pre_nms_proposal_coverage": proposal_coverage,
        "paired_detection_change": {
            "recovered": len(set(tiled_metrics["matched_annotation_ids"]) - set(baseline_metrics["matched_annotation_ids"])),
            "lost": len(set(baseline_metrics["matched_annotation_ids"]) - set(tiled_metrics["matched_annotation_ids"])),
        },
        "runtime": {
            "tiled_total_seconds": elapsed,
            "tiled_seconds_per_image": elapsed / len(evaluation),
            "peak_mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
            "full_image_cached_head_seconds_per_image": json.loads(
                (args.baseline_eval_dir / "metrics.json").read_text()
            )["metrics"]["evaluation_filtered"][0]["cached_head_seconds_per_image"],
            "note": "Full-image end-to-end latency was not stored; cached-head timing is not directly comparable to tiled end-to-end timing.",
        },
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.output_dir / "calibration_sweep.json").write_text(json.dumps(sweep, indent=2) + "\n")
    (args.output_dir / "tiled_predictions.json").write_text(json.dumps([
        {"image_id": row.image_id, "bbox_xyxy": row.box, "score": row.confidence}
        for row in tiled_predictions["evaluation"]
    ]) + "\n")
    _write_csv(args.output_dir / "per_image.csv", per_image)
    _write_csv(args.output_dir / "per_gt_diagnostics.csv", per_gt)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
