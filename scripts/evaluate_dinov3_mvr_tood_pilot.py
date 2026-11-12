#!/usr/bin/env python3
"""Calibration-locked matched evaluation of FCOS and TOOD-inspired heads."""

from __future__ import annotations

import argparse
import csv
import json
import math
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
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.detection import box_iou  # noqa: E402
from forestpersons.dinov3_detector import choose_device, decode_fcos_predictions  # noqa: E402
from forestpersons.dinov3_tood import LightweightTOODHead  # noqa: E402
from forestpersons.evaluation import (  # noqa: E402
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from forestpersons.mvr_postprocessing import decode_raw_candidate_arrays  # noqa: E402
from scripts.evaluate_mvr_sampling_experiment import raw_candidate_diagnostics, spearman  # noqa: E402
from scripts.train_dinov3_mvr_roi_refiner import (  # noqa: E402
    DEFAULT_DETECTOR, DEFAULT_PROJECT, DEFAULT_ROOT, extract_full_mvr,
    load_frozen_detector,
)
from scripts.train_dinov3_mvr_tood_pilot import make_head  # noqa: E402
from forestpersons import ForestPersonsDataset  # noqa: E402


DEFAULT_EXPERIMENT = DEFAULT_PROJECT / "outputs/dinov3_mvr/tood_pilot"
DEFAULT_CONTROL = DEFAULT_EXPERIMENT / "train400_control_e2_seed20261104/head.pt"
DEFAULT_TOOD = DEFAULT_EXPERIMENT / "train400_tood_e2_seed20261104/head.pt"
DEFAULT_CALIBRATION = DEFAULT_PROJECT / "outputs/subsets/forestpersons_val_fusion_calibration_200_seed20261015_manifest.json"
DEFAULT_VAL600 = DEFAULT_PROJECT / "outputs/subsets/forestpersons_val_600_seed20261010_manifest.json"
MODES = ("control", "tood")


def load_samples(root: Path, manifest: Path, _limit: None = None) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    samples = []
    for item in json.loads(manifest.read_text())["images"]:
        sample = by_id[int(item["image_id"])]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={item['image_id']}")
        if not sample.image_path.is_file():
            raise FileNotFoundError(sample.image_path)
        samples.append(sample)
    return samples


def group(items: list[Any]) -> dict[Any, list[Any]]:
    result = defaultdict(list)
    for item in items:
        result[item.image_id].append(item)
    return result


def load_heads(paths: dict[str, Path], source: Any, device: torch.device) -> dict[str, torch.nn.Module]:
    heads = {}
    for mode, path in paths.items():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("experiment") != "full_mvr_tood_pilot" or payload.get("arm") != mode:
            raise ValueError(f"Incompatible {mode} checkpoint: {path}")
        if Path(payload["source_detector_checkpoint"]).resolve() != DEFAULT_DETECTOR.resolve():
            raise ValueError("Head source detector differs from the matched pilot detector")
        head = make_head(mode, source).to(device)
        head.load_state_dict(payload["head_state"], strict=True)
        head.eval(); heads[mode] = head
    return heads


def best_errors(target: Any, boxes: list[list[float]]) -> tuple[float, float | None, float | None, float | None]:
    if not boxes:
        return 0.0, None, None, None
    iou, box = max(((box_iou(target.box, box), box) for box in boxes), key=lambda item: item[0])
    gx1, gy1, gx2, gy2 = target.box; px1, py1, px2, py2 = box
    gw, gh = gx2 - gx1, gy2 - gy1
    center = math.hypot((px1 + px2 - gx1 - gx2) / 2, (py1 + py2 - gy1 - gy2) / 2)
    diagonal = max(math.hypot(gw, gh), 1e-6)
    return iou, center / diagonal, (px2 - px1) / max(gw, 1e-6), (py2 - py1) / max(gh, 1e-6)


def run(samples: list[Any], paths: dict[str, Path], device: torch.device, short_side: int) -> tuple[dict, list, list, dict]:
    processor, backbone, detector = load_frozen_detector(DEFAULT_DETECTOR, device)
    heads = load_heads(paths, detector.fcos, device)
    predictions = {mode: [] for mode in MODES}
    ground_truth = []
    diagnostics = []
    raw_stats = {mode: {"ious": [], "scores": [], "candidate_ious": []} for mode in MODES}
    latency = {mode: 0.0 for mode in MODES}
    peak = 0; started = time.perf_counter()
    with torch.inference_mode():
        for index, sample in enumerate(samples, start=1):
            with Image.open(sample.image_path) as handle:
                image = handle.convert("RGB")
            features, info, _ = extract_full_mvr(
                image, processor, backbone, detector, device, short_side
            )
            gt = annotations_to_eval_ground_truth(sample.image_id, sample.annotations)
            ground_truth.extend(gt)
            image_boxes = {}
            raw_by_mode = {}
            for mode, head in heads.items():
                tick = time.perf_counter()
                outputs = head(features)
                rows = decode_fcos_predictions(
                    *outputs, info, conf_threshold=0.001, nms_threshold=0.5, topk=300
                )
                if device.type == "mps": torch.mps.synchronize()
                latency[mode] += time.perf_counter() - tick
                predictions[mode].extend(
                    EvaluationPrediction(sample.image_id, row["box"], float(row["confidence"]))
                    for row in rows
                )
                image_boxes[mode] = [row["box"] for row in rows]
                raw = decode_raw_candidate_arrays(*outputs, info)
                raw_by_mode[mode] = raw
                raw_diag = raw_candidate_diagnostics(raw, gt, topk=300)
                raw_stats[mode]["ious"].extend(raw_diag["best_gt_ious"])
                raw_stats[mode]["scores"].extend(raw_diag["topk_scores"])
                raw_stats[mode]["candidate_ious"].extend(raw_diag["topk_ious"])
            for target in gt:
                row = {"image_id": target.image_id, "annotation_id": target.annotation_id,
                       "visibility": target.visibility_level}
                for mode in MODES:
                    iou, center, width, height = best_errors(target, image_boxes[mode])
                    row.update({f"{mode}_iou": iou, f"{mode}_center_error": center,
                                f"{mode}_width_ratio": width, f"{mode}_height_ratio": height})
                diagnostics.append(row)
            if device.type == "mps":
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
            if index == 1 or index % 50 == 0 or index == len(samples):
                print(json.dumps({"processed": index, "total": len(samples)}), flush=True)
    raw_summary = {}
    for mode, values in raw_stats.items():
        correlation = spearman(values["scores"], values["candidate_ious"])
        raw_summary[mode] = {
            "ground_truth": len(values["ious"]),
            "iou50_coverage": sum(value >= 0.5 for value in values["ious"]),
            "iou75_coverage": sum(value >= 0.75 for value in values["ious"]),
            "score_iou_spearman": correlation,
        }
    return predictions, ground_truth, diagnostics, {
        "wall_seconds": time.perf_counter() - started,
        "head_seconds": latency, "head_seconds_per_image": {
            mode: value / len(samples) for mode, value in latency.items()
        }, "peak_mps_driver_bytes": peak if device.type == "mps" else None,
        "raw": raw_summary,
    }


def save_prediction(path: Path, rows: list[EvaluationPrediction]) -> None:
    path.write_text(json.dumps([
        {"image_id": row.image_id, "bbox_xyxy": row.box, "score": row.confidence}
        for row in rows
    ]) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--control-checkpoint", type=Path, default=DEFAULT_CONTROL)
    parser.add_argument("--tood-checkpoint", type=Path, default=DEFAULT_TOOD)
    parser.add_argument("--operating-points", type=Path,
                        default=DEFAULT_EXPERIMENT / "evaluation/calibration200/operating_points.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--device", default="mps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.manifest is None:
        args.manifest = DEFAULT_CALIBRATION if args.stage == "calibrate" else DEFAULT_VAL600
    if args.output_dir is None:
        args.output_dir = DEFAULT_EXPERIMENT / "evaluation" / (
            "calibration200" if args.stage == "calibrate" else "val600"
        )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = load_samples(args.root, args.manifest, None)
    predictions, gt, diagnostics, runtime = run(
        samples, {"control": args.control_checkpoint, "tood": args.tood_checkpoint},
        choose_device(args.device), args.short_side,
    )
    image_ids = [sample.image_id for sample in samples]
    grouped_gt = group(gt)
    grouped_predictions = {mode: group(rows) for mode, rows in predictions.items()}
    for mode in MODES: save_prediction(args.output_dir / f"{mode}_predictions.json", predictions[mode])
    if args.stage == "calibrate":
        operating = {}
        thresholds = [index / 200 for index in range(201)]
        for mode in MODES:
            sweep = evaluate_confidence_sweep(
                grouped_gt, grouped_predictions[mode], image_ids, thresholds, 0.5,
                (args.fp_budget,),
            )
            operating[mode] = sweep["matched_false_positive_budgets"][str(args.fp_budget)]
        payload = {"source": "calibration200 only", "fp_budget": args.fp_budget,
                   "operating_points": operating, "runtime": runtime}
        (args.output_dir / "operating_points.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload, indent=2)); return
    locked = json.loads(args.operating_points.read_text())
    metrics = {}
    for mode in MODES:
        threshold = locked["operating_points"][mode]["confidence_threshold"]
        coco = evaluate_coco_style(gt, predictions[mode], image_ids)
        operating = evaluate_custom_metrics(
            grouped_gt, grouped_predictions[mode], image_ids, threshold, 0.5
        )
        rows = [row for row in diagnostics if row[f"{mode}_center_error"] is not None]
        metrics[mode] = {
            "threshold_from_calibration": threshold,
            "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"], "operating": operating,
            "raw": runtime["raw"][mode],
            "post_nms_iou75_coverage": sum(row[f"{mode}_iou"] >= 0.75 for row in diagnostics),
            "mean_center_error": sum(row[f"{mode}_center_error"] for row in rows) / len(rows),
            "mean_abs_log_width_ratio": sum(abs(math.log(max(row[f"{mode}_width_ratio"], 1e-9))) for row in rows) / len(rows),
            "mean_abs_log_height_ratio": sum(abs(math.log(max(row[f"{mode}_height_ratio"], 1e-9))) for row in rows) / len(rows),
            "head_seconds_per_image": runtime["head_seconds_per_image"][mode],
        }
    with (args.output_dir / "per_gt_diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0])); writer.writeheader(); writer.writerows(diagnostics)
    payload = {"manifest": str(args.manifest.resolve()), "images": len(samples),
               "ground_truth": len(gt), "metrics": metrics, "runtime": runtime,
               "protocol": "thresholds selected on calibration200 only"}
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
