#!/usr/bin/env python3
"""Calibration-locked evaluation of ForestPersons stride-8 RGB detail pilot."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.detection import box_iou  # noqa: E402
from forestpersons.dinov3_detector import (  # noqa: E402
    choose_device, decode_fcos_predictions, image_to_tensor, resize_to_patch_grid,
)
from forestpersons.evaluation import (  # noqa: E402
    EvaluationPrediction, annotations_to_eval_ground_truth, evaluate_coco_style,
    evaluate_confidence_sweep, evaluate_custom_metrics,
)
from forestpersons.mvr_postprocessing import decode_raw_candidate_arrays  # noqa: E402
from forestpersons.thermal_highres import ThermalHighResolutionFCOS  # noqa: E402
from scripts.evaluate_mvr_sampling_experiment import raw_candidate_diagnostics, spearman  # noqa: E402
from scripts.evaluate_dinov3_mvr_tood_pilot import (  # noqa: E402
    DEFAULT_CALIBRATION, DEFAULT_VAL600, best_errors, group, load_samples,
)
from scripts.train_dinov3_mvr_roi_refiner import (  # noqa: E402
    DEFAULT_DETECTOR, DEFAULT_PROJECT, DEFAULT_ROOT, extract_full_mvr,
    load_frozen_detector,
)


EXPERIMENT = DEFAULT_PROJECT / "outputs/dinov3_mvr/forestpersons_highres_stride8_pilot"
CHECKPOINT = EXPERIMENT / "train400_e2_seed20261104/head.pt"
CONTROL_ROOT = DEFAULT_PROJECT / "outputs/dinov3_mvr/tood_pilot"
CONTROL_SUMMARY = CONTROL_ROOT / "evaluation/val600/summary.json"
CONTROL_OPERATING = CONTROL_ROOT / "evaluation/calibration200/operating_points.json"


def _load_model(path: Path, source: object, device: torch.device) -> ThermalHighResolutionFCOS:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("experiment") != "forestpersons_mvr_highres_stride8_pilot":
        raise ValueError("Incompatible high-resolution checkpoint")
    if Path(payload["source_detector_checkpoint"]).resolve() != DEFAULT_DETECTOR.resolve():
        raise ValueError("Source detector mismatch")
    model = ThermalHighResolutionFCOS(use_mvr_context=True).to(device)
    model.load_state_dict(payload["model_state"], strict=True); model.eval()
    return model


def _size_group(box: list[float]) -> str:
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    return "small" if area < 32**2 else ("medium" if area < 96**2 else "large")


def _size_recall(gt: list, predictions: list[EvaluationPrediction], threshold: float) -> dict:
    by_prediction = group([row for row in predictions if row.confidence >= threshold])
    totals = defaultdict(int); hits = defaultdict(int); by_image = defaultdict(list)
    for row in gt: by_image[row.image_id].append(row)
    for image_id, targets in by_image.items():
        used = set()
        for prediction in sorted(by_prediction.get(image_id, []), key=lambda row: row.confidence, reverse=True):
            candidates = [(box_iou(prediction.box, target.box), index) for index, target in enumerate(targets) if index not in used]
            if candidates:
                overlap, index = max(candidates)
                if overlap >= 0.5: used.add(index)
        for index, target in enumerate(targets):
            key = _size_group(target.box); totals[key] += 1; hits[key] += int(index in used)
    return {key: {"gt": totals[key], "tp": hits[key], "recall": hits[key]/totals[key] if totals[key] else 0.0} for key in ("small","medium","large")}


def run(samples: list, checkpoint: Path, device: torch.device, short_side: int):
    processor, backbone, detector = load_frozen_detector(DEFAULT_DETECTOR, device)
    model = _load_model(checkpoint, detector.fcos, device)
    predictions = []; ground_truth = []; diagnostics = []; raw_ious = []; raw_scores = []; raw_candidate_ious = []
    started = time.perf_counter(); peak = 0
    with torch.inference_mode():
        for index, sample in enumerate(samples, 1):
            with Image.open(sample.image_path) as handle: image = handle.convert("RGB")
            resized, pixel_info = resize_to_patch_grid(image, short_side)
            image_tensor = image_to_tensor(resized, processor, device)
            context, info, _ = extract_full_mvr(image, processor, backbone, detector, device, short_side)
            if info != pixel_info: raise ValueError("RGB detail/MVR preprocess mismatch")
            output = model(image_tensor, context)
            rows = decode_fcos_predictions(*output, info, 0.001, 0.5, 300, stride=8)
            predictions.extend(EvaluationPrediction(sample.image_id, row["box"], row["confidence"]) for row in rows)
            gt = annotations_to_eval_ground_truth(sample.image_id, sample.annotations); ground_truth.extend(gt)
            raw = decode_raw_candidate_arrays(*output, info, stride=8)
            raw_diag = raw_candidate_diagnostics(raw, gt, topk=300)
            raw_ious.extend(raw_diag["best_gt_ious"]); raw_scores.extend(raw_diag["topk_scores"]); raw_candidate_ious.extend(raw_diag["topk_ious"])
            boxes = [row["box"] for row in rows]
            for target in gt:
                iou, center, width, height = best_errors(target, boxes)
                diagnostics.append({"image_id": target.image_id, "annotation_id": target.annotation_id,
                                    "visibility": target.visibility_level, "iou": iou,
                                    "center_error": center, "width_ratio": width, "height_ratio": height})
            if device.type == "mps": peak = max(peak, int(torch.mps.driver_allocated_memory()))
            if index == 1 or index % 50 == 0 or index == len(samples): print(json.dumps({"processed": index, "total": len(samples)}), flush=True)
    if device.type == "mps": torch.mps.synchronize()
    return predictions, ground_truth, diagnostics, {
        "wall_seconds": time.perf_counter()-started, "seconds_per_image": (time.perf_counter()-started)/len(samples),
        "peak_mps_driver_bytes": peak if device.type=="mps" else None,
        "raw": {"ground_truth": len(raw_ious), "iou50_coverage": sum(x>=.5 for x in raw_ious),
                "iou75_coverage": sum(x>=.75 for x in raw_ious),
                "score_iou_spearman": spearman(raw_scores, raw_candidate_ious)},
    }


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("calibrate","evaluate"))
    parser.add_argument("--root",type=Path,default=DEFAULT_ROOT);parser.add_argument("--manifest",type=Path)
    parser.add_argument("--checkpoint",type=Path,default=CHECKPOINT);parser.add_argument("--operating-points",type=Path,default=EXPERIMENT/"evaluation/calibration200/operating_point.json")
    parser.add_argument("--output-dir",type=Path);parser.add_argument("--short-side",type=int,default=672);parser.add_argument("--device",default="mps")
    args=parser.parse_args();args.manifest=args.manifest or (DEFAULT_CALIBRATION if args.stage=="calibrate" else DEFAULT_VAL600)
    args.output_dir=args.output_dir or EXPERIMENT/"evaluation"/("calibration200" if args.stage=="calibrate" else "val600")
    if args.output_dir.exists() and any(args.output_dir.iterdir()): raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True,exist_ok=True);samples=load_samples(args.root,args.manifest,None)
    predictions,gt,diagnostics,runtime=run(samples,args.checkpoint,choose_device(args.device),args.short_side)
    image_ids=[sample.image_id for sample in samples]; grouped_gt=group(gt); grouped_predictions=group(predictions)
    (args.output_dir/"predictions.json").write_text(json.dumps([{"image_id":p.image_id,"bbox_xyxy":p.box,"score":p.confidence} for p in predictions])+"\n")
    if args.stage=="calibrate":
        sweep=evaluate_confidence_sweep(grouped_gt,grouped_predictions,image_ids,[i/200 for i in range(201)],.5,(.425,))
        payload={"source":"calibration200 only","operating_point":sweep["matched_false_positive_budgets"]["0.425"],"runtime":runtime}
        (args.output_dir/"operating_point.json").write_text(json.dumps(payload,indent=2)+"\n");print(json.dumps(payload,indent=2));return
    threshold=float(json.loads(args.operating_points.read_text())["operating_point"]["confidence_threshold"])
    coco=evaluate_coco_style(gt,predictions,image_ids);operating=evaluate_custom_metrics(grouped_gt,grouped_predictions,image_ids,threshold,.5)
    valid=[row for row in diagnostics if row["center_error"] is not None]
    metrics={
        "threshold_from_calibration":threshold,"AP":coco["AP"],"AP50":coco["AP50"],"AP75":coco["AP75"],"AR100":coco["AR_by_max_dets"]["100"],
        "operating":operating,"size_recall":_size_recall(gt,predictions,threshold),"raw":runtime["raw"],
        "post_nms_iou50_coverage":sum(row["iou"]>=.5 for row in diagnostics),"post_nms_iou75_coverage":sum(row["iou"]>=.75 for row in diagnostics),
        "mean_center_error":sum(row["center_error"] for row in valid)/len(valid),
        "mean_abs_log_width_ratio":sum(abs(math.log(max(row["width_ratio"],1e-9))) for row in valid)/len(valid),
        "mean_abs_log_height_ratio":sum(abs(math.log(max(row["height_ratio"],1e-9))) for row in valid)/len(valid),
    }
    control=json.loads(CONTROL_SUMMARY.read_text())["metrics"]["control"]
    payload={"manifest":str(args.manifest.resolve()),"images":len(samples),"ground_truth":len(gt),"protocol":"calibration200 thresholds only; exact matched historical control reused","metrics":{"control":control,"highres":metrics},"runtime":{"highres":runtime}}
    with (args.output_dir/"per_gt_diagnostics.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(diagnostics[0]));writer.writeheader();writer.writerows(diagnostics)
    (args.output_dir/"summary.json").write_text(json.dumps(payload,indent=2)+"\n");print(json.dumps(payload,indent=2))


if __name__=="__main__": main()
