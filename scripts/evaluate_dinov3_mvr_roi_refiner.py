#!/usr/bin/env python3
"""Calibration-locked evaluation of Full-MVR FCOS with box-only RoI refinement."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from forestpersons import ForestPersonsDataset  # noqa: E402
from forestpersons.detection import box_iou  # noqa: E402
from forestpersons.dinov3_detector import choose_device, decode_fcos_predictions  # noqa: E402
from forestpersons.dinov3_roi_refiner import (  # noqa: E402
    clip_boxes_to_resized_image,
    decode_box_deltas,
    decode_fcos_pre_nms_proposals,
    load_roi_refiner_checkpoint,
    refine_and_nms,
)
from forestpersons.evaluation import (  # noqa: E402
    EvaluationGroundTruth,
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from scripts.train_dinov3_mvr_roi_refiner import (  # noqa: E402
    DEFAULT_DETECTOR,
    DEFAULT_PROJECT,
    DEFAULT_ROOT,
    extract_full_mvr,
    load_frozen_detector,
)


DEFAULT_REFINER = DEFAULT_PROJECT / "outputs/dinov3_mvr/roi_refiner/full_mvr_train400_e2_seed20261104/roi_refiner.pt"
DEFAULT_CALIBRATION = DEFAULT_PROJECT / "outputs/subsets/forestpersons_val_fusion_calibration_200_seed20261015_manifest.json"
DEFAULT_VAL600 = DEFAULT_PROJECT / "outputs/subsets/forestpersons_val_600_seed20261010_manifest.json"
DEFAULT_OUTPUT = DEFAULT_PROJECT / "outputs/dinov3_mvr/roi_refiner/full_mvr_train400_e2_seed20261104"
MODES = ("baseline", "refined")


def load_samples(root: Path, manifest: Path) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_file = {sample.file_name: sample for sample in dataset.samples}
    items = json.loads(manifest.read_text())["images"]
    samples = [by_file[item["file_name"]] for item in items]
    missing = [sample.file_name for sample in samples if not sample.image_path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images, e.g. {missing[0]}")
    return samples


def _group(items: list[Any]) -> dict[int | str, list[Any]]:
    result: dict[int | str, list[Any]] = defaultdict(list)
    for item in items:
        result[item.image_id].append(item)
    return result


def _eval_predictions(image_id: int | str, rows: list[dict[str, Any]]) -> list[EvaluationPrediction]:
    return [EvaluationPrediction(image_id=image_id, box=row["box"], confidence=float(row["confidence"])) for row in rows]


def _boxes_original(boxes: torch.Tensor, info: Any) -> list[list[float]]:
    scale = boxes.new_tensor([info.scale_x, info.scale_y, info.scale_x, info.scale_y])
    return [[float(value) for value in row] for row in (boxes / scale).detach().cpu()]


def run_inference(
    samples: list[Any],
    detector_checkpoint: Path,
    refiner_checkpoint: Path,
    device: torch.device,
    *,
    short_side: int,
    topk: int,
) -> tuple[dict[str, list[EvaluationPrediction]], list[EvaluationGroundTruth], list[dict[str, Any]], dict[str, Any]]:
    processor, backbone, detector = load_frozen_detector(detector_checkpoint, device)
    refiner, refiner_payload = load_roi_refiner_checkpoint(refiner_checkpoint, device)
    if Path(refiner_payload["source_detector_checkpoint"]).resolve() != detector_checkpoint.resolve():
        raise ValueError("Refiner was not trained from the requested detector")
    refiner.eval()
    predictions = {mode: [] for mode in MODES}
    all_ground_truth = []
    per_gt = []
    peak_driver = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for index, sample in enumerate(samples, start=1):
            gt = annotations_to_eval_ground_truth(sample.image_id, sample.annotations)
            all_ground_truth.extend(gt)
            with Image.open(sample.image_path) as handle:
                image = handle.convert("RGB")
            features, info, outputs = extract_full_mvr(
                image, processor, backbone, detector, device, short_side
            )
            baseline_rows = decode_fcos_predictions(
                *outputs, info, conf_threshold=0.001, nms_threshold=0.5, topk=topk
            )
            candidates = decode_fcos_pre_nms_proposals(
                *outputs, info, min_score=0.001, pre_nms_topk=topk
            )
            score_logits, deltas = refiner(features, candidates["boxes"])
            refined_rows = refine_and_nms(
                candidates["boxes"].cpu(), candidates["scores"].cpu(),
                score_logits.cpu(), deltas.cpu(), info,
                score_mode="proposal", confidence_threshold=0.0,
                nms_threshold=0.5, detections_per_image=topk,
            )
            predictions["baseline"].extend(_eval_predictions(sample.image_id, baseline_rows))
            predictions["refined"].extend(_eval_predictions(sample.image_id, refined_rows))

            raw_baseline = _boxes_original(candidates["boxes"], info)
            raw_refined_resized = clip_boxes_to_resized_image(
                decode_box_deltas(candidates["boxes"], deltas), info
            )
            raw_refined = _boxes_original(raw_refined_resized, info)
            post_boxes = {
                "baseline": [row["box"] for row in baseline_rows],
                "refined": [row["box"] for row in refined_rows],
            }
            for target in gt:
                def best(boxes: list[list[float]]) -> tuple[float, list[float] | None]:
                    if not boxes:
                        return 0.0, None
                    values = [(box_iou(target.box, box), box) for box in boxes]
                    return max(values, key=lambda item: item[0])

                raw_base_iou, _ = best(raw_baseline)
                raw_ref_iou, _ = best(raw_refined)
                base_iou, base_box = best(post_boxes["baseline"])
                refined_iou, refined_box = best(post_boxes["refined"])

                def errors(box: list[float] | None) -> tuple[float | None, float | None, float | None]:
                    if box is None:
                        return None, None, None
                    gx1, gy1, gx2, gy2 = target.box
                    px1, py1, px2, py2 = box
                    gw, gh = gx2 - gx1, gy2 - gy1
                    center = (((px1 + px2 - gx1 - gx2) / 2) ** 2 + ((py1 + py2 - gy1 - gy2) / 2) ** 2) ** 0.5
                    diagonal = max((gw * gw + gh * gh) ** 0.5, 1e-6)
                    return center / diagonal, (px2 - px1) / max(gw, 1e-6), (py2 - py1) / max(gh, 1e-6)

                base_center, base_wr, base_hr = errors(base_box)
                ref_center, ref_wr, ref_hr = errors(refined_box)
                width = target.box[2] - target.box[0]; height = target.box[3] - target.box[1]
                per_gt.append({
                    "image_id": target.image_id, "annotation_id": target.annotation_id,
                    "visibility": target.visibility_level, "gt_width": width,
                    "gt_height": height, "gt_area": width * height,
                    "size_group": "small" if width * height < 32**2 else ("medium" if width * height < 96**2 else "large"),
                    "baseline_raw_best_iou": raw_base_iou,
                    "refined_raw_best_iou": raw_ref_iou,
                    "baseline_post_best_iou": base_iou,
                    "refined_post_best_iou": refined_iou,
                    "iou_delta": refined_iou - base_iou,
                    "baseline_center_error": base_center, "refined_center_error": ref_center,
                    "baseline_width_ratio": base_wr, "refined_width_ratio": ref_wr,
                    "baseline_height_ratio": base_hr, "refined_height_ratio": ref_hr,
                })
            if device.type == "mps":
                peak_driver = max(peak_driver, int(torch.mps.driver_allocated_memory()))
            if index == 1 or index % 50 == 0 or index == len(samples):
                print(json.dumps({"processed": index, "total": len(samples)}), flush=True)
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    return predictions, all_ground_truth, per_gt, {
        "seconds": elapsed, "seconds_per_image_two_modes": elapsed / len(samples),
        "peak_mps_driver_bytes": peak_driver if device.type == "mps" else None,
    }


def save_predictions(path: Path, predictions: list[EvaluationPrediction]) -> None:
    path.write_text(json.dumps([
        {"image_id": item.image_id, "bbox_xyxy": item.box, "score": item.confidence}
        for item in predictions
    ]) + "\n")


def calibrate(args: argparse.Namespace) -> None:
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    samples = load_samples(args.root, args.manifest)
    device = choose_device(args.device)
    predictions, gt, per_gt, runtime = run_inference(
        samples, args.detector_checkpoint, args.refiner_checkpoint, device,
        short_side=args.short_side, topk=args.topk,
    )
    image_ids = [sample.image_id for sample in samples]
    thresholds = [round(index / 200, 3) for index in range(201)]
    operating = {}
    for mode in MODES:
        sweep = evaluate_confidence_sweep(
            _group(gt), _group(predictions[mode]), image_ids, thresholds,
            iou_threshold=0.5, fp_budgets=(args.fp_budget,),
        )
        row = sweep["matched_false_positive_budgets"][str(args.fp_budget)]
        operating[mode] = {
            "threshold": row["confidence_threshold"], "metrics": row,
            "fp_budget_satisfied": row["false_positives_per_image"] <= args.fp_budget,
        }
        save_predictions(output / f"{mode}_predictions.json", predictions[mode])
    payload = {
        "source": "calibration200 only", "manifest": str(args.manifest.resolve()),
        "fp_budget": args.fp_budget, "operating_points": operating, "runtime": runtime,
    }
    (output / "operating_points.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def _diagnostic_summary(per_gt: list[dict[str, Any]]) -> dict[str, Any]:
    improved = sum(row["iou_delta"] > 0.01 for row in per_gt)
    worsened = sum(row["iou_delta"] < -0.01 for row in per_gt)
    summary: dict[str, Any] = {
        "gt": len(per_gt), "improved_iou_gt_0_01": improved,
        "worsened_iou_lt_minus_0_01": worsened,
        "unchanged_abs_delta_le_0_01": len(per_gt) - improved - worsened,
        "mean_iou_delta": sum(row["iou_delta"] for row in per_gt) / len(per_gt),
    }
    for field in ("visibility", "size_group"):
        groups = {}
        for key in sorted({str(row[field]) for row in per_gt}):
            rows = [row for row in per_gt if str(row[field]) == key]
            groups[key] = {
                "gt": len(rows),
                "baseline_iou75": sum(row["baseline_post_best_iou"] >= 0.75 for row in rows),
                "refined_iou75": sum(row["refined_post_best_iou"] >= 0.75 for row in rows),
                "mean_iou_delta": sum(row["iou_delta"] for row in rows) / len(rows),
            }
        summary[f"by_{field}"] = groups
    return summary


def evaluate(args: argparse.Namespace) -> None:
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    operating = json.loads(args.operating_points.read_text())
    samples = load_samples(args.root, args.manifest)
    device = choose_device(args.device)
    predictions, gt, per_gt, runtime = run_inference(
        samples, args.detector_checkpoint, args.refiner_checkpoint, device,
        short_side=args.short_side, topk=args.topk,
    )
    image_ids = [sample.image_id for sample in samples]
    metrics = {}
    for mode in MODES:
        threshold = float(operating["operating_points"][mode]["threshold"])
        custom = evaluate_custom_metrics(_group(gt), _group(predictions[mode]), image_ids, threshold, 0.5)
        coco = evaluate_coco_style(gt, predictions[mode], image_ids, max_dets=(1, 10, 100))
        metrics[mode] = {
            "threshold_from_calibration": threshold,
            "ap": coco["AP"], "ap50": coco["AP50"], "ap75": coco["AP75"],
            "ar100": coco["AR_by_max_dets"]["100"],
            "recall": custom["overall"]["recall"],
            "precision": custom["overall"]["precision"],
            "fp_per_image": custom["false_positives_per_image"],
            "tp": custom["overall"]["true_positives"],
            "fp": custom["overall"]["false_positives"],
            "fn": custom["overall"]["false_negatives"],
            "by_visibility": custom["by_visibility"],
            "post_nms_iou75_coverage": sum(row[f"{mode}_post_best_iou"] >= 0.75 for row in per_gt),
            "raw_iou75_coverage": sum(row[f"{mode}_raw_best_iou"] >= 0.75 for row in per_gt),
        }
        save_predictions(output / f"{mode}_predictions.json", predictions[mode])
    baseline_threshold = metrics["baseline"]["threshold_from_calibration"]
    refined_threshold = metrics["refined"]["threshold_from_calibration"]

    def matched(mode: str, threshold: float) -> set[tuple[Any, Any]]:
        result = set(); by_pred = _group(predictions[mode]); by_gt = _group(gt)
        for image_id in image_ids:
            available = set(range(len(by_gt.get(image_id, []))))
            for prediction in sorted((p for p in by_pred.get(image_id, []) if p.confidence >= threshold), key=lambda p: p.confidence, reverse=True):
                choices = [(box_iou(prediction.box, by_gt[image_id][i].box), i) for i in available]
                if choices:
                    iou, index = max(choices)
                    if iou >= 0.5:
                        available.remove(index); target = by_gt[image_id][index]
                        result.add((image_id, target.annotation_id))
        return result

    base_set = matched("baseline", baseline_threshold); refined_set = matched("refined", refined_threshold)
    summary = {
        "manifest": str(args.manifest.resolve()), "images": len(samples), "ground_truth": len(gt),
        "operating_points": str(args.operating_points.resolve()), "metrics": metrics,
        "diagnostics": _diagnostic_summary(per_gt), "runtime": runtime,
        "matched_operating_point": {
            "refined_recovered": len(refined_set - base_set),
            "refined_lost": len(base_set - refined_set),
            "net": len(refined_set) - len(base_set),
        },
        "score_behavior": "Original FCOS scores are preserved; AP/ranking changes arise only from coordinate correction and changed NMS overlaps.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "per_gt_diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_gt[0]))
        writer.writeheader(); writer.writerows(per_gt)
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    common.add_argument("--detector-checkpoint", type=Path, default=DEFAULT_DETECTOR)
    common.add_argument("--refiner-checkpoint", type=Path, default=DEFAULT_REFINER)
    common.add_argument("--short-side", type=int, default=672)
    common.add_argument("--topk", type=int, default=300)
    common.add_argument("--fp-budget", type=float, default=0.425)
    common.add_argument("--device", default="mps")
    calibrate_parser = sub.add_parser("calibrate", parents=[common])
    calibrate_parser.add_argument("--manifest", type=Path, default=DEFAULT_CALIBRATION)
    calibrate_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "calibration200")
    calibrate_parser.set_defaults(func=calibrate)
    evaluate_parser = sub.add_parser("evaluate", parents=[common])
    evaluate_parser.add_argument("--manifest", type=Path, default=DEFAULT_VAL600)
    evaluate_parser.add_argument("--operating-points", type=Path, default=DEFAULT_OUTPUT / "calibration200/operating_points.json")
    evaluate_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "val600")
    evaluate_parser.set_defaults(func=evaluate)
    return parser


def main() -> None:
    args = build_parser().parse_args(); args.func(args)


if __name__ == "__main__":
    main()
