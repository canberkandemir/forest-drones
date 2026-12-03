#!/usr/bin/env python3
"""Run bounded, streaming Phase 16A.12 corruption robustness evaluation."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou, evaluate_image_matches
from forestpersons.environmental_corruptions import (
    PRIMARY_RGB_CONFIGS,
    PRIMARY_THERMAL_CONFIGS,
    CorruptionConfig,
    apply_corruption,
    config_dict,
    config_id,
    performance_retention,
)
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)


THRESHOLDS = (0.001, 0.005) + tuple(value / 200 for value in range(2, 201))
FP_BUDGET = 0.425


@dataclass(frozen=True)
class Sample:
    image_id: int
    image_path: Path
    file_name: str
    ground_truth: tuple[EvaluationGroundTruth, ...]
    sequence: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["images"] if isinstance(payload, dict) else payload)


def load_rgb(root: Path, manifest: Path) -> list[Sample]:
    dataset = ForestPersonsDataset(root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    samples = []
    for row in manifest_rows(manifest):
        source = by_id[int(row["image_id"])]
        if source.file_name != str(row["file_name"]):
            raise ValueError(f"Manifest filename mismatch for {source.image_id}")
        samples.append(Sample(
            int(source.image_id), source.image_path, source.file_name,
            tuple(annotations_to_eval_ground_truth(int(source.image_id), source.annotations)),
            source.file_name.split("/", 1)[0],
        ))
    return samples


def load_thermal(root: Path, split: str) -> list[Sample]:
    payload = json.loads((root / "annotations" / f"{split}.json").read_text(encoding="utf-8"))
    annotations: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for row in payload["annotations"]:
        x, y, width, height = map(float, row["bbox"])
        annotations[int(row["image_id"])].append(EvaluationGroundTruth(
            image_id=int(row["image_id"]), annotation_id=int(row["id"]),
            box=[x, y, x + width, y + height],
            visibility_level=int(row["visibility_level"]), pose=str(row["pose"]),
        ))
    return [Sample(
        int(row["id"]), root / "images" / str(row["file_name"]), str(row["file_name"]),
        tuple(annotations[int(row["id"])]), str(row["file_name"]).split("/", 1)[0],
    ) for row in payload["images"]]


def validate_isolation(calibration: list[Sample], evaluation: list[Sample]) -> None:
    calibration_ids = {sample.image_id for sample in calibration}
    evaluation_ids = {sample.image_id for sample in evaluation}
    if calibration_ids & evaluation_ids:
        raise ValueError("Calibration and evaluation image IDs overlap")
    calibration_files = {sample.file_name for sample in calibration}
    evaluation_files = {sample.file_name for sample in evaluation}
    if calibration_files & evaluation_files:
        raise ValueError("Calibration and evaluation filenames overlap")


def maps(samples: list[Sample]) -> tuple[dict[int, list[EvaluationGroundTruth]], list[int]]:
    return ({sample.image_id: list(sample.ground_truth) for sample in samples},
            [sample.image_id for sample in samples])


def matched_annotation_ids(
    gt: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
    threshold: float,
    iou: float = 0.50,
) -> set[tuple[int, int | str | None]]:
    result: set[tuple[int, int | str | None]] = set()
    for image_id in image_ids:
        ground = gt[image_id]
        rows = [
            {"box": prediction.box, "confidence": prediction.confidence}
            for prediction in predictions.get(image_id, [])
            if prediction.confidence >= threshold
        ]
        raw_gt = [{"box": item.box, "visibility_level": item.visibility_level} for item in ground]
        matches, _, _, _, _ = evaluate_image_matches(raw_gt, rows, iou)
        for match in matches:
            annotation = ground[int(match["gt_index"])]
            result.add((image_id, annotation.annotation_id))
    return result


def subgroup_recall(
    gt: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
    threshold: float,
) -> dict[str, Any]:
    matched = matched_annotation_ids(gt, predictions, image_ids, threshold)
    visibility: dict[str, dict[str, int | float]] = defaultdict(lambda: {"ground_truth": 0, "matched": 0})
    sizes: dict[str, dict[str, int | float]] = {
        key: {"ground_truth": 0, "matched": 0} for key in ("small", "medium", "large")
    }
    for image_id in image_ids:
        for item in gt[image_id]:
            key = str(item.visibility_level)
            visibility[key]["ground_truth"] += 1
            width, height = item.box[2] - item.box[0], item.box[3] - item.box[1]
            area = width * height
            size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            sizes[size]["ground_truth"] += 1
            if (image_id, item.annotation_id) in matched:
                visibility[key]["matched"] += 1
                sizes[size]["matched"] += 1
    for section in (visibility, sizes):
        for row in section.values():
            total = int(row["ground_truth"])
            row["recall"] = int(row["matched"]) / total if total else None
    return {"visibility": dict(visibility), "size": sizes}


def candidate_diagnostics(
    gt: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
) -> dict[str, Any]:
    best = []
    covered50 = covered75 = 0
    for image_id in image_ids:
        rows = predictions.get(image_id, [])
        for ground in gt[image_id]:
            value = max((box_iou(ground.box, row.box) for row in rows), default=0.0)
            best.append(value)
            covered50 += int(value >= 0.50)
            covered75 += int(value >= 0.75)
    return {
        "ground_truth": len(best), "iou50_coverage": covered50,
        "iou75_coverage": covered75,
        "iou50_fraction": covered50 / len(best) if best else None,
        "iou75_fraction": covered75 / len(best) if best else None,
        "best_iou_median": float(np.median(best)) if best else None,
        "best_iou_q25": float(np.quantile(best, 0.25)) if best else None,
        "best_iou_q75": float(np.quantile(best, 0.75)) if best else None,
    }


def serialize_predictions(path: Path, predictions: list[EvaluationPrediction]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(predictions_to_coco_results(predictions), handle, separators=(",", ":"))
        handle.write("\n")


def best_iou_per_ground_truth(
    ground_truth: tuple[EvaluationGroundTruth, ...], boxes: np.ndarray,
) -> list[float]:
    if not ground_truth:
        return []
    if boxes.size == 0:
        return [0.0] * len(ground_truth)
    candidates = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    targets = np.asarray([item.box for item in ground_truth], dtype=np.float32)
    left_top = np.maximum(targets[:, None, :2], candidates[None, :, :2])
    right_bottom = np.minimum(targets[:, None, 2:], candidates[None, :, 2:])
    intersection_size = np.clip(right_bottom - left_top, 0.0, None)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]
    target_area = np.clip(targets[:, 2] - targets[:, 0], 0.0, None) * np.clip(
        targets[:, 3] - targets[:, 1], 0.0, None
    )
    candidate_area = np.clip(candidates[:, 2] - candidates[:, 0], 0.0, None) * np.clip(
        candidates[:, 3] - candidates[:, 1], 0.0, None
    )
    union = target_area[:, None] + candidate_area[None, :] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    return iou.max(axis=1).astype(float).tolist()


class Predictor:
    def __init__(self, model: str, checkpoint_path: Path, device: torch.device, modality: str):
        self.model = model
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.modality = modality
        self.raw_supported = model in {"frozen", "lora"}
        if model == "yolo":
            from ultralytics import YOLO, settings
            settings.update({"wandb": False})
            self.yolo = YOLO(str(checkpoint_path))
            self.checkpoint = None
        else:
            from scripts.evaluate_dinov3_lora_mvr_fcos import load_arm
            self.checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.processor, self.backbone, self.head = load_arm(self.checkpoint, device)
            self.short_side = int(self.checkpoint["training_config"]["short_side"])

    def predict(
        self, image: Image.Image, sample: Sample,
    ) -> tuple[list[EvaluationPrediction], dict[str, Any] | None]:
        image = image.convert("RGB")
        if self.model == "yolo":
            result = self.yolo.predict(
                source=image, conf=0.001, iou=0.50, max_det=300, imgsz=640,
                device=str(self.device), verbose=False, save=False,
            )[0]
            rows = []
            if result.boxes is not None:
                for box, score, cls in zip(
                    result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(),
                    result.boxes.cls.cpu().tolist(),
                ):
                    if int(cls) == 0:
                        rows.append(EvaluationPrediction(sample.image_id, box, float(score)))
            return rows, None
        from forestpersons.dinov3_detector import decode_fcos_predictions
        from forestpersons.dinov3_lora import extract_lora_multilayer_patch_features
        from forestpersons.mvr_postprocessing import decode_raw_candidate_arrays
        features, info = extract_lora_multilayer_patch_features(
            image, self.processor, self.backbone, self.device,
            short_side=self.short_side, layer_indices=(3, 6, 9, 12),
            canonical_final_layer=bool(
                self.checkpoint["training_config"].get("canonical_final_layer", False)
            ),
        )
        logits, raw_box, center = self.head(features)
        raw = decode_raw_candidate_arrays(logits, raw_box, center, info, stride=16)
        decoded = decode_fcos_predictions(
            logits.detach().cpu(), raw_box.detach().cpu(), center.detach().cpu(), info,
            conf_threshold=0.001, nms_threshold=0.50, topk=300,
        )
        rows = [EvaluationPrediction(
            sample.image_id, [float(value) for value in item["box"]],
            float(item["confidence"]),
        ) for item in decoded]
        raw_best = best_iou_per_ground_truth(sample.ground_truth, raw["boxes"])
        return rows, {
            "ground_truth": len(raw_best),
            "iou50_coverage": sum(value >= 0.50 for value in raw_best),
            "iou75_coverage": sum(value >= 0.75 for value in raw_best),
            "best_ious": raw_best,
        }


def run_split(
    predictor: Predictor, samples: list[Sample], config: CorruptionConfig,
) -> tuple[dict[int, list[EvaluationPrediction]], dict[str, Any]]:
    predictions: dict[int, list[EvaluationPrediction]] = {}
    transform_times: list[float] = []
    inference_times: list[float] = []
    raw_totals = {"ground_truth": 0, "iou50_coverage": 0, "iou75_coverage": 0, "best_ious": []}
    peak = 0
    with torch.inference_mode():
        for index, sample in enumerate(samples, 1):
            with Image.open(sample.image_path) as opened:
                started = time.perf_counter()
                transformed = apply_corruption(
                    opened, config, sample_key=sample.file_name, modality=predictor.modality,
                )
                transform_times.append(time.perf_counter() - started)
            started = time.perf_counter()
            rows, raw = predictor.predict(transformed, sample)
            if predictor.device.type == "mps":
                torch.mps.synchronize()
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
            inference_times.append(time.perf_counter() - started)
            predictions[sample.image_id] = rows
            if raw is not None:
                for key in ("ground_truth", "iou50_coverage", "iou75_coverage"):
                    raw_totals[key] += int(raw[key])
                raw_totals["best_ious"].extend(raw["best_ious"])
            if index % 100 == 0 or index == len(samples):
                print(f"{predictor.model} {config_id(config)} {index}/{len(samples)}", flush=True)
    timing = {
        "transform_median_ms": 1000 * statistics.median(transform_times),
        "transform_p95_ms": 1000 * float(np.quantile(transform_times, 0.95)),
        "inference_median_ms": 1000 * statistics.median(inference_times),
        "inference_p95_ms": 1000 * float(np.quantile(inference_times, 0.95)),
        "peak_mps_driver_bytes": peak if predictor.device.type == "mps" else None,
    }
    if predictor.raw_supported:
        count = raw_totals["ground_truth"]
        values = raw_totals.pop("best_ious")
        timing["raw_candidate_diagnostics"] = {
            **raw_totals,
            "iou50_fraction": raw_totals["iou50_coverage"] / count if count else None,
            "iou75_fraction": raw_totals["iou75_coverage"] / count if count else None,
            "best_iou_median": float(np.median(values)) if values else None,
        }
    else:
        timing["raw_candidate_diagnostics"] = None
    return predictions, timing


def metrics(
    gt: dict[int, list[EvaluationGroundTruth]], image_ids: list[int],
    predictions: dict[int, list[EvaluationPrediction]], fixed_threshold: float,
    recalibrated_threshold: float,
) -> dict[str, Any]:
    flat_gt = [item for image_id in image_ids for item in gt[image_id]]
    flat_predictions = [item for image_id in image_ids for item in predictions.get(image_id, [])]
    coco = evaluate_coco_style(flat_gt, flat_predictions, image_ids)
    fixed = evaluate_custom_metrics(gt, predictions, image_ids, fixed_threshold, 0.50)
    recalibrated = evaluate_custom_metrics(gt, predictions, image_ids, recalibrated_threshold, 0.50)
    return {
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"],
        "fixed_threshold": fixed_threshold, "fixed_operating": fixed,
        "recalibrated_threshold": recalibrated_threshold,
        "recalibrated_operating": recalibrated,
        "fixed_subgroups": subgroup_recall(gt, predictions, image_ids, fixed_threshold),
        "post_nms_candidate_diagnostics": candidate_diagnostics(gt, predictions, image_ids),
    }


def draw_gallery(
    output_dir: Path, sample: Sample, configs: tuple[CorruptionConfig, ...],
    predictions: dict[str, dict[int, list[EvaluationPrediction]]], threshold: float,
    modality: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(sample.image_path) as opened:
        for config in configs:
            transformed = apply_corruption(
                opened, config, sample_key=sample.file_name, modality=modality,
            ).convert("RGB")
            draw = ImageDraw.Draw(transformed)
            for gt in sample.ground_truth:
                draw.rectangle(gt.box, outline=(0, 255, 0), width=3)
            for prediction in predictions[config_id(config)].get(sample.image_id, []):
                if prediction.confidence >= threshold:
                    draw.rectangle(prediction.box, outline=(255, 0, 0), width=2)
                    draw.text((prediction.box[0], prediction.box[1]), f"{prediction.confidence:.2f}", fill=(255, 255, 0))
            transformed.save(output_dir / f"{config_id(config)}.jpg", quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("rgb", "thermal"), required=True)
    parser.add_argument("--model", choices=("frozen", "lora", "yolo"), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path)
    parser.add_argument("--evaluation-manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fixed-threshold", type=float, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--gallery-image-index", type=int, default=0)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    if args.dataset == "rgb":
        if args.calibration_manifest is None or args.evaluation_manifest is None:
            raise ValueError("RGB evaluation requires calibration and evaluation manifests")
        calibration = load_rgb(args.dataset_root, args.calibration_manifest)
        evaluation = load_rgb(args.dataset_root, args.evaluation_manifest)
        configs = PRIMARY_RGB_CONFIGS
    else:
        calibration = load_thermal(args.dataset_root, "calibration")
        evaluation = load_thermal(args.dataset_root, "val")
        configs = PRIMARY_THERMAL_CONFIGS
    validate_isolation(calibration, evaluation)
    if args.max_images is not None:
        calibration = calibration[: args.max_images]
        evaluation = evaluation[: args.max_images]
    if not all(sample.image_path.is_file() for sample in calibration + evaluation):
        raise FileNotFoundError("One or more selected images are missing")
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    tracker = ExperimentTracker.start(wandb_config_from_args(args), config={
        "phase": "16A.12", "dataset": args.dataset, "model": args.model,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "fixed_clean_threshold": args.fixed_threshold,
        "calibration_images": len(calibration), "evaluation_images": len(evaluation),
        "corruptions": [config_dict(config) for config in configs],
        "fp_budget": FP_BUDGET, "candidate_floor": 0.001,
        "nms_iou": 0.50, "topk": 300,
        "media_uploads": False, "prediction_uploads": False,
    }, job_type="evaluation")
    predictor = Predictor(args.model, args.checkpoint, device, args.dataset)
    cal_gt, cal_ids = maps(calibration)
    eval_gt, eval_ids = maps(evaluation)
    results: dict[str, Any] = {}
    eval_predictions: dict[str, dict[int, list[EvaluationPrediction]]] = {}
    for config in configs:
        name = config_id(config)
        cal_predictions, cal_timing = run_split(predictor, calibration, config)
        sweep = evaluate_confidence_sweep(
            cal_gt, cal_predictions, cal_ids, THRESHOLDS, 0.50, (FP_BUDGET,),
        )
        selected = sweep["matched_false_positive_budgets"][str(FP_BUDGET)]
        if selected is None:
            raise RuntimeError(f"No calibration threshold satisfies FP budget for {name}")
        threshold = float(selected["confidence_threshold"])
        eval_rows, eval_timing = run_split(predictor, evaluation, config)
        eval_predictions[name] = eval_rows
        result = {
            "config": config_dict(config),
            "calibration_selected": selected,
            "calibration_timing": cal_timing,
            "evaluation_timing": eval_timing,
            "evaluation": metrics(
                eval_gt, eval_ids, eval_rows, args.fixed_threshold, threshold,
            ),
        }
        results[name] = result
        flat = [item for image_id in eval_ids for item in eval_rows.get(image_id, [])]
        serialize_predictions(args.output_dir / f"{name}_val_predictions_coco.json.gz", flat)
        tracker.log({
            f"{name}/AP": result["evaluation"]["AP"],
            f"{name}/AP75": result["evaluation"]["AP75"],
            f"{name}/fixed_recall": result["evaluation"]["fixed_operating"]["overall"]["recall"],
            f"{name}/fixed_FP_per_image": result["evaluation"]["fixed_operating"]["false_positives_per_image"],
        })
    clean = results[config_id(configs[0])]
    clean_metrics = clean["evaluation"]
    clean_matches = matched_annotation_ids(
        eval_gt, eval_predictions[config_id(configs[0])], eval_ids, args.fixed_threshold,
    )
    for name, result in results.items():
        current = result["evaluation"]
        current_matches = matched_annotation_ids(
            eval_gt, eval_predictions[name], eval_ids, args.fixed_threshold,
        )
        current["retention"] = {
            metric: performance_retention(clean_metrics[metric], current[metric])
            for metric in ("AP", "AP50", "AP75", "AR100")
        }
        current["fixed_recall_retention"] = performance_retention(
            clean_metrics["fixed_operating"]["overall"]["recall"],
            current["fixed_operating"]["overall"]["recall"],
        )
        current["recovered_vs_clean"] = len(current_matches - clean_matches)
        current["lost_vs_clean"] = len(clean_matches - current_matches)
    gallery_index = min(max(args.gallery_image_index, 0), len(evaluation) - 1)
    draw_gallery(
        args.output_dir / "gallery", evaluation[gallery_index], configs,
        eval_predictions, args.fixed_threshold, args.dataset,
    )
    table_columns = (
        "configuration", "family", "severity", "AP", "AP50", "AP75", "AR100",
        "fixed_recall", "fixed_R20", "fixed_R40", "fixed_FP_per_image",
        "recalibrated_threshold", "recalibrated_recall", "recalibrated_FP_per_image",
        "AP_retention", "AP75_retention", "lost_vs_clean", "recovered_vs_clean",
        "transform_median_ms", "inference_median_ms",
    )
    table_rows = []
    csv_rows = []
    for name, result in results.items():
        evaluation_result = result["evaluation"]
        fixed = evaluation_result["fixed_operating"]
        recalibrated = evaluation_result["recalibrated_operating"]
        row = {
            "configuration": name, "family": result["config"]["family"],
            "severity": result["config"]["severity"], "AP": evaluation_result["AP"],
            "AP50": evaluation_result["AP50"], "AP75": evaluation_result["AP75"],
            "AR100": evaluation_result["AR100"],
            "fixed_recall": fixed["overall"]["recall"],
            "fixed_R20": fixed["by_visibility"].get("20", {}).get("recall"),
            "fixed_R40": fixed["by_visibility"].get("40", {}).get("recall"),
            "fixed_FP_per_image": fixed["false_positives_per_image"],
            "recalibrated_threshold": evaluation_result["recalibrated_threshold"],
            "recalibrated_recall": recalibrated["overall"]["recall"],
            "recalibrated_FP_per_image": recalibrated["false_positives_per_image"],
            "AP_retention": evaluation_result["retention"]["AP"]["retention"],
            "AP75_retention": evaluation_result["retention"]["AP75"]["retention"],
            "lost_vs_clean": evaluation_result["lost_vs_clean"],
            "recovered_vs_clean": evaluation_result["recovered_vs_clean"],
            "transform_median_ms": result["evaluation_timing"]["transform_median_ms"],
            "inference_median_ms": result["evaluation_timing"]["inference_median_ms"],
        }
        csv_rows.append(row)
        table_rows.append([row[key] for key in table_columns])
    table = tracker.log_table("robustness_comparison", columns=table_columns, rows=table_rows)
    for key, title in (
        ("AP", "AP by corruption"), ("AP75", "AP75 by corruption"),
        ("fixed_recall", "Fixed-threshold recall by corruption"),
        ("fixed_FP_per_image", "Fixed-threshold FP/image by corruption"),
        ("AP_retention", "AP retention by corruption"),
        ("fixed_R20", "Visibility-20 recall by corruption"),
        ("fixed_R40", "Visibility-40 recall by corruption"),
        ("transform_median_ms", "Corruption overhead (ms/image)"),
    ):
        tracker.log_native_bar(key, table, label="configuration", value=key, title=title)
    summary = {
        "status": "completed_bounded_primary_matrix",
        "dataset": args.dataset, "model": args.model, "device": str(device),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "fixed_threshold": args.fixed_threshold,
        "calibration_images": len(calibration), "evaluation_images": len(evaluation),
        "calibration_manifest": str(args.calibration_manifest.resolve()) if args.calibration_manifest else "annotations/calibration.json",
        "evaluation_manifest": str(args.evaluation_manifest.resolve()) if args.evaluation_manifest else "annotations/val.json",
        "calibration_evaluation_isolated": True,
        "results": results, "wandb_run_id": tracker.run_id, "wandb_url": tracker.run_url,
        "limitations": [
            "Synthetic corruptions are bounded digital stress tests, not calibrated real-world environmental models.",
            "YOLO raw pre-NMS candidate tensors are unavailable through the maintained inference API.",
            "No corrupted evaluation image influenced corruption selection or model weights.",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=table_columns, lineterminator="\n")
        writer.writeheader(); writer.writerows(csv_rows)
    tracker.update_summary({
        "configurations": len(results), "clean_AP": clean_metrics["AP"],
        "clean_AP75": clean_metrics["AP75"], "tables": 1, "native_charts": 8,
    })
    print(json.dumps({"summary": str(args.output_dir / "summary.json"), "wandb_url": tracker.run_url}, indent=2))
    tracker.finish()


if __name__ == "__main__":
    main()
