#!/usr/bin/env python3
"""Calibrate and evaluate box-supervised U-Net detections on ForestPersonsIR."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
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
from forestpersons.segmentation import (
    BoxSupervisedThermalDataset,
    OriginalUNet,
    load_coco_split,
    mask_probabilities_to_detections,
    verify_split_sequences,
)


CONFIDENCE_THRESHOLDS = tuple(value / 100 for value in range(1, 101))
PROPOSAL_SETTINGS = ((0.30, 4), (0.30, 16), (0.50, 4), (0.50, 16), (0.70, 4), (0.70, 16))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def ground_truth(dataset_root: Path, split: str) -> tuple[list[int], dict[int, list[EvaluationGroundTruth]]]:
    data = load_coco_split(dataset_root, split)
    grouped: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for annotation in data["annotations"]:
        x, y, width, height = map(float, annotation["bbox"])
        grouped[int(annotation["image_id"])].append(
            EvaluationGroundTruth(
                image_id=int(annotation["image_id"]),
                annotation_id=int(annotation["id"]),
                box=[x, y, x + width, y + height],
                visibility_level=int(annotation["visibility_level"]),
                pose=str(annotation["pose"]),
            )
        )
    return [int(image["id"]) for image in data["images"]], grouped


def infer_probabilities(
    model: OriginalUNet,
    dataset: BoxSupervisedThermalDataset,
    device: torch.device,
) -> tuple[dict[int, np.ndarray], list[float], int]:
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    probabilities: dict[int, np.ndarray] = {}
    timings: list[float] = []
    peak_memory = 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            started = time.perf_counter()
            logits = model(batch["image"].to(device))
            values = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
            synchronize(device)
            timings.append(time.perf_counter() - started)
            probabilities[int(batch["image_id"].item())] = values.astype(np.float32)
            if device.type == "mps":
                peak_memory = max(peak_memory, int(torch.mps.driver_allocated_memory()))
    return probabilities, timings, peak_memory


def make_predictions(
    dataset: BoxSupervisedThermalDataset,
    probabilities: dict[int, np.ndarray],
    mask_threshold: float,
    minimum_area: int,
) -> dict[int, list[EvaluationPrediction]]:
    predictions: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for image_record in dataset.images:
        image_id = int(image_record["id"])
        detections = mask_probabilities_to_detections(
            probabilities[image_id],
            source_size=(int(image_record["width"]), int(image_record["height"])),
            mask_threshold=mask_threshold,
            minimum_area=minimum_area,
        )
        predictions[image_id] = [
            EvaluationPrediction(image_id, list(item["box"]), float(item["confidence"]))
            for item in detections
        ]
    return predictions


def pose_metrics(
    ground_truth_by_image: dict[int, list[EvaluationGroundTruth]],
    predictions_by_image: dict[int, list[EvaluationPrediction]],
    threshold: float,
) -> dict[str, dict[str, float | int]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"ground_truth": 0, "true_positives": 0})
    for image_id, annotations in ground_truth_by_image.items():
        for annotation in annotations:
            counts[str(annotation.pose)]["ground_truth"] += 1
        unmatched = set(range(len(annotations)))
        for prediction in sorted(
            (item for item in predictions_by_image.get(image_id, []) if item.confidence >= threshold),
            key=lambda item: item.confidence,
            reverse=True,
        ):
            best = max(
                unmatched,
                key=lambda index: box_iou(prediction.box, annotations[index].box),
                default=None,
            )
            if best is not None and box_iou(prediction.box, annotations[best].box) >= 0.50:
                counts[str(annotations[best].pose)]["true_positives"] += 1
                unmatched.remove(best)
    return {
        pose: {
            **values,
            "recall": values["true_positives"] / values["ground_truth"]
            if values["ground_truth"]
            else 0.0,
        }
        for pose, values in sorted(counts.items())
    }


def select_proposal_setting(
    dataset: BoxSupervisedThermalDataset,
    probabilities: dict[int, np.ndarray],
    gt: dict[int, list[EvaluationGroundTruth]],
    image_ids: list[int],
) -> tuple[dict[str, Any], dict[int, list[EvaluationPrediction]]]:
    candidates = []
    prediction_sets = {}
    for mask_threshold, minimum_area in PROPOSAL_SETTINGS:
        predictions = make_predictions(dataset, probabilities, mask_threshold, minimum_area)
        sweep = evaluate_confidence_sweep(
            gt,
            predictions,
            image_ids,
            CONFIDENCE_THRESHOLDS,
            iou_threshold=0.50,
            fp_budgets=(0.425,),
        )
        operating = sweep["matched_false_positive_budgets"]["0.425"]
        if operating is None:
            continue
        key = (mask_threshold, minimum_area)
        prediction_sets[key] = predictions
        candidates.append(
            {
                "mask_threshold": mask_threshold,
                "minimum_area": minimum_area,
                "operating_point": operating,
            }
        )
    if not candidates:
        raise RuntimeError("No calibration proposal setting met the FP/image budget")
    selected = max(
        candidates,
        key=lambda item: (
            item["operating_point"]["overall"]["recall"],
            -item["operating_point"]["false_positives_per_image"],
            item["mask_threshold"],
            -item["minimum_area"],
        ),
    )
    return selected, prediction_sets[(selected["mask_threshold"], selected["minimum_area"])]


def create_gallery(
    dataset_root: Path,
    dataset: BoxSupervisedThermalDataset,
    probabilities: dict[int, np.ndarray],
    gt: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    confidence_threshold: float,
    mask_threshold: float,
    output_dir: Path,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for image_record in dataset.images:
        image_id = int(image_record["id"])
        annotations = gt[image_id]
        selected = [item for item in predictions[image_id] if item.confidence >= confidence_threshold]
        matched_gt = set()
        matched_pred = set()
        for pred_index, prediction in enumerate(selected):
            available = [index for index in range(len(annotations)) if index not in matched_gt]
            best = max(available, key=lambda index: box_iou(prediction.box, annotations[index].box), default=None)
            if best is not None and box_iou(prediction.box, annotations[best].box) >= 0.50:
                matched_gt.add(best); matched_pred.add(pred_index)
        label = "correct"
        if len(matched_gt) < len(annotations): label = "miss"
        if len(matched_pred) < len(selected): label = "false_positive" if label == "correct" else "mixed"
        records.append((label, image_record, annotations, selected, matched_gt, matched_pred))

    chosen = []
    for label in ("correct", "miss", "false_positive", "mixed"):
        chosen.extend([item for item in records if item[0] == label][:3])
    manifest = []
    for index, (label, image_record, annotations, selected, matched_gt, matched_pred) in enumerate(chosen):
        image_id = int(image_record["id"])
        with Image.open(dataset_root / "images" / image_record["file_name"]) as opened:
            original = opened.convert("L").convert("RGB")
        ground_truth_panel = original.copy(); draw_gt = ImageDraw.Draw(ground_truth_panel)
        for annotation in annotations:
            draw_gt.rectangle(annotation.box, outline=(255, 0, 0), width=3)
        probability = probabilities[image_id]
        heat = np.zeros((*probability.shape, 3), dtype=np.uint8)
        heat[..., 0] = np.clip(probability * 255, 0, 255).astype(np.uint8)
        heat[..., 2] = np.clip((1.0 - probability) * 128, 0, 255).astype(np.uint8)
        heat_panel = Image.fromarray(heat).resize(original.size, Image.Resampling.BILINEAR)
        mask = (probability >= mask_threshold).astype(np.uint8) * 255
        detection_panel = Image.fromarray(mask, mode="L").convert("RGB").resize(
            original.size, Image.Resampling.NEAREST
        )
        draw_detection = ImageDraw.Draw(detection_panel)
        for pred_index, prediction in enumerate(selected):
            color = (0, 255, 0) if pred_index in matched_pred else (255, 165, 0)
            draw_detection.rectangle(prediction.box, outline=color, width=3)
            draw_detection.text((prediction.box[0], prediction.box[1]), f"{prediction.confidence:.2f}", fill=color)
        canvas = Image.new("RGB", (original.width * 4, original.height), "black")
        for panel_index, panel in enumerate((original, ground_truth_panel, heat_panel, detection_panel)):
            canvas.paste(panel, (panel_index * original.width, 0))
        output = output_dir / f"{index:02d}_{label}_image{image_id}.jpg"
        canvas.save(output, quality=90)
        manifest.append(
            {
                "image_id": image_id,
                "category": label,
                "ground_truth": len(annotations),
                "predictions": len(selected),
                "matched_ground_truth": len(matched_gt),
                "path": str(output),
            }
        )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seed", type=int, default=20261116)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    split_sequences = verify_split_sequences(args.dataset_root, ("train", "calibration", "val"))
    if any(
        sequence.split("_", 1)[0] in {"055", "076", "084"}
        for sequences in split_sequences.values()
        for sequence in sequences
    ):
        raise ValueError("Locked independent test sequence entered development evaluation")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "logxy_original_unet_box_supervised_v1":
        raise ValueError("Unsupported U-Net checkpoint format")
    device = torch.device(
        "mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu"
    )
    model_config = checkpoint["model"]
    model = OriginalUNet(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "forestpersons_ir_original_unet_box_supervised_evaluation",
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": digest(args.checkpoint),
            "supervision": "box-derived weak masks; no genuine segmentation GT",
            "proposal_settings": [list(item) for item in PROPOSAL_SETTINGS],
            "proposal_selection": "calibration100 highest recall under FP/image <=0.425",
            "evaluation": "locked development val600 only",
            "locked_test_sequences_excluded": ["055", "076", "084"],
            "split_sequences": split_sequences,
            "seed": args.seed,
            "device": str(device),
        },
        job_type="evaluation",
    )
    args.output_dir.mkdir(parents=True)
    image_size = tuple(checkpoint["preprocessing"]["image_size"])
    calibration_dataset = BoxSupervisedThermalDataset(args.dataset_root, "calibration", image_size)
    val_dataset = BoxSupervisedThermalDataset(args.dataset_root, "val", image_size)
    calibration_ids, calibration_gt = ground_truth(args.dataset_root, "calibration")
    val_ids, val_gt = ground_truth(args.dataset_root, "val")
    calibration_probabilities, calibration_timings, calibration_memory = infer_probabilities(
        model, calibration_dataset, device
    )
    selected, _ = select_proposal_setting(
        calibration_dataset, calibration_probabilities, calibration_gt, calibration_ids
    )
    confidence_threshold = float(selected["operating_point"]["confidence_threshold"])
    val_probabilities, val_timings, val_memory = infer_probabilities(model, val_dataset, device)
    val_predictions = make_predictions(
        val_dataset,
        val_probabilities,
        float(selected["mask_threshold"]),
        int(selected["minimum_area"]),
    )
    flat_gt = [item for image_id in val_ids for item in val_gt[image_id]]
    flat_predictions = [item for image_id in val_ids for item in val_predictions[image_id]]
    coco = evaluate_coco_style(flat_gt, flat_predictions, val_ids)
    operating = evaluate_custom_metrics(
        val_gt, val_predictions, val_ids, confidence_threshold, iou_threshold=0.50
    )
    poses = pose_metrics(val_gt, val_predictions, confidence_threshold)
    gallery = create_gallery(
        args.dataset_root,
        val_dataset,
        val_probabilities,
        val_gt,
        val_predictions,
        confidence_threshold,
        float(selected["mask_threshold"]),
        args.output_dir / "gallery",
    )
    summary = {
        "status": "completed_box_supervised_unet_development_evaluation",
        "scientific_label": "box-supervised original U-Net research baseline",
        "genuine_segmentation_ground_truth": False,
        "segmentation_metrics": "not available; weak-mask agreement is not person segmentation accuracy",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest(args.checkpoint),
        "calibration_selection": selected,
        "validation": {
            "images": len(val_ids),
            "ground_truth": len(flat_gt),
            "predictions": len(flat_predictions),
            "AP": coco["AP"],
            "AP50": coco["AP50"],
            "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"],
            "operating_point": operating,
            "recall_by_pose": poses,
        },
        "runtime": {
            "calibration_median_seconds": statistics.median(calibration_timings),
            "validation_median_seconds": statistics.median(val_timings),
            "validation_p95_seconds": float(np.quantile(val_timings, 0.95)),
            "peak_mps_driver_bytes": max(calibration_memory, val_memory),
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        },
        "gallery": gallery,
        "wandb_url": getattr(tracker._run, "url", None),
    }
    (args.output_dir / "val_predictions_coco.json").write_text(
        json.dumps(predictions_to_coco_results(flat_predictions)) + "\n", encoding="utf-8"
    )
    (args.output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    tracker.log({"evaluation": summary["validation"], "runtime": summary["runtime"]}, step=0)
    tracker.update_summary({"evaluation": summary["validation"], "runtime": summary["runtime"]})
    tracker.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
