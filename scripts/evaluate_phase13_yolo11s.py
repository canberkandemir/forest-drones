#!/usr/bin/env python3
"""Calibration-locked canonical evaluation for Phase 13 YOLO11s arms."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from forestpersons import ForestPersonsDataset
from forestpersons.evaluation import (
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.runtime import DEVICE_HELP, select_device


THRESHOLDS = (0.001, 0.005) + tuple(value / 100 for value in range(1, 101))
FP_BUDGETS = (0.15, 0.25, 0.35, 0.425)


def collect_manifest_samples(root: Path, manifest_path: Path) -> list[Any]:
    dataset = ForestPersonsDataset(root, split="val")
    by_file = {sample.file_name: sample for sample in dataset.samples}
    items = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    samples = [by_file[str(item["file_name"])] for item in items]
    if len(samples) != len({sample.file_name for sample in samples}):
        raise ValueError("Evaluation manifest contains duplicate images")
    return samples


def infer(model: Any, samples: list[Any], device: str) -> tuple[list[EvaluationPrediction], float]:
    predictions: list[EvaluationPrediction] = []
    elapsed = 0.0
    for sample in samples:
        started = time.perf_counter()
        result = model.predict(
            source=str(sample.image_path), conf=0.001, iou=0.50, max_det=300,
            imgsz=640, device=device, verbose=False, save=False,
        )[0]
        elapsed += time.perf_counter() - started
        boxes = result.boxes
        if boxes is None:
            continue
        for box, confidence, cls in zip(
            boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()
        ):
            if int(cls) != 0:
                continue
            predictions.append(
                EvaluationPrediction(
                    int(sample.image_id), [float(value) for value in box], float(confidence)
                )
            )
    return predictions, elapsed


def maps(samples: list[Any], predictions: list[EvaluationPrediction]):
    image_ids = [int(sample.image_id) for sample in samples]
    gt = {
        int(sample.image_id): annotations_to_eval_ground_truth(
            int(sample.image_id), sample.annotations
        )
        for sample in samples
    }
    pred = {image_id: [] for image_id in image_ids}
    for item in predictions:
        pred[int(item.image_id)].append(item)
    return gt, pred, image_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--device", default="auto", help=DEVICE_HELP)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    device = select_device(args.device)
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    calibration = collect_manifest_samples(args.root, args.calibration_manifest)
    evaluation = collect_manifest_samples(args.root, args.evaluation_manifest)
    if {item.file_name for item in calibration} & {item.file_name for item in evaluation}:
        raise ValueError("Calibration and evaluation images overlap")
    tracking = wandb_config_from_args(args)
    is_phase16a16 = tracking.group == "phase16a16_few_shot_completion"
    phase_name = "16A.16" if is_phase16a16 else 13
    phase_tag = "phase16a16" if is_phase16a16 else "phase13"
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode, project=tracking.project, entity=tracking.entity,
            run_name=tracking.run_name or f"phase13_yolo11s_b{args.budget}_evaluation",
            group=tracking.group or "phase13_few_shot_label_efficiency",
            tags=(*tracking.tags, phase_tag, "evaluation", "yolo11s"),
            directory=tracking.directory,
        ),
        config={
            "phase": phase_name, "model_family": "yolo11s", "training_images": args.budget,
            "checkpoint": str(args.checkpoint.resolve()), "fp_budget": args.fp_budget,
            "threshold_selection": "calibration200 only",
        },
        job_type="evaluation",
    )
    try:
        from ultralytics import YOLO, settings

        settings.update({"wandb": False})
        model = YOLO(str(args.checkpoint))
        cal_predictions, cal_seconds = infer(model, calibration, str(device))
        cal_gt, cal_pred, cal_ids = maps(calibration, cal_predictions)
        sweep = evaluate_confidence_sweep(
            cal_gt, cal_pred, cal_ids, THRESHOLDS, 0.50, FP_BUDGETS
        )
        selected = sweep["matched_false_positive_budgets"].get(str(args.fp_budget))
        if selected is None:
            raise RuntimeError("No calibration threshold satisfies the FP budget")
        eval_predictions, eval_seconds = infer(model, evaluation, str(device))
        eval_gt, eval_pred, eval_ids = maps(evaluation, eval_predictions)
        flat_gt = [item for rows in eval_gt.values() for item in rows]
        coco = evaluate_coco_style(flat_gt, eval_predictions, eval_ids)
        locked = evaluate_custom_metrics(
            eval_gt, eval_pred, eval_ids, float(selected["confidence_threshold"]), 0.50
        )
        row = {
            "model_family": "yolo11s", "training_images": args.budget,
            "checkpoint": str(args.checkpoint.resolve()),
            "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"],
            "confidence_threshold": selected["confidence_threshold"],
            "precision": locked["overall"]["precision"],
            "recall": locked["overall"]["recall"],
            "R20": locked["by_visibility"].get("20", {}).get("recall", 0.0),
            "R40": locked["by_visibility"].get("40", {}).get("recall", 0.0),
            "R70": locked["by_visibility"].get("70", {}).get("recall", 0.0),
            "R100": locked["by_visibility"].get("100", {}).get("recall", 0.0),
            "false_positives_per_image": locked["false_positives_per_image"],
            "true_positives": locked["overall"]["true_positives"],
            "false_positives": locked["overall"]["false_positives"],
            "false_negatives": locked["overall"]["false_negatives"],
            "calibration_fp_per_image": selected["false_positives_per_image"],
            "calibration_recall": selected["overall"]["recall"],
            "calibration_seconds_per_image": cal_seconds / len(calibration),
            "evaluation_seconds_per_image": eval_seconds / len(evaluation),
            "wandb_run_id": tracker.run_id, "wandb_run_url": tracker.run_url,
        }
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
        (args.output_dir / "calibration_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(cal_predictions)) + "\n"
        )
        (args.output_dir / "evaluation_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(eval_predictions)) + "\n"
        )
        tracker.log({"evaluation": row})
        tracker.update_summary({"evaluation": row})
        print(json.dumps(row, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
