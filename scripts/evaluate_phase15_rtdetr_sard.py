#!/usr/bin/env python3
"""Strict threshold-transfer evaluation of Phase 14 RT-DETR-L on SARD-200."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from forestpersons.evaluation import (
    EvaluationGroundTruth, EvaluationPrediction, evaluate_coco_style,
    evaluate_custom_metrics, predictions_to_coco_results,
)
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.phase15_datasets import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--source-threshold", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--imgsz", type=int, default=640)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    checkpoint_hash = sha256_file(args.checkpoint)
    if checkpoint_hash != args.expected_checkpoint_sha256:
        raise ValueError("RT-DETR checkpoint provenance hash mismatch")
    manifest_hash = sha256_file(args.manifest)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    images = manifest["images"]
    if len(images) != 200 or manifest["summary"]["person_annotations"] != 305:
        raise ValueError("Unexpected historical SARD pilot manifest")
    tracker = ExperimentTracker.start(wandb_config_from_args(args), config={
        "experiment": "phase15_rtdetr_sard_strict_transfer",
        "dataset": "SARD v1.0 mountains pilot200", "dataset_revision": manifest["source_revision"],
        "evaluation_manifest_sha256": manifest_hash, "model": "RT-DETR-L train400 Phase14",
        "checkpoint_sha256": checkpoint_hash, "source_training_dataset": "ForestPersons train400",
        "threshold": args.source_threshold, "threshold_source": "ForestPersons calibration200",
        "threshold_tuned_on_sard": False, "modality": "RGB", "input_size": args.imgsz,
        "candidate_floor": 0.001, "max_detections": 300,
        "postprocessing": "native RT-DETR query decoding; no added NMS",
        "visibility_labels": None,
    }, job_type="evaluation")
    try:
        from ultralytics import RTDETR, settings
        settings.update({"wandb": False})
        model = RTDETR(str(args.checkpoint))
        predictions: dict[int, list[EvaluationPrediction]] = defaultdict(list)
        elapsed = 0.0
        for index, image in enumerate(images, 1):
            started = time.perf_counter()
            result = model.predict(
                source=str(args.image_root / image["file_name"]), conf=0.001, max_det=300,
                imgsz=args.imgsz, device=args.device, verbose=False, save=False,
            )[0]
            elapsed += time.perf_counter() - started
            if result.boxes is not None:
                for box, score, cls in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()):
                    if int(cls) == 0:
                        predictions[int(image["image_id"])].append(EvaluationPrediction(
                            image_id=int(image["image_id"]), box=[float(v) for v in box], confidence=float(score),
                        ))
            if index <= 3 or index % 25 == 0:
                print(f"RT-DETR SARD {index}/{len(images)}", flush=True)
        gt: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
        for image in images:
            for annotation in image["person_annotations"]:
                gt[int(image["image_id"])].append(EvaluationGroundTruth(
                    image_id=int(image["image_id"]), annotation_id=int(annotation["annotation_id"]),
                    box=[float(v) for v in annotation["bbox_xyxy"]], visibility_level=None,
                ))
        ids = [int(image["image_id"]) for image in images]
        flat_gt = [item for image_id in ids for item in gt[image_id]]
        flat_predictions = [item for image_id in ids for item in predictions[image_id]]
        ranked = evaluate_coco_style(flat_gt, flat_predictions, ids)
        locked = evaluate_custom_metrics(gt, predictions, ids, args.source_threshold, 0.50)
        metrics = {
            "AP": ranked["AP"], "AP50": ranked["AP50"], "AP75": ranked["AP75"],
            "AR100": ranked["AR_by_max_dets"]["100"],
            "precision": locked["overall"]["precision"], "recall": locked["overall"]["recall"],
            "false_positives_per_image": locked["false_positives_per_image"],
            "true_positives": locked["overall"]["true_positives"],
            "false_positives": locked["overall"]["false_positives"],
            "false_negatives": locked["overall"]["false_negatives"],
            "threshold": args.source_threshold, "threshold_source": "ForestPersons calibration200",
            "seconds_per_image": elapsed / len(images), "visibility_metrics": None,
        }
        payload = {
            "dataset": "SARD v1.0 mountains pilot200", "manifest_sha256": manifest_hash,
            "checkpoint_sha256": checkpoint_hash, "metrics": metrics,
            "annotation_limitation": "No visibility labels; sequence-correlated frames; annotation exhaustiveness not independently audited.",
            "wandb_run_id": tracker.run_id, "wandb_url": tracker.run_url,
        }
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(flat_predictions)) + "\n", encoding="utf-8",
        )
        tracker.log({"evaluation": metrics}, step=0)
        tracker.update_summary({"evaluation": metrics})
        print(json.dumps(payload, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
