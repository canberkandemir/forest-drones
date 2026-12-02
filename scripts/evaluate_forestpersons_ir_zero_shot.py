#!/usr/bin/env python3
"""Evaluate an unchanged RGB-trained detector on bounded ForestPersonsIR thermal data."""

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
from PIL import Image
import torch

from forestpersons.detection import box_iou
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.thermal_preprocessing import (
    add_thermal_preprocessing_arguments,
    config_dict as thermal_preprocessing_dict,
    config_from_args as thermal_preprocessing_from_args,
    preprocess_thermal,
)
from forestpersons.thermal_generalization import (
    evaluate_per_sequence,
    macro_operating_summary,
    protocol_metadata,
)


THRESHOLDS = (0.001, 0.005) + tuple(value / 100 for value in range(1, 101))


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    """Return a two-sided Wilson score interval for a binomial proportion."""

    if total <= 0:
        return None
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = z * (
        proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
    ) ** 0.5 / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def add_recall_intervals(metrics: dict[str, Any]) -> None:
    overall = metrics.get("overall", {})
    overall["recall_wilson95"] = wilson_interval(
        int(overall.get("true_positives", 0)), int(overall.get("ground_truth", 0)),
    )
    for subgroup in metrics.get("by_visibility", {}).values():
        subgroup["recall_wilson95"] = wilson_interval(
            int(subgroup.get("true_positives", 0)), int(subgroup.get("ground_truth", 0)),
        )


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(root: Path, split: str) -> tuple[list[dict[str, Any]], dict[int, list[EvaluationGroundTruth]]]:
    coco = json.loads((root / "annotations" / f"{split}.json").read_text(encoding="utf-8"))
    ground_truth: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for annotation in coco["annotations"]:
        x, y, width, height = map(float, annotation["bbox"])
        ground_truth[int(annotation["image_id"])].append(EvaluationGroundTruth(
            image_id=int(annotation["image_id"]), annotation_id=int(annotation["id"]),
            box=[x, y, x + width, y + height],
            visibility_level=int(annotation["visibility_level"]), pose=str(annotation["pose"]),
        ))
    return coco["images"], ground_truth


def pose_metrics(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]], threshold: float,
) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"gt": 0, "tp": 0})
    for image_id, annotations in ground_truth.items():
        for annotation in annotations:
            counts[str(annotation.pose)]["gt"] += 1
        unmatched = set(range(len(annotations)))
        ranked = sorted(
            (item for item in predictions.get(image_id, []) if item.confidence >= threshold),
            key=lambda item: item.confidence, reverse=True,
        )
        for prediction in ranked:
            best = max(unmatched, key=lambda index: box_iou(prediction.box, annotations[index].box), default=None)
            if best is not None and box_iou(prediction.box, annotations[best].box) >= 0.50:
                counts[str(annotations[best].pose)]["tp"] += 1
                unmatched.remove(best)
    return {
        pose: {
            **value,
            "recall": value["tp"] / value["gt"] if value["gt"] else 0.0,
            "recall_wilson95": wilson_interval(value["tp"], value["gt"]),
        }
        for pose, value in sorted(counts.items())
    }


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--detector",
        choices=("yolo11s", "dinov3_mvr", "dinov3_online_mvr"),
        required=True,
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--training-manifest", type=Path,
        help="Optional provenance manifest for an adapted checkpoint",
    )
    parser.add_argument(
        "--protocol-id",
        help="Immutable evaluation-protocol identifier recorded in outputs and W&B",
    )
    parser.add_argument(
        "--protocol-sha256",
        help="SHA-256 of the immutable protocol document",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument(
        "--evaluation-label", default="rgb_to_thermal_zero_shot",
        help="Explicit provenance label, for example thermal_finetuned",
    )
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument(
        "--export-raw-candidates",
        action="store_true",
        help="Save pre-floor FCOS boxes plus class/centerness probabilities locally",
    )
    parser.add_argument(
        "--export-raw-candidates-all-grid",
        action="store_true",
        help="Preserve invalid grid boxes too, enabling exact canonical top-k replay",
    )
    parser.add_argument(
        "--test-only", action="store_true",
        help="Evaluate annotations/test.json once using --fixed-threshold; never calibrate",
    )
    parser.add_argument(
        "--fixed-threshold", type=float,
        help="Predeclared confidence threshold required by --test-only",
    )
    parser.add_argument(
        "--calibration-only",
        action="store_true",
        help="Evaluate calibration100 only for development checkpoint selection.",
    )
    parser.add_argument(
        "--historical-threshold", type=float,
        help="Optional preserved threshold reported alongside recalibration on val.",
    )
    add_thermal_preprocessing_arguments(parser)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    thermal_preprocessing = thermal_preprocessing_from_args(args)
    phase_protocol = protocol_metadata(args.protocol_id, args.protocol_sha256)
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    audit = json.loads((args.dataset_root / "audit.json").read_text(encoding="utf-8"))
    expected_status = "validated_locked_independent_test" if args.test_only else "validated"
    if audit.get("status") != expected_status:
        raise ValueError("ForestPersonsIR pilot dataset has not passed validation")
    if args.test_only and args.fixed_threshold is None:
        raise ValueError("--test-only requires --fixed-threshold")
    if not args.test_only and args.fixed_threshold is not None:
        raise ValueError("--fixed-threshold is only valid with --test-only")
    if args.test_only and args.calibration_only:
        raise ValueError("--test-only and --calibration-only are mutually exclusive")
    if args.export_raw_candidates and args.detector == "yolo11s":
        raise ValueError("raw FCOS candidate export is unavailable for YOLO")
    if args.export_raw_candidates_all_grid:
        args.export_raw_candidates = True
    if args.export_raw_candidates_all_grid and args.detector == "yolo11s":
        raise ValueError("all-grid raw FCOS candidate export is unavailable for YOLO")
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    online_checkpoint_metadata: dict[str, Any] = {}
    if args.detector == "dinov3_online_mvr":
        checkpoint_metadata = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        online_checkpoint_metadata = {
            "arm": checkpoint_metadata.get("arm"),
            "backbone_model_id": checkpoint_metadata.get("backbone_model_id"),
            "head": checkpoint_metadata.get("head"),
            "lora_config": checkpoint_metadata.get("lora_config"),
            "training_config": checkpoint_metadata.get("training_config"),
            "parameter_summary": checkpoint_metadata.get("parameter_summary"),
            "training_manifest": checkpoint_metadata.get("manifest"),
            "training_manifest_sha256": checkpoint_metadata.get("manifest_sha256"),
            "training_samples": checkpoint_metadata.get("training_samples"),
        }
    training_manifest_metadata = None
    if args.training_manifest is not None:
        manifest_data = json.loads(args.training_manifest.read_text(encoding="utf-8"))
        training_manifest_metadata = {
            "path": str(args.training_manifest.resolve()),
            "sha256": digest(args.training_manifest),
            "images": len(manifest_data["images"]),
        }
    tracker = ExperimentTracker.start(wandb_config_from_args(args), config={
        "experiment": f"forestpersons_ir_{args.evaluation_label}",
        "dataset": "etri/ForestPersonsIR",
        "dataset_revision": audit["revision"],
        "dataset_audit_sha256": digest(args.dataset_root / "audit.json"),
        "dataset_counts": {k: v["count"] for k, v in audit["selection"].items()},
        "dataset_sequences": {k: v.get("sequences", []) for k, v in audit["selection"].items()},
        "detector": args.detector,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest(args.checkpoint),
        "seed": args.seed,
        "preprocessing": thermal_preprocessing_dict(thermal_preprocessing),
        "short_side": args.short_side,
        "yolo_imgsz": args.yolo_imgsz,
        "candidate_floor": 0.001,
        "nms_iou": 0.50,
        "export_raw_candidates": args.export_raw_candidates,
        "export_raw_candidates_all_grid": args.export_raw_candidates_all_grid,
        "online_checkpoint_metadata": online_checkpoint_metadata,
        "training_manifest": training_manifest_metadata,
        **phase_protocol,
        "threshold_selection": (
            f"locked external calibration100 threshold={args.fixed_threshold}; no test tuning"
            if args.test_only else "calibration100 only; FP/image <=0.425"
        ),
    }, job_type="evaluation")

    if args.detector == "yolo11s":
        from ultralytics import YOLO
        model = YOLO(args.checkpoint)
        predictor = None
    elif args.detector == "dinov3_mvr":
        from forestpersons.dinov3_detector import (
            DINOv3MVRFCOSHead, DINOv3NNUNetMVRFCOSHead, DINOv3UNetMVRFCOSHead,
            decode_fcos_predictions,
            extract_mvr_and_final_patch_features, load_dinov3,
        )
        processor, backbone = load_dinov3(device)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        arm = checkpoint.get("arm")
        if arm not in {"mvr", "unet", "nnunet"}:
            raise ValueError("Expected a Full-MVR or U-Net decoder checkpoint")
        head = {
            "mvr": DINOv3MVRFCOSHead,
            "unet": DINOv3UNetMVRFCOSHead,
            "nnunet": DINOv3NNUNetMVRFCOSHead,
        }[arm]().to(device)
        head.load_state_dict(checkpoint["model_state"], strict=True); head.eval(); backbone.eval()
        def extract_features(image: Image.Image):
            intermediate, final, info = extract_mvr_and_final_patch_features(
                image, processor, backbone, device,
                short_side=args.short_side, layer_indices=(3, 6, 9),
            )
            return torch.cat((intermediate, final.unsqueeze(0)), dim=0), info

        predictor = (head, decode_fcos_predictions, extract_features, 8 if arm in {"unet", "nnunet"} else 16)
        model = None
    else:
        from forestpersons.dinov3_detector import DINOv3MVRFCOSHead, decode_fcos_predictions, load_dinov3
        from forestpersons.dinov3_lora import (
            LoRAConfig,
            extract_lora_multilayer_patch_features,
            load_dinov3_with_lora,
            load_lora_state_dict,
        )

        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if checkpoint.get("experiment") != "frozen_vs_lora_full_mvr":
            raise ValueError("Expected an online frozen/LoRA Full-MVR checkpoint")
        arm = str(checkpoint.get("arm"))
        if arm == "lora":
            config_data = checkpoint["lora_config"]
            lora_config = LoRAConfig(
                rank=int(config_data["rank"]),
                alpha=float(config_data["alpha"]),
                dropout=float(config_data["dropout"]),
                target_suffixes=tuple(config_data["target_suffixes"]),
            )
            processor, backbone, _targets = load_dinov3_with_lora(
                device, lora_config, model_id=str(checkpoint["backbone_model_id"])
            )
            load_lora_state_dict(backbone, checkpoint["lora_state"])
        elif arm == "frozen":
            processor, backbone = load_dinov3(device)
        else:
            raise ValueError(f"Unsupported online MVR arm: {arm!r}")
        if checkpoint.get("head") != "mvr_fcos":
            raise ValueError("Online checkpoint does not contain a Full-MVR FCOS head")
        head = DINOv3MVRFCOSHead().to(device)
        head.load_state_dict(checkpoint["head_state"], strict=True)
        head.eval(); backbone.eval()
        canonical_final = bool(checkpoint["training_config"].get("canonical_final_layer", False))

        def extract_features(image: Image.Image):
            return extract_lora_multilayer_patch_features(
                image, processor, backbone, device,
                short_side=args.short_side,
                layer_indices=(3, 6, 9, 12),
                canonical_final_layer=canonical_final,
            )

        predictor = (head, decode_fcos_predictions, extract_features, 16)
        model = None

    all_results: dict[str, Any] = {}; split_predictions: dict[str, list[EvaluationPrediction]] = {}
    observed_memory = 0
    threshold = float(args.fixed_threshold) if args.test_only else None
    evaluation_splits = (
        ("test",) if args.test_only
        else (("calibration",) if args.calibration_only else ("calibration", "val"))
    )
    for split in evaluation_splits:
        images, gt = load_split(args.dataset_root, split)
        predictions: dict[int, list[EvaluationPrediction]] = defaultdict(list)
        raw_image_ids: list[int] = []
        raw_offsets = [0]
        raw_boxes: list[np.ndarray] = []
        raw_classes: list[np.ndarray] = []
        raw_centerness: list[np.ndarray] = []
        raw_flat_indices: list[np.ndarray] = []
        raw_valid_masks: list[np.ndarray] = []
        raw_nms_boxes: list[np.ndarray] = []
        timings = []
        preprocessing_timings = []
        with torch.inference_mode():
            for index, image_record in enumerate(images, 1):
                started = time.perf_counter()
                with Image.open(args.dataset_root / "images" / image_record["file_name"]) as opened:
                    preprocessing_started = time.perf_counter()
                    thermal = preprocess_thermal(opened, thermal_preprocessing)
                    preprocessing_timings.append(time.perf_counter() - preprocessing_started)
                if args.detector == "yolo11s":
                    result = model.predict(
                        source=np.asarray(thermal), conf=0.001, iou=0.50,
                        imgsz=args.yolo_imgsz, device=args.device, verbose=False,
                    )[0]
                    if result.boxes is not None:
                        for box in result.boxes:
                            if int(box.cls[0]) == 0:
                                predictions[int(image_record["id"])].append(EvaluationPrediction(
                                    int(image_record["id"]),
                                    [float(value) for value in box.xyxy[0].cpu().tolist()],
                                    float(box.conf[0]),
                                ))
                else:
                    head, decode, extract, stride = predictor
                    features, info = extract(thermal)
                    logits, raw_box, centerness = head(features)
                    if args.export_raw_candidates:
                        from forestpersons.mvr_postprocessing import decode_raw_candidate_arrays
                        raw = decode_raw_candidate_arrays(
                            logits, raw_box, centerness, info, stride=stride,
                            include_invalid=args.export_raw_candidates_all_grid,
                        )
                        raw_image_ids.append(int(image_record["id"]))
                        raw_boxes.append(raw["boxes"])
                        raw_classes.append(raw["class_scores"])
                        raw_centerness.append(raw["centerness_scores"])
                        raw_flat_indices.append(raw["flat_indices"])
                        if args.export_raw_candidates_all_grid:
                            raw_valid_masks.append(raw["valid_mask"])
                            raw_nms_boxes.append(raw["nms_boxes"])
                        raw_offsets.append(raw_offsets[-1] + len(raw["boxes"]))
                    decoded = decode(
                        logits.detach().cpu(), raw_box.detach().cpu(), centerness.detach().cpu(), info,
                        conf_threshold=0.001, nms_threshold=0.50, topk=300, stride=stride,
                    )
                    predictions[int(image_record["id"])] = [EvaluationPrediction(
                        int(image_record["id"]), [float(value) for value in item["box"]],
                        float(item["confidence"]),
                    ) for item in decoded]
                synchronize(device); timings.append(time.perf_counter() - started)
                if device.type == "mps":
                    observed_memory = max(observed_memory, int(torch.mps.driver_allocated_memory()))
                if index <= 3 or index % 100 == 0:
                    print(f"{args.detector} {split} {index}/{len(images)}", flush=True)
        image_ids = [int(item["id"]) for item in images]
        flat_gt = [item for image_id in image_ids for item in gt[image_id]]
        flat_predictions = [item for image_id in image_ids for item in predictions[image_id]]
        coco = evaluate_coco_style(flat_gt, flat_predictions, image_ids)
        all_results[split] = {
            "images": len(images), "ground_truth": len(flat_gt), "predictions": len(flat_predictions),
            "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"],
            "latency_median_seconds": statistics.median(timings),
            "latency_p95_seconds": float(np.quantile(timings, 0.95)),
            "preprocessing_latency_median_seconds": statistics.median(preprocessing_timings),
            "preprocessing_latency_p95_seconds": float(np.quantile(preprocessing_timings, 0.95)),
        }
        split_predictions[split] = flat_predictions
        if split == "calibration":
            sweep = evaluate_confidence_sweep(gt, predictions, image_ids, THRESHOLDS, 0.50, (0.425,))
            locked = sweep["matched_false_positive_budgets"]["0.425"]
            if locked is None:
                raise RuntimeError("No calibration threshold satisfies FP/image <=0.425")
            threshold = float(locked["confidence_threshold"])
            all_results[split]["selected_operating_point"] = locked
        else:
            assert threshold is not None
            operating = evaluate_custom_metrics(gt, predictions, image_ids, threshold, 0.50)
            add_recall_intervals(operating)
            all_results[split]["locked_operating_point"] = operating
            if args.historical_threshold is not None:
                historical = evaluate_custom_metrics(
                    gt, predictions, image_ids, args.historical_threshold, 0.50
                )
                add_recall_intervals(historical)
                all_results[split]["historical_threshold_operating"] = historical
            all_results[split]["recall_by_pose"] = pose_metrics(gt, predictions, threshold)
            all_results[split]["per_sequence"] = evaluate_per_sequence(
                images, gt, predictions, threshold,
            )
            all_results[split]["macro_sequence_operating"] = macro_operating_summary(
                all_results[split]["per_sequence"],
            )
        (args.output_dir / f"{split}_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(flat_predictions)) + "\n", encoding="utf-8"
        )
        if args.export_raw_candidates:
            raw_payload = dict(
                image_ids=np.asarray(raw_image_ids, dtype=np.int64),
                offsets=np.asarray(raw_offsets, dtype=np.int64),
                boxes=np.concatenate(raw_boxes, axis=0),
                class_scores=np.concatenate(raw_classes),
                centerness_scores=np.concatenate(raw_centerness),
                flat_indices=np.concatenate(raw_flat_indices),
            )
            if args.export_raw_candidates_all_grid:
                raw_payload["valid_mask"] = np.concatenate(raw_valid_masks)
                raw_payload["nms_boxes"] = np.concatenate(raw_nms_boxes)
            np.savez_compressed(
                args.output_dir / f"{split}_raw_candidates.npz", **raw_payload,
            )
            all_results[split]["raw_candidates"] = int(raw_offsets[-1])

    summary = {
        "status": f"completed_{args.evaluation_label}",
        "detector": args.detector,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest(args.checkpoint),
        "dataset_audit": str((args.dataset_root / "audit.json").resolve()),
        "preprocessing": thermal_preprocessing_dict(thermal_preprocessing),
        "device": str(device), "seed": args.seed,
        "threshold_from_calibration100": threshold,
        "test_only": args.test_only,
        "calibration_only": args.calibration_only,
        "observed_mps_driver_bytes": observed_memory if device.type == "mps" else None,
        **phase_protocol,
        "results": all_results,
        "wandb_url": getattr(tracker._run, "url", None),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tracker.log({"evaluation": all_results, "runtime": {"mps_driver_bytes": observed_memory}}, step=0)
    tracker.update_summary({"evaluation": all_results, "runtime": {"mps_driver_bytes": observed_memory}})
    print(json.dumps(summary, indent=2)); tracker.finish()


if __name__ == "__main__":
    main()
