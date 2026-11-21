#!/usr/bin/env python3
"""Evaluate frozen ForestPersonsIR detectors on Song et al. POP."""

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

from forestpersons.evaluation import (
    EvaluationGroundTruth, EvaluationPrediction, evaluate_coco_style,
    evaluate_confidence_sweep, evaluate_custom_metrics, predictions_to_coco_results,
)
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.forestpersons_ir import thermal_to_rgb
from forestpersons.phase15_datasets import pop_filename_metadata, sha256_file


THRESHOLDS = (0.001, 0.005) + tuple(value / 100 for value in range(1, 101))


def load_split(root: Path, split: str):
    split_root = root / split
    coco = json.loads((split_root / "Annotations" / f"{split}.json").read_text(encoding="utf-8"))
    ground_truth: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for row in coco["annotations"]:
        x, y, w, h = map(float, row["bbox"])
        if w <= 0 or h <= 0:
            continue
        ground_truth[int(row["image_id"])].append(EvaluationGroundTruth(
            image_id=int(row["image_id"]), annotation_id=int(row["id"]), box=[x, y, x + w, y + h],
        ))
    return coco["images"], ground_truth, split_root / "JPEGImages"


def load_model(checkpoint_path: Path, device: torch.device):
    from forestpersons.dinov3_detector import DINOv3MVRFCOSHead, decode_fcos_predictions, load_dinov3
    from forestpersons.dinov3_lora import (
        LoRAConfig, extract_lora_multilayer_patch_features, load_dinov3_with_lora, load_lora_state_dict,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("experiment") != "frozen_vs_lora_full_mvr" or checkpoint.get("head") != "mvr_fcos":
        raise ValueError("Checkpoint is not a frozen/LoRA Full-MVR FCOS detector")
    arm = str(checkpoint["arm"])
    if arm == "lora":
        row = checkpoint["lora_config"]
        config = LoRAConfig(
            rank=int(row["rank"]), alpha=float(row["alpha"]), dropout=float(row["dropout"]),
            target_suffixes=tuple(row["target_suffixes"]),
        )
        processor, backbone, _ = load_dinov3_with_lora(device, config, model_id=checkpoint["backbone_model_id"])
        load_lora_state_dict(backbone, checkpoint["lora_state"])
    elif arm == "frozen":
        processor, backbone = load_dinov3(device)
    else:
        raise ValueError(f"Unsupported arm {arm!r}")
    head = DINOv3MVRFCOSHead().to(device)
    head.load_state_dict(checkpoint["head_state"], strict=True)
    head.eval(); backbone.eval()
    canonical_final = bool(checkpoint["training_config"].get("canonical_final_layer", False))

    def infer(image: Image.Image):
        features, info = extract_lora_multilayer_patch_features(
            image, processor, backbone, device, short_side=672,
            layer_indices=(3, 6, 9, 12), canonical_final_layer=canonical_final,
        )
        logits, boxes, centerness = head(features)
        return decode_fcos_predictions(
            logits.cpu(), boxes.cpu(), centerness.cpu(), info,
            conf_threshold=0.001, nms_threshold=0.50, topk=300, stride=16,
        )

    return arm, infer


def operating(gt, predictions, ids, threshold):
    result = evaluate_custom_metrics(gt, predictions, ids, threshold, 0.50)
    result["threshold"] = threshold
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-audit", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-threshold", type=float, required=True)
    parser.add_argument("--model-label", choices=("thermal_frozen_train1000", "thermal_lora_train3000"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--reuse-predictions-dir", type=Path,
        help="Recompute metrics from an earlier local prediction export without model inference.",
    )
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seed", type=int, default=20261120)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    audit = json.loads(args.dataset_audit.read_text(encoding="utf-8"))
    if not all(audit["splits"][split]["valid"] for split in ("val", "test")):
        raise ValueError("POP dataset audit is not valid")
    if not audit["scene_disjoint_target_calibration_and_test"]:
        raise ValueError("POP target calibration/test scenes are not disjoint")
    args.output_dir.mkdir(parents=True)
    checkpoint_hash = sha256_file(args.checkpoint)
    tracker = ExperimentTracker.start(wandb_config_from_args(args), config={
        "experiment": "phase15_pop_cross_dataset_generalization",
        "dataset": "Song et al. POP", "dataset_source": audit["official_source"],
        "dataset_archive_sha256": audit["archive_sha256"], "modality": "thermal",
        "model_label": args.model_label, "checkpoint_sha256": checkpoint_hash,
        "source_training_dataset": "ETRI ForestPersonsIR", "source_threshold": args.source_threshold,
        "source_threshold_protocol": "ForestPersonsIR calibration100 sequence056",
        "target_calibration_scenes": sorted(audit["splits"]["val"]["scenes"]),
        "target_test_scenes": sorted(audit["splits"]["test"]["scenes"]),
        "target_fp_budget": 0.425, "seed": args.seed,
        "preprocessing": "decode thermal JPEG; convert L; repeat to RGB; DINOv3 native normalization",
    }, job_type="evaluation")
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    if args.reuse_predictions_dir is None:
        arm, infer = load_model(args.checkpoint, device)
        reused_summary = None
    else:
        reused_summary = json.loads((args.reuse_predictions_dir / "summary.json").read_text(encoding="utf-8"))
        arm = str(reused_summary["arm"])
        infer = None
    summary: dict[str, Any] = {"model_label": args.model_label, "arm": arm, "checkpoint_sha256": checkpoint_hash, "splits": {}}
    split_payloads = {}
    peak_memory = 0
    with torch.inference_mode():
        for split in ("val", "test"):
            images, gt, image_root = load_split(args.dataset_root, split)
            predictions: dict[int, list[EvaluationPrediction]] = defaultdict(list)
            timings = []
            if args.reuse_predictions_dir is not None:
                saved = json.loads((args.reuse_predictions_dir / f"{split}_predictions_coco.json").read_text(encoding="utf-8"))
                for item in saved:
                    x, y, w, h = map(float, item["bbox"])
                    predictions[int(item["image_id"])].append(EvaluationPrediction(
                        image_id=int(item["image_id"]), box=[x, y, x + w, y + h], confidence=float(item["score"]),
                    ))
            else:
                for index, row in enumerate(images, 1):
                    started = time.perf_counter()
                    with Image.open(image_root / row["file_name"]) as opened:
                        image = thermal_to_rgb(opened)
                    decoded = infer(image)
                    predictions[int(row["id"])] = [EvaluationPrediction(
                        image_id=int(row["id"]), box=[float(v) for v in item["box"]], confidence=float(item["confidence"]),
                    ) for item in decoded]
                    if device.type == "mps":
                        torch.mps.synchronize(); peak_memory = max(peak_memory, int(torch.mps.driver_allocated_memory()))
                    timings.append(time.perf_counter() - started)
                    if index <= 3 or index % 100 == 0:
                        print(f"{args.model_label} {split} {index}/{len(images)}", flush=True)
            ids = [int(row["id"]) for row in images]
            flat_gt = [item for image_id in ids for item in gt[image_id]]
            flat_pred = [item for image_id in ids for item in predictions[image_id]]
            ranked = evaluate_coco_style(flat_gt, flat_pred, ids)
            row = {
                "images": len(images), "ground_truth": len(flat_gt), "predictions": len(flat_pred),
                "AP": ranked["AP"], "AP50": ranked["AP50"], "AP75": ranked["AP75"],
                "AR100": ranked["AR_by_max_dets"]["100"],
                "latency_median_seconds": (
                    reused_summary["splits"][split]["latency_median_seconds"]
                    if reused_summary is not None else statistics.median(timings)
                ),
                "latency_p95_seconds": (
                    reused_summary["splits"][split]["latency_p95_seconds"]
                    if reused_summary is not None else float(np.quantile(timings, 0.95))
                ),
                "source_threshold_operating": operating(gt, predictions, ids, args.source_threshold),
            }
            if split == "val":
                sweep = evaluate_confidence_sweep(gt, predictions, ids, THRESHOLDS, 0.50, (0.425,))
                selected = sweep["matched_false_positive_budgets"]["0.425"]
                if selected is None:
                    raise RuntimeError("No POP validation threshold satisfies FP/image <=0.425")
                target_threshold = float(selected["confidence_threshold"])
                row["target_calibration_selected"] = selected
                summary["target_threshold"] = target_threshold
            else:
                target_threshold = float(summary["target_threshold"])
                row["target_calibrated_operating"] = operating(gt, predictions, ids, target_threshold)
                row["per_scene_source_threshold"] = {}
                for scene in sorted({pop_filename_metadata(item["file_name"])["scene_id"] for item in images}):
                    scene_ids = [int(item["id"]) for item in images if pop_filename_metadata(item["file_name"])["scene_id"] == scene]
                    row["per_scene_source_threshold"][scene] = operating(gt, predictions, scene_ids, args.source_threshold)
            summary["splits"][split] = row
            split_payloads[split] = predictions_to_coco_results(flat_pred)
    summary["peak_mps_driver_bytes"] = (
        reused_summary.get("peak_mps_driver_bytes") if reused_summary is not None
        else (peak_memory if device.type == "mps" else None)
    )
    summary["reused_predictions_from"] = str(args.reuse_predictions_dir.resolve()) if args.reuse_predictions_dir else None
    summary["wandb_url"] = getattr(tracker._run, "url", None)
    for split, payload in split_payloads.items():
        (args.output_dir / f"{split}_predictions_coco.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tracker.log({"evaluation": summary["splits"], "runtime": {"peak_mps_driver_bytes": peak_memory}}, step=0)
    tracker.update_summary({"evaluation": summary["splits"], "runtime": {"peak_mps_driver_bytes": peak_memory}})
    tracker.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
