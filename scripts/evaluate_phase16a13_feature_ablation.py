#!/usr/bin/env python3
"""Calibration-locked evaluation for Phase 16A.13 cached-feature arms."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou
from forestpersons.dinov3_detector import (
    DINOv3MVRFCOSHead,
    balanced_mvr_branch_dim,
    cache_path_for_file,
    decode_fcos_predictions,
    load_feature_cache,
    load_mvr_feature_cache,
    select_cached_mvr_layers,
)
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


THRESHOLDS = (0.001, 0.005) + tuple(value / 100 for value in range(1, 101))


def collect_samples(root: Path, split: str, manifest: Path) -> list[Any]:
    by_id = {
        int(sample.image_id): sample
        for sample in ForestPersonsDataset(root, split=split).samples
    }
    rows = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    samples = []
    for row in rows:
        sample = by_id[int(row["image_id"])]
        if sample.file_name != row["file_name"]:
            raise ValueError(f"Manifest mismatch for image {row['image_id']}")
        samples.append(sample)
    return samples


def _coverage(ground_truth: list[Any], predictions: list[EvaluationPrediction], iou: float) -> dict[str, Any]:
    by_image: dict[int | str, list[EvaluationPrediction]] = defaultdict(list)
    for prediction in predictions:
        by_image[prediction.image_id].append(prediction)
    covered = 0
    best: list[float] = []
    for target in ground_truth:
        value = max(
            (box_iou(target.box, prediction.box) for prediction in by_image[target.image_id]),
            default=0.0,
        )
        best.append(value)
        covered += int(value >= iou)
    return {
        "ground_truth": len(ground_truth),
        "covered": covered,
        "fraction": covered / len(ground_truth) if ground_truth else 0.0,
        "median_best_iou": statistics.median(best) if best else 0.0,
    }


def _size_recall(ground_truth: list[Any], predictions: list[EvaluationPrediction], threshold: float) -> dict[str, Any]:
    groups = {"small": [], "medium": [], "large": []}
    for target in ground_truth:
        width = max(0.0, float(target.box[2]) - float(target.box[0]))
        height = max(0.0, float(target.box[3]) - float(target.box[1]))
        area = width * height
        groups["small" if area < 32**2 else "medium" if area < 96**2 else "large"].append(target)
    selected = [prediction for prediction in predictions if prediction.confidence >= threshold]
    result = {}
    for name, targets in groups.items():
        covered = _coverage(targets, selected, 0.50)["covered"]
        result[name] = {
            "ground_truth": len(targets),
            "recall": covered / len(targets) if targets else 0.0,
        }
    return result


def predict(
    checkpoint_path: Path,
    samples: list[Any],
    final_cache: Path,
    mvr_cache: Path,
    device: torch.device,
) -> tuple[dict[str, Any], list[EvaluationPrediction], list[EvaluationPrediction]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    layers = tuple(int(value) for value in checkpoint.get("mvr_layers", (3, 6, 9, 12)))
    branch_dim = int(
        checkpoint.get("mvr_branch_dim")
        or balanced_mvr_branch_dim(len(layers))
    )
    model = DINOv3MVRFCOSHead(
        layer_count=len(layers), branch_dim=branch_dim
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    post: list[EvaluationPrediction] = []
    raw: list[EvaluationPrediction] = []
    seconds = 0.0
    peak = 0
    with torch.inference_mode():
        for sample in samples:
            final, info = load_feature_cache(cache_path_for_file(final_cache, sample.file_name))
            intermediate, mvr_info, cached_layers = load_mvr_feature_cache(
                cache_path_for_file(mvr_cache, sample.file_name)
            )
            if info != mvr_info:
                raise ValueError(f"Cache geometry mismatch for {sample.file_name}")
            features = select_cached_mvr_layers(
                intermediate, final, cached_layers, layers
            ).to(device)
            started = time.perf_counter()
            logits, boxes, centers = model(features)
            if device.type == "mps":
                torch.mps.synchronize()
                peak = max(peak, int(torch.mps.driver_allocated_memory()))
            seconds += time.perf_counter() - started
            outputs = (
                decode_fcos_predictions(logits.cpu(), boxes.cpu(), centers.cpu(), info,
                                        conf_threshold=0.001, nms_threshold=0.50, topk=300),
                decode_fcos_predictions(logits.cpu(), boxes.cpu(), centers.cpu(), info,
                                        conf_threshold=0.001, nms_threshold=1.00, topk=300),
            )
            for destination, decoded in zip((post, raw), outputs, strict=True):
                destination.extend(
                    EvaluationPrediction(
                        image_id=int(sample.image_id), box=list(item["box"]),
                        confidence=float(item["confidence"]),
                    )
                    for item in decoded
                )
    return {
        "layers": list(layers),
        "branch_dim": branch_dim,
        "parameter_counts": checkpoint.get("parameter_counts"),
        "training_seconds": checkpoint.get("runtime_seconds"),
        "training_peak_mps_bytes": checkpoint.get("peak_mps_driver_bytes"),
        "head_seconds_per_image": seconds / len(samples),
        "evaluation_peak_mps_bytes": peak,
    }, post, raw


def evaluate_arm(
    label: str,
    checkpoint: Path,
    calibration: list[Any],
    evaluation: list[Any],
    calibration_final: Path,
    calibration_mvr: Path,
    evaluation_final: Path,
    evaluation_mvr: Path,
    device: torch.device,
    fp_budget: float,
) -> tuple[dict[str, Any], list[EvaluationPrediction]]:
    provenance, cal_predictions, _ = predict(
        checkpoint, calibration, calibration_final, calibration_mvr, device
    )
    cal_gt = [
        target for sample in calibration
        for target in annotations_to_eval_ground_truth(int(sample.image_id), sample.annotations)
    ]
    cal_ids = [int(sample.image_id) for sample in calibration]
    cal_gt_map: dict[int, list[Any]] = defaultdict(list)
    cal_pred_map: dict[int, list[Any]] = defaultdict(list)
    for row in cal_gt: cal_gt_map[int(row.image_id)].append(row)
    for row in cal_predictions: cal_pred_map[int(row.image_id)].append(row)
    sweep = evaluate_confidence_sweep(
        cal_gt_map, cal_pred_map, cal_ids, THRESHOLDS, 0.50, (fp_budget,)
    )
    selected = sweep["matched_false_positive_budgets"][str(fp_budget)]
    if selected is None:
        raise RuntimeError(f"No threshold satisfies FP/image <= {fp_budget} for {label}")
    threshold = float(selected["confidence_threshold"])

    _, predictions, raw = predict(
        checkpoint, evaluation, evaluation_final, evaluation_mvr, device
    )
    ground_truth = [
        target for sample in evaluation
        for target in annotations_to_eval_ground_truth(int(sample.image_id), sample.annotations)
    ]
    image_ids = [int(sample.image_id) for sample in evaluation]
    gt_map: dict[int, list[Any]] = defaultdict(list)
    pred_map: dict[int, list[Any]] = defaultdict(list)
    for row in ground_truth: gt_map[int(row.image_id)].append(row)
    for row in predictions: pred_map[int(row.image_id)].append(row)
    coco = evaluate_coco_style(ground_truth, predictions, image_ids)
    operating = evaluate_custom_metrics(gt_map, pred_map, image_ids, threshold, 0.50)
    selected_predictions = [row for row in predictions if row.confidence >= threshold]
    result = {
        "label": label,
        "checkpoint": str(checkpoint.resolve()),
        **provenance,
        "images": len(image_ids),
        "ground_truth": len(ground_truth),
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"],
        "confidence_threshold": threshold,
        "calibration_fp_per_image": selected["false_positives_per_image"],
        "calibration_recall": selected["overall"]["recall"],
        "precision": operating["overall"]["precision"],
        "recall": operating["overall"]["recall"],
        "R20": operating["by_visibility"].get("20", {}).get("recall", 0.0),
        "R40": operating["by_visibility"].get("40", {}).get("recall", 0.0),
        "R70": operating["by_visibility"].get("70", {}).get("recall", 0.0),
        "R100": operating["by_visibility"].get("100", {}).get("recall", 0.0),
        "visibility_denominators": {
            key: value.get("ground_truth", 0) for key, value in operating["by_visibility"].items()
        },
        "false_positives_per_image": operating["false_positives_per_image"],
        "true_positives": operating["overall"]["true_positives"],
        "false_positives": operating["overall"]["false_positives"],
        "false_negatives": operating["overall"]["false_negatives"],
        "size_recall": _size_recall(ground_truth, predictions, threshold),
        "raw_top300_iou50": _coverage(ground_truth, raw, 0.50),
        "raw_top300_iou75": _coverage(ground_truth, raw, 0.75),
        "post_nms_iou50": _coverage(ground_truth, predictions, 0.50),
        "post_nms_iou75": _coverage(ground_truth, predictions, 0.75),
        "operating_iou75": _coverage(ground_truth, selected_predictions, 0.75),
    }
    return result, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-split", default="calibration")
    parser.add_argument("--evaluation-split", default="val")
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--calibration-final-cache", type=Path, required=True)
    parser.add_argument("--calibration-mvr-cache", type=Path, required=True)
    parser.add_argument("--evaluation-final-cache", type=Path, required=True)
    parser.add_argument("--evaluation-mvr-cache", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True, help="LABEL=CHECKPOINT")
    parser.add_argument("--dataset-label", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fp-budget", type=float, default=0.425)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    arms = []
    for value in args.arm:
        label, path = value.split("=", 1)
        arms.append((label, Path(path)))
    calibration = collect_samples(args.root, args.calibration_split, args.calibration_manifest)
    evaluation = collect_samples(args.root, args.evaluation_split, args.evaluation_manifest)
    if {row.file_name for row in calibration} & {row.file_name for row in evaluation}:
        raise ValueError("Calibration and evaluation manifests overlap")
    tracking = wandb_config_from_args(args)
    tracker = ExperimentTracker.start(
        WandbConfig(
            mode=tracking.mode, project=tracking.project, entity=tracking.entity,
            run_name=tracking.run_name or f"phase16a13_{args.dataset_label}_evaluation",
            group=tracking.group or "phase16a13_feature_representation_ablation",
            tags=(*tracking.tags, "phase16a13", "feature-representation", args.dataset_label),
            directory=tracking.directory, local_root=tracking.local_root,
            phase="phase16a13_feature_representation_ablation",
        ),
        config={
            "dataset": args.dataset_label, "fp_budget": args.fp_budget,
            "threshold_selection": "independent calibration only",
            "arms": [label for label, _ in arms],
        },
        job_type="evaluation",
    )
    args.output_dir.mkdir(parents=True)
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    results = []
    for label, checkpoint in arms:
        result, predictions = evaluate_arm(
            label, checkpoint, calibration, evaluation,
            args.calibration_final_cache, args.calibration_mvr_cache,
            args.evaluation_final_cache, args.evaluation_mvr_cache,
            device, args.fp_budget,
        )
        results.append(result)
        (args.output_dir / f"{label}_predictions.json").write_text(
            json.dumps(predictions_to_coco_results(predictions), indent=2) + "\n"
        )
        tracker.log({f"evaluation/{label}": result})
    columns = [
        "label", "layers", "AP", "AP50", "AP75", "AR100", "precision", "recall",
        "R20", "R40", "R70", "R100", "false_positives_per_image",
        "confidence_threshold", "calibration_fp_per_image", "head_seconds_per_image",
    ]
    rows = [[row.get(column) if column != "layers" else "+".join(map(str, row["layers"])) for column in columns] for row in results]
    table = tracker.log_table("feature_representation_benchmark", columns=columns, rows=rows)
    tracker.log_native_bar("ap_by_representation", table, label="label", value="AP", title="AP by feature representation")
    tracker.log_native_bar("ap75_by_representation", table, label="label", value="AP75", title="AP75 by feature representation")
    tracker.log_native_bar("r20_by_representation", table, label="label", value="R20", title="R20 by feature representation")
    tracker.update_summary({"arms": len(results), "best_AP": max(row["AP"] for row in results), "best_AP75": max(row["AP75"] for row in results)})
    tracker.finish()
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in results:
            writer.writerow({column: "+".join(map(str, row["layers"])) if column == "layers" else row.get(column) for column in columns})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
