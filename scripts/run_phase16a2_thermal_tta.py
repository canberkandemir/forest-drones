#!/usr/bin/env python3
"""Run calibration-locked ForestPersonsIR multi-scale/flip TTA without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from forestpersons import ForestPersonsDataset
from forestpersons.detection import evaluate_image_matches
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.forestpersons_ir import sequence_name
from forestpersons.tta import TTAPrediction, validate_split_isolation
from scripts.run_phase16a1_forestpersons_tta import (
    CONFIGURATIONS,
    FP_BUDGET,
    PARAMETERS,
    SCALES,
    augmentation_name,
    fuse_cache,
    infer_dino,
    infer_yolo,
    localization_coverage,
    maps,
    matched_annotations,
    prediction_maps,
    run_model,
    sha256,
    size_recall,
)


def collect_thermal_samples(root: Path, manifest: Path) -> list[Any]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    split = str(payload["split"])
    dataset = ForestPersonsDataset(root, split=split)
    by_file = {sample.file_name: sample for sample in dataset.samples}
    samples = [by_file[str(row["file_name"])] for row in payload["images"]]
    if len(samples) != len({sample.file_name for sample in samples}):
        raise ValueError(f"Duplicate images in {manifest}")
    if not all(sample.image_path.is_file() for sample in samples):
        raise FileNotFoundError(f"Manifest {manifest} references missing images")
    expected_sequences = {str(value) for value in payload.get("sequences", [])}
    observed_sequences = {sequence_name(sample.file_name) for sample in samples}
    if expected_sequences and expected_sequences != observed_sequences:
        raise ValueError(
            f"Manifest sequence mismatch: expected {expected_sequences}, observed {observed_sequences}"
        )
    return samples


def validate_sequence_isolation(*splits: tuple[str, list[Any]]) -> dict[str, list[str]]:
    names: dict[str, set[str]] = {
        label: {sequence_name(sample.file_name) for sample in samples}
        for label, samples in splits
    }
    labels = list(names)
    for index, left in enumerate(labels):
        for right in labels[index + 1 :]:
            overlap = names[left] & names[right]
            if overlap:
                raise ValueError(f"Sequence leakage between {left} and {right}: {sorted(overlap)}")
    return {label: sorted(values) for label, values in names.items()}


def choose_final_configuration(summary: dict[str, Any]) -> str:
    """Select one final configuration from calibration-only evidence."""

    rows = [
        {"configuration": config, **choice}
        for config, choice in summary["selected"].items()
    ]
    return max(
        rows,
        key=lambda row: (
            row["recall"],
            row["R20"] + row["R40"],
            row["AP75"],
            row["precision"],
            -row["fp_per_image"],
        ),
    )["configuration"]


def operating_diagnostics(
    gt: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
    threshold: float,
    samples: list[Any],
) -> dict[str, Any]:
    ious: list[float] = []
    pose = {name: {"ground_truth": 0, "matched": 0} for name in ("standing", "lying", "sitting")}
    sequence_rows: dict[str, dict[str, int]] = {}
    sample_by_id = {int(sample.image_id): sample for sample in samples}
    for image_id in image_ids:
        ground = gt[image_id]
        selected = [
            {"box": item.box, "confidence": item.confidence}
            for item in predictions[image_id]
            if item.confidence >= threshold
        ]
        raw_ground = [
            {
                "box": item.box,
                "visibility_level": item.visibility_level,
                "pose": getattr(item, "pose", None),
            }
            for item in ground
        ]
        matches, _, _, overall, _ = evaluate_image_matches(raw_ground, selected, 0.50)
        matched = {int(item["gt_index"]): item for item in matches}
        ious.extend(float(item["iou"]) for item in matches)
        sequence = sequence_name(sample_by_id[image_id].file_name)
        row = sequence_rows.setdefault(
            sequence,
            {"images": 0, "ground_truth": 0, "matched": 0, "false_positives": 0},
        )
        row["images"] += 1
        row["ground_truth"] += len(ground)
        row["matched"] += len(matches)
        row["false_positives"] += int(overall["false_positives"])
        for gt_index, item in enumerate(ground):
            value = str(item.pose or "").lower()
            if value in pose:
                pose[value]["ground_truth"] += 1
                pose[value]["matched"] += int(gt_index in matched)
    for row in pose.values():
        row["recall"] = row["matched"] / row["ground_truth"] if row["ground_truth"] else None
    for row in sequence_rows.values():
        row["recall"] = row["matched"] / row["ground_truth"] if row["ground_truth"] else None
        row["false_positives_per_image"] = row["false_positives"] / row["images"]
    return {
        "matched_iou": {
            "count": len(ious),
            "mean": float(np.mean(ious)) if ious else None,
            "median": float(np.median(ious)) if ious else None,
            "p25": float(np.percentile(ious, 25)) if ious else None,
            "p75": float(np.percentile(ious, 75)) if ious else None,
        },
        "pose": pose,
        "sequence": sequence_rows,
    }


def evaluate_locked_test(
    label: str,
    summary: dict[str, Any],
    infer: Callable[[list[Any]], tuple[dict[str, dict[int, list[TTAPrediction]]], dict[str, Any]]],
    samples: list[Any],
    output_dir: Path,
    tracker: ExperimentTracker,
) -> dict[str, Any]:
    gt, image_ids = maps(samples)
    cache, metadata = infer(samples)
    configurations = ("A_baseline", choose_final_configuration(summary))
    results = []
    for config in dict.fromkeys(configurations):
        choice = summary["selected"][config]
        fused, fusion_seconds = fuse_cache(
            cache,
            image_ids,
            CONFIGURATIONS[config],
            choice["method"],
            choice["iou"],
        )
        flat, by_image = prediction_maps(fused, image_ids)
        coco = evaluate_coco_style(
            [item for image_id in image_ids for item in gt[image_id]], flat, image_ids
        )
        locked = evaluate_custom_metrics(gt, by_image, image_ids, choice["threshold"], 0.50)
        sources = [augmentation_name(scale, flip) for scale, flip in CONFIGURATIONS[config]]
        row = {
            "model": label,
            "configuration": config,
            "selection_source": "calibration100 only",
            "fusion_method": choice["method"],
            "fusion_iou": choice["iou"],
            "calibration_threshold": choice["threshold"],
            "AP": coco["AP"],
            "AP50": coco["AP50"],
            "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"],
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
            "iou75_gt_coverage": localization_coverage(gt, by_image, image_ids, choice["threshold"], 0.75),
            "size_recall": size_recall(gt, by_image, image_ids, choice["threshold"]),
            "seconds_per_image": sum(metadata["seconds_per_image"][name] for name in sources) + fusion_seconds,
            "peak_mps_driver_bytes": metadata["peak_mps_driver_bytes"],
            "diagnostics": operating_diagnostics(gt, by_image, image_ids, choice["threshold"], samples),
        }
        results.append(row)
        (output_dir / f"{config}_test1376_predictions_coco.json").write_text(
            json.dumps(predictions_to_coco_results(flat)) + "\n", encoding="utf-8"
        )
        tracker.log({f"test1376/{config}": row})
    payload = {
        "model": label,
        "final_configuration": choose_final_configuration(summary),
        "researcher_exposure": "historically examined; not pristine unseen",
        "results": results,
        "inference": metadata,
    }
    (output_dir / "test1376_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--frozen-checkpoint", type=Path, required=True)
    parser.add_argument("--lora-checkpoint", type=Path, required=True)
    parser.add_argument("--yolo-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("frozen", "lora", "yolo11s"), default=("frozen", "lora", "yolo11s"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use two images per split")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 16A.2 actual inference requires online W&B")

    calibration = collect_thermal_samples(args.development_root, args.calibration_manifest)
    evaluation = collect_thermal_samples(args.development_root, args.evaluation_manifest)
    test = collect_thermal_samples(args.test_root, args.test_manifest)
    if args.smoke:
        calibration, evaluation, test = calibration[:2], evaluation[:2], test[:2]
    validate_split_isolation(
        [item.file_name for item in calibration],
        [item.file_name for item in evaluation],
    )
    sequences = validate_sequence_isolation(
        ("calibration100", calibration), ("val600", evaluation), ("test1376", test)
    )
    args.output_dir.mkdir(parents=True)
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    tracking = wandb_config_from_args(args)
    checkpoints = {"frozen": args.frozen_checkpoint, "lora": args.lora_checkpoint, "yolo11s": args.yolo_checkpoint}
    all_results = []
    for label in args.models:
        tracker = ExperimentTracker.start(
            WandbConfig(
                mode="online", project=tracking.project, entity=tracking.entity,
                run_name=f"phase16a2_{label}_thermal_multiscale_tta",
                group=tracking.group or "phase16a2_thermal_multiscale_tta",
                tags=(*tracking.tags, "phase16a2", "thermal", "tta", label),
                directory=tracking.directory,
            ),
            config={
                "phase": "16A.2", "model": label,
                "smoke": args.smoke,
                "model_provenance": "RGB train5000 zero-shot" if label == "yolo11s" else ("thermal train1000 frozen" if label == "frozen" else "thermal train3000 q/v-LoRA"),
                "checkpoint": str(checkpoints[label].resolve()),
                "calibration_manifest": str(args.calibration_manifest.resolve()),
                "evaluation_manifest": str(args.evaluation_manifest.resolve()),
                "test_manifest": str(args.test_manifest.resolve()),
                "sequences": sequences,
                "scales": list(SCALES), "horizontal_flip": True,
                "configurations": {key: list(value) for key, value in CONFIGURATIONS.items()},
                "fp_budget": FP_BUDGET, "threshold_selection": "calibration100 only",
                "test_exposure": "historically examined; not pristine unseen",
            },
            job_type="evaluation",
        )
        try:
            if label == "yolo11s":
                infer = lambda rows, p=checkpoints[label]: infer_yolo(p, rows, args.device)
            else:
                infer = lambda rows, p=checkpoints[label]: infer_dino(p, rows, device)
            summary = run_model(label, infer, calibration, evaluation, args.output_dir, tracker)
            test_summary = None
            if not args.skip_test:
                test_summary = evaluate_locked_test(
                    label, summary, infer, test, args.output_dir / label, tracker
                )
            all_results.append({"model": label, "development": summary, "test": test_summary})
        finally:
            tracker.finish()

    protocol = {
        "phase": "16A.2",
        "calibration_manifest": str(args.calibration_manifest.resolve()),
        "calibration_manifest_sha256": sha256(args.calibration_manifest),
        "evaluation_manifest": str(args.evaluation_manifest.resolve()),
        "evaluation_manifest_sha256": sha256(args.evaluation_manifest),
        "test_manifest": str(args.test_manifest.resolve()),
        "test_manifest_sha256": sha256(args.test_manifest),
        "sequences": sequences,
        "models": list(args.models),
        "configurations": {key: list(value) for key, value in CONFIGURATIONS.items()},
        "parameter_grid": {key: list(value) for key, value in PARAMETERS.items()},
        "selection": "calibration100 only; maximize recall then R20+R40, AP75, precision, lower FP",
        "fp_budget": FP_BUDGET,
        "results": all_results,
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "models": list(args.models)}, indent=2))


if __name__ == "__main__":
    main()
