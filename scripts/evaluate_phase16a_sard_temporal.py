#!/usr/bin/env python3
"""Evaluate identity-free temporal score aggregation on ordered SARD clips."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from forestpersons.detection import evaluate_image_matches
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.phase15_datasets import sha256_file
from forestpersons.temporal import (
    OrderedFrame,
    TemporalScoreConfig,
    assign_segments,
    supported_detection_fraction,
    temporal_rescore,
)


SEGMENT_STARTS = (1, 31, 61, 91, 121, 151, 190)
CALIBRATION_SEGMENTS = (1, 2, 3)
EVALUATION_SEGMENTS = (4, 5, 6, 7)
SOURCE_THRESHOLDS = {"yolo11s": 0.04, "lora_mvr": 0.55, "rtdetr_l": 0.26}
THRESHOLDS = tuple(float(value) for value in np.linspace(1.0, 0.0, 201))
CONFIGS = tuple(
    TemporalScoreConfig(window_size=window, association_iou=iou, alpha=alpha)
    for window in (2, 3, 5)
    for iou in (0.10, 0.30, 0.50)
    for alpha in (0.25, 0.50, 0.75)
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--yolo-predictions", type=Path, required=True)
    parser.add_argument("--dino-predictions", type=Path, required=True)
    parser.add_argument("--rtdetr-predictions", type=Path, required=True)
    parser.add_argument("--rtdetr-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    add_wandb_arguments(parser)
    return parser.parse_args()


def _load_legacy_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["predictions"]
    grouped: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in rows:
        grouped[int(row["image_id"])].append(
            EvaluationPrediction(
                image_id=int(row["image_id"]),
                box=[float(value) for value in row["bbox"]],
                confidence=float(row["score"]),
            )
        )
    return grouped


def _load_coco_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    grouped: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in rows:
        x, y, width, height = [float(value) for value in row["bbox"]]
        grouped[int(row["image_id"])].append(
            EvaluationPrediction(
                image_id=int(row["image_id"]),
                box=[x, y, x + width, y + height],
                confidence=float(row["score"]),
            )
        )
    return grouped


def _load_manifest(path: Path) -> tuple[list[OrderedFrame], dict[int, list[EvaluationGroundTruth]], dict[int, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    images = sorted(payload["images"], key=lambda row: int(row["sequence_frame"]))
    indices = [int(row["sequence_frame"]) for row in images]
    segment_ids = assign_segments(indices, SEGMENT_STARTS)
    frames = [
        OrderedFrame(
            image_id=int(row["image_id"]),
            frame_index=int(row["sequence_frame"]),
            segment_id=segment_id,
        )
        for row, segment_id in zip(images, segment_ids)
    ]
    ground_truth: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    image_rows: dict[int, dict[str, Any]] = {}
    for row in images:
        image_id = int(row["image_id"])
        image_rows[image_id] = row
        for annotation in row["person_annotations"]:
            ground_truth[image_id].append(
                EvaluationGroundTruth(
                    image_id=image_id,
                    annotation_id=int(annotation["annotation_id"]),
                    box=[float(value) for value in annotation["bbox_xyxy"]],
                    visibility_level=None,
                )
            )
    return frames, ground_truth, image_rows


def _subset_frames(frames: list[OrderedFrame], segments: tuple[int, ...]) -> list[OrderedFrame]:
    return [frame for frame in frames if frame.segment_id in segments]


def _ranked_metrics(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    frames: list[OrderedFrame],
) -> dict[str, float]:
    ids = [frame.image_id for frame in frames]
    ranked = evaluate_coco_style(
        [item for image_id in ids for item in ground_truth.get(image_id, ())],
        [item for image_id in ids for item in predictions.get(image_id, ())],
        ids,
    )
    return {
        "AP": float(ranked["AP"]),
        "AP50": float(ranked["AP50"]),
        "AP75": float(ranked["AP75"]),
        "AR100": float(ranked["AR_by_max_dets"]["100"]),
    }


def _select_threshold(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    frames: list[OrderedFrame],
) -> dict[str, Any]:
    ids = [frame.image_id for frame in frames]
    selected = evaluate_confidence_sweep(
        ground_truth,
        predictions,
        ids,
        THRESHOLDS,
        iou_threshold=0.50,
        fp_budgets=(0.425,),
    )["matched_false_positive_budgets"]["0.425"]
    if selected is None:
        raise RuntimeError("No confidence threshold satisfies the calibration FP budget")
    return selected


def _matched_gt_ids(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    frames: list[OrderedFrame],
    threshold: float,
) -> set[tuple[int, int]]:
    matched: set[tuple[int, int]] = set()
    for frame in frames:
        gt_rows = ground_truth.get(frame.image_id, [])
        pred_rows = [row for row in predictions.get(frame.image_id, []) if row.confidence >= threshold]
        _, matched_gt, _, _, _ = evaluate_image_matches(
            [
                {
                    "box": row.box,
                    "visibility_level": row.visibility_level,
                    "annotation_id": row.annotation_id,
                }
                for row in gt_rows
            ],
            [{"box": row.box, "confidence": row.confidence} for row in pred_rows],
            iou_threshold=0.50,
        )
        for index in matched_gt:
            annotation_id = gt_rows[index].annotation_id
            matched.add((frame.image_id, int(annotation_id)))
    return matched


def _evaluate_arm(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    frames: list[OrderedFrame],
    threshold: float,
) -> dict[str, Any]:
    ids = [frame.image_id for frame in frames]
    return {
        **_ranked_metrics(ground_truth, predictions, frames),
        "operating": evaluate_custom_metrics(
            ground_truth,
            predictions,
            ids,
            confidence_threshold=threshold,
            iou_threshold=0.50,
        ),
        "threshold": threshold,
    }


def _per_segment(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    frames: list[OrderedFrame],
    threshold: float,
) -> dict[str, Any]:
    return {
        str(segment): _evaluate_arm(
            ground_truth,
            predictions,
            [frame for frame in frames if frame.segment_id == segment],
            threshold,
        )
        for segment in sorted({frame.segment_id for frame in frames})
    }


def main() -> None:
    args = _parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    frames, ground_truth, _ = _load_manifest(args.manifest)
    calibration_frames = _subset_frames(frames, CALIBRATION_SEGMENTS)
    evaluation_frames = _subset_frames(frames, EVALUATION_SEGMENTS)
    if {frame.image_id for frame in calibration_frames} & {frame.image_id for frame in evaluation_frames}:
        raise RuntimeError("Calibration/evaluation frame leakage")

    rtdetr_summary = json.loads(args.rtdetr_summary.read_text(encoding="utf-8"))
    models = {
        "yolo11s": _load_legacy_predictions(args.yolo_predictions),
        "lora_mvr": _load_legacy_predictions(args.dino_predictions),
        "rtdetr_l": _load_coco_predictions(args.rtdetr_predictions),
    }
    provenance = {
        "manifest_sha256": sha256_file(args.manifest),
        "prediction_sha256": {
            "yolo11s": sha256_file(args.yolo_predictions),
            "lora_mvr": sha256_file(args.dino_predictions),
            "rtdetr_l": sha256_file(args.rtdetr_predictions),
        },
        "rtdetr_checkpoint_sha256": rtdetr_summary["checkpoint_sha256"],
    }
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "phase16a_sard_temporal_aggregation",
            "dataset": "SARD v1.0 mountains pilot200",
            "calibration_segments": list(CALIBRATION_SEGMENTS),
            "evaluation_segments": list(EVALUATION_SEGMENTS),
            "segment_starts": list(SEGMENT_STARTS),
            "fp_per_frame_budget": 0.425,
            "association": "same-segment box IoU; no box propagation; no identity claim",
            "candidate_configs": [config.__dict__ for config in CONFIGS],
            **provenance,
        },
        job_type="evaluation",
    )
    output: dict[str, Any] = {
        "protocol": {
            "dataset": "SARD v1.0 mountains pilot200",
            "calibration_segments": list(CALIBRATION_SEGMENTS),
            "calibration_frames": len(calibration_frames),
            "evaluation_segments": list(EVALUATION_SEGMENTS),
            "evaluation_frames": len(evaluation_frames),
            "segment_boundary_source": "pre-existing 16x16 dHash transitions; no GT or prediction use",
            "evaluation_unit": "frame",
            "fp_budget": 0.425,
            "identity_ground_truth": False,
            "timestamps": False,
            "box_propagation": False,
        },
        "provenance": provenance,
        "models": {},
        "wandb_run_id": tracker.run_id,
        "wandb_url": tracker.run_url,
    }
    try:
        for model_name, predictions in models.items():
            baseline_calibration = _ranked_metrics(ground_truth, predictions, calibration_frames)
            baseline_threshold = _select_threshold(ground_truth, predictions, calibration_frames)
            candidate_rows = []
            rescored_by_config: dict[TemporalScoreConfig, dict[int, list[EvaluationPrediction]]] = {}
            for config in CONFIGS:
                started = time.perf_counter()
                rescored = temporal_rescore(predictions, frames, config)
                elapsed = time.perf_counter() - started
                rescored_by_config[config] = rescored
                ranked = _ranked_metrics(ground_truth, rescored, calibration_frames)
                candidate_rows.append({
                    "config": config.__dict__,
                    "calibration": ranked,
                    "aggregation_seconds": elapsed,
                })
            selected_row = max(
                candidate_rows,
                key=lambda row: (
                    row["calibration"]["AP"],
                    row["calibration"]["AP75"],
                    -row["config"]["window_size"],
                ),
            )
            selected_config = TemporalScoreConfig(**selected_row["config"])
            temporal_predictions = rescored_by_config[selected_config]
            temporal_threshold = _select_threshold(ground_truth, temporal_predictions, calibration_frames)

            baseline_eval = _evaluate_arm(
                ground_truth,
                predictions,
                evaluation_frames,
                float(baseline_threshold["confidence_threshold"]),
            )
            temporal_eval = _evaluate_arm(
                ground_truth,
                temporal_predictions,
                evaluation_frames,
                float(temporal_threshold["confidence_threshold"]),
            )
            source_eval = _evaluate_arm(
                ground_truth,
                predictions,
                evaluation_frames,
                SOURCE_THRESHOLDS[model_name],
            )
            baseline_matches = _matched_gt_ids(
                ground_truth,
                predictions,
                evaluation_frames,
                float(baseline_threshold["confidence_threshold"]),
            )
            temporal_matches = _matched_gt_ids(
                ground_truth,
                temporal_predictions,
                evaluation_frames,
                float(temporal_threshold["confidence_threshold"]),
            )
            result = {
                "source_threshold_reference": source_eval,
                "baseline_target_calibration": {
                    "calibration_ranking": baseline_calibration,
                    "calibration_operating": baseline_threshold,
                    "evaluation": baseline_eval,
                    "supported_detection_fraction": supported_detection_fraction(
                        predictions,
                        evaluation_frames,
                        threshold=float(baseline_threshold["confidence_threshold"]),
                        window_size=selected_config.window_size,
                        association_iou=selected_config.association_iou,
                    ),
                },
                "temporal": {
                    "selection_metric": "maximum calibration AP; AP75 tie-break; smaller window tie-break",
                    "selected_config": selected_config.__dict__,
                    "calibration_ranking": selected_row["calibration"],
                    "calibration_operating": temporal_threshold,
                    "evaluation": temporal_eval,
                    "supported_detection_fraction": supported_detection_fraction(
                        temporal_predictions,
                        evaluation_frames,
                        threshold=float(temporal_threshold["confidence_threshold"]),
                        window_size=selected_config.window_size,
                        association_iou=selected_config.association_iou,
                    ),
                    "aggregation_seconds_all_200_frames": selected_row["aggregation_seconds"],
                },
                "paired_operating_matches": {
                    "baseline": len(baseline_matches),
                    "temporal": len(temporal_matches),
                    "recovered": len(temporal_matches - baseline_matches),
                    "lost": len(baseline_matches - temporal_matches),
                },
                "per_segment_baseline": _per_segment(
                    ground_truth,
                    predictions,
                    evaluation_frames,
                    float(baseline_threshold["confidence_threshold"]),
                ),
                "per_segment_temporal": _per_segment(
                    ground_truth,
                    temporal_predictions,
                    evaluation_frames,
                    float(temporal_threshold["confidence_threshold"]),
                ),
                "candidate_configurations": candidate_rows,
            }
            output["models"][model_name] = result
            tracker.log({model_name: result}, step=0)
        tracker.update_summary({"models": output["models"]})
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(output, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
