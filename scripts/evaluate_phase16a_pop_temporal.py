#!/usr/bin/env python3
"""Apply the predeclared SARD temporal scorer to saved POP predictions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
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
from forestpersons.temporal import OrderedFrame, TemporalScoreConfig, supported_detection_fraction, temporal_rescore


FILE_PATTERN = re.compile(r"^(?P<scene>[FT]\d+)_(?P<frame>\d+)_")
CONFIG = TemporalScoreConfig(window_size=2, association_iou=0.50, alpha=0.75)
THRESHOLDS = tuple(float(value) for value in np.linspace(1.0, 0.0, 201))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--frozen-dir", type=Path, required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    add_wandb_arguments(parser)
    return parser.parse_args()


def _load_split(dataset_root: Path, split: str):
    annotation_path = dataset_root / split / "Annotations" / f"{split}.json"
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    ground_truth: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for row in payload["annotations"]:
        x, y, width, height = [float(value) for value in row["bbox"]]
        ground_truth[int(row["image_id"])].append(
            EvaluationGroundTruth(
                image_id=int(row["image_id"]),
                annotation_id=int(row["id"]),
                box=[x, y, x + width, y + height],
                visibility_level=None,
            )
        )

    parsed = []
    for row in payload["images"]:
        match = FILE_PATTERN.match(str(row["file_name"]))
        if match is None:
            raise ValueError(f"Unexpected POP filename {row['file_name']!r}")
        parsed.append((match.group("scene"), int(match.group("frame")), int(row["id"])))
    parsed.sort()
    frames: list[OrderedFrame] = []
    segment_id = 0
    previous_scene = None
    previous_index = None
    for scene, frame_index, image_id in parsed:
        if scene != previous_scene or previous_index is None or frame_index != previous_index + 1:
            segment_id += 1
        frames.append(OrderedFrame(image_id=image_id, frame_index=frame_index, segment_id=segment_id))
        previous_scene, previous_index = scene, frame_index
    scenes = {image_id: scene for scene, _, image_id in parsed}
    return frames, ground_truth, scenes, sha256_file(annotation_path)


def _load_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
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


def _ranked(ground_truth, predictions, frames):
    image_ids = [frame.image_id for frame in frames]
    metrics = evaluate_coco_style(
        [item for image_id in image_ids for item in ground_truth.get(image_id, ())],
        [item for image_id in image_ids for item in predictions.get(image_id, ())],
        image_ids,
    )
    return {
        "AP": float(metrics["AP"]),
        "AP50": float(metrics["AP50"]),
        "AP75": float(metrics["AP75"]),
        "AR100": float(metrics["AR_by_max_dets"]["100"]),
    }


def _operating(ground_truth, predictions, frames, threshold):
    return evaluate_custom_metrics(
        ground_truth,
        predictions,
        [frame.image_id for frame in frames],
        confidence_threshold=threshold,
        iou_threshold=0.50,
    )


def _select_threshold(ground_truth, predictions, frames):
    selected = evaluate_confidence_sweep(
        ground_truth,
        predictions,
        [frame.image_id for frame in frames],
        THRESHOLDS,
        iou_threshold=0.50,
        fp_budgets=(0.425,),
    )["matched_false_positive_budgets"]["0.425"]
    if selected is None:
        raise RuntimeError("No temporal POP threshold satisfies the calibration FP budget")
    return selected


def _matched_gt_ids(ground_truth, predictions, frames, threshold):
    matched: set[tuple[int, int]] = set()
    for frame in frames:
        gt_rows = ground_truth.get(frame.image_id, [])
        pred_rows = [row for row in predictions.get(frame.image_id, ()) if row.confidence >= threshold]
        _, matched_gt, _, _, _ = evaluate_image_matches(
            [{"box": row.box, "visibility_level": None} for row in gt_rows],
            [{"box": row.box, "confidence": row.confidence} for row in pred_rows],
            iou_threshold=0.50,
        )
        matched.update((frame.image_id, int(gt_rows[index].annotation_id)) for index in matched_gt)
    return matched


def _per_scene(ground_truth, predictions, frames, scenes, threshold):
    return {
        scene: {
            **_ranked(
                ground_truth,
                predictions,
                [frame for frame in frames if scenes[frame.image_id] == scene],
            ),
            "operating": _operating(
                ground_truth,
                predictions,
                [frame for frame in frames if scenes[frame.image_id] == scene],
                threshold,
            ),
        }
        for scene in sorted(set(scenes.values()))
    }


def main() -> None:
    args = _parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    val_frames, val_gt, val_scenes, val_annotation_hash = _load_split(args.dataset_root, "val")
    test_frames, test_gt, test_scenes, test_annotation_hash = _load_split(args.dataset_root, "test")
    if set(val_scenes.values()) & set(test_scenes.values()):
        raise RuntimeError("POP calibration/test scene leakage")

    specifications = {
        "frozen": {
            "directory": args.frozen_dir,
            "source_threshold": 0.61,
        },
        "lora": {
            "directory": args.lora_dir,
            "source_threshold": 0.58,
        },
    }
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "phase16a_pop_temporal_aggregation",
            "dataset": "Song et al. POP",
            "calibration_scenes": sorted(set(val_scenes.values())),
            "test_scenes": sorted(set(test_scenes.values())),
            "temporal_config": CONFIG.__dict__,
            "config_source": "fixed from independent SARD calibration before POP evaluation",
            "association": "causal previous-frame box IoU; scores only; no box propagation or identity claim",
            "fp_per_frame_budget": 0.425,
            "val_annotation_sha256": val_annotation_hash,
            "test_annotation_sha256": test_annotation_hash,
        },
        job_type="evaluation",
    )
    output: dict[str, Any] = {
        "protocol": {
            "dataset": "Song et al. POP",
            "calibration_images": len(val_frames),
            "test_images": len(test_frames),
            "calibration_scenes": sorted(set(val_scenes.values())),
            "test_scenes": sorted(set(test_scenes.values())),
            "temporal_config": CONFIG.__dict__,
            "config_selected_on_pop": False,
            "evaluation_unit": "frame",
            "identity_ground_truth": False,
            "timestamps": False,
            "box_propagation": False,
        },
        "models": {},
        "wandb_run_id": tracker.run_id,
        "wandb_url": tracker.run_url,
    }
    try:
        for model_name, specification in specifications.items():
            directory = specification["directory"]
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            val_predictions = _load_predictions(directory / "val_predictions_coco.json")
            test_predictions = _load_predictions(directory / "test_predictions_coco.json")
            started = time.perf_counter()
            temporal_val = temporal_rescore(val_predictions, val_frames, CONFIG)
            temporal_test = temporal_rescore(test_predictions, test_frames, CONFIG)
            aggregation_seconds = time.perf_counter() - started
            temporal_threshold = _select_threshold(val_gt, temporal_val, val_frames)
            baseline_target_threshold = float(summary["target_threshold"])
            temporal_test_threshold = float(temporal_threshold["confidence_threshold"])

            baseline_matches = _matched_gt_ids(test_gt, test_predictions, test_frames, baseline_target_threshold)
            temporal_matches = _matched_gt_ids(test_gt, temporal_test, test_frames, temporal_test_threshold)
            result = {
                "checkpoint_sha256": summary["checkpoint_sha256"],
                "prediction_sha256": {
                    "val": sha256_file(directory / "val_predictions_coco.json"),
                    "test": sha256_file(directory / "test_predictions_coco.json"),
                },
                "source_threshold_reference": {
                    "threshold": specification["source_threshold"],
                    "ranking": _ranked(test_gt, test_predictions, test_frames),
                    "operating": _operating(test_gt, test_predictions, test_frames, specification["source_threshold"]),
                },
                "baseline_target_calibrated": {
                    "threshold": baseline_target_threshold,
                    "ranking": _ranked(test_gt, test_predictions, test_frames),
                    "operating": _operating(test_gt, test_predictions, test_frames, baseline_target_threshold),
                    "supported_detection_fraction": supported_detection_fraction(
                        test_predictions,
                        test_frames,
                        threshold=baseline_target_threshold,
                        window_size=CONFIG.window_size,
                        association_iou=CONFIG.association_iou,
                    ),
                },
                "temporal": {
                    "calibration_operating": temporal_threshold,
                    "test_ranking": _ranked(test_gt, temporal_test, test_frames),
                    "test_operating": _operating(test_gt, temporal_test, test_frames, temporal_test_threshold),
                    "supported_detection_fraction": supported_detection_fraction(
                        temporal_test,
                        test_frames,
                        threshold=temporal_test_threshold,
                        window_size=CONFIG.window_size,
                        association_iou=CONFIG.association_iou,
                    ),
                    "aggregation_seconds_val_plus_test": aggregation_seconds,
                },
                "paired_operating_matches": {
                    "baseline": len(baseline_matches),
                    "temporal": len(temporal_matches),
                    "recovered": len(temporal_matches - baseline_matches),
                    "lost": len(baseline_matches - temporal_matches),
                },
                "per_scene_baseline": _per_scene(
                    test_gt,
                    test_predictions,
                    test_frames,
                    test_scenes,
                    baseline_target_threshold,
                ),
                "per_scene_temporal": _per_scene(
                    test_gt,
                    temporal_test,
                    test_frames,
                    test_scenes,
                    temporal_test_threshold,
                ),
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
