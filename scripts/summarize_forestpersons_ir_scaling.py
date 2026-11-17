#!/usr/bin/env python3
"""Summarize Phase 5 ForestPersonsIR scaling evaluations without inference."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from forestpersons.detection import box_iou, xywh_to_xyxy
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)


THRESHOLDS = (0.001, 0.005) + tuple(value / 100 for value in range(1, 101))


def parse_run(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label or not raw_path:
        raise argparse.ArgumentTypeError("runs must use LABEL=EVALUATION_DIRECTORY")
    return label, Path(raw_path)


def sequence_from_name(file_name: str) -> str:
    return Path(file_name).parts[0].split("_", 1)[0]


def load_ground_truth(root: Path, split: str = "val") -> tuple[
    list[int], dict[int, str], dict[int, list[EvaluationGroundTruth]],
]:
    data = json.loads((root / "annotations" / f"{split}.json").read_text(encoding="utf-8"))
    image_ids = [int(row["id"]) for row in data["images"]]
    sequence = {int(row["id"]): sequence_from_name(str(row["file_name"])) for row in data["images"]}
    ground_truth: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for row in data["annotations"]:
        x, y, width, height = map(float, row["bbox"])
        ground_truth[int(row["image_id"])].append(EvaluationGroundTruth(
            image_id=int(row["image_id"]), annotation_id=int(row["id"]),
            box=[x, y, x + width, y + height],
            visibility_level=int(row["visibility_level"]), pose=str(row["pose"]),
        ))
    return image_ids, sequence, ground_truth


def load_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
    predictions: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        predictions[int(row["image_id"])].append(EvaluationPrediction(
            image_id=int(row["image_id"]),
            box=xywh_to_xyxy([float(value) for value in row["bbox"]]),
            confidence=float(row["score"]),
        ))
    return predictions


def rank_correlation(values: list[tuple[float, float]]) -> float | None:
    if len(values) < 2:
        return None
    first, second = (np.asarray(item, dtype=float) for item in zip(*values))
    first_rank = np.argsort(np.argsort(first))
    second_rank = np.argsort(np.argsort(second))
    return float(np.corrcoef(first_rank, second_rank)[0, 1])


def localization_summary(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    threshold: float,
) -> dict[str, Any]:
    best: list[tuple[float, float]] = []
    reasons: Counter[str] = Counter()
    for image_id, targets in ground_truth.items():
        candidates = predictions.get(image_id, [])
        for target in targets:
            if not candidates:
                best.append((0.0, 0.0)); reasons["no_saved_candidate"] += 1; continue
            candidate = max(candidates, key=lambda row: box_iou(target.box, row.box))
            overlap = box_iou(target.box, candidate.box)
            best.append((candidate.confidence, overlap))
            if overlap < 0.50:
                reasons["localization_below_iou50"] += 1
            elif candidate.confidence < threshold:
                reasons["confidence_below_threshold"] += 1
            else:
                reasons["potentially_detectable"] += 1
    overlaps = np.asarray([overlap for _, overlap in best], dtype=float)
    return {
        "candidate_scope": "saved post-NMS, post-top-300 predictions",
        "pre_nms_available": False,
        "ground_truth": len(best),
        "mean_best_iou": float(overlaps.mean()),
        "median_best_iou": float(np.median(overlaps)),
        "best_iou_ge_050": int((overlaps >= 0.50).sum()),
        "best_iou_ge_075": int((overlaps >= 0.75).sum()),
        "score_best_iou_rank_correlation": rank_correlation(best),
        "diagnostic_miss_categories": dict(reasons),
    }


def summarize_run(
    label: str,
    directory: Path,
    image_ids: list[int],
    sequence: dict[int, str],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    split: str = "val",
) -> dict[str, Any]:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    predictions = load_predictions(directory / f"{split}_predictions_coco.json")
    threshold = float(summary["threshold_from_calibration100"])
    operating = summary["results"][split]["locked_operating_point"]
    sweep = evaluate_confidence_sweep(
        ground_truth, predictions, image_ids, THRESHOLDS, 0.50, (0.425,),
    )
    per_sequence = {}
    for name in sorted(set(sequence.values())):
        selected = [image_id for image_id in image_ids if sequence[image_id] == name]
        sequence_metrics = evaluate_custom_metrics(
            ground_truth, predictions, selected, threshold, 0.50,
        )
        per_sequence[name] = {
            **sequence_metrics["overall"],
            "false_positives_per_image": sequence_metrics["false_positives_per_image"],
        }
    val = summary["results"][split]
    overall = operating["overall"]
    return {
        "label": label,
        "checkpoint": summary["checkpoint"],
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "wandb_url": summary["wandb_url"],
        "threshold": threshold,
        "AP": val["AP"], "AP50": val["AP50"], "AP75": val["AP75"],
        "AR100": val["AR100"],
        "precision": overall["precision"], "recall": overall["recall"],
        "true_positives": overall["true_positives"],
        "false_positives": overall["false_positives"],
        "false_negatives": overall["false_negatives"],
        "fp_per_image": operating["false_positives_per_image"],
        "R20": operating["by_visibility"]["20"]["recall"],
        "R40": operating["by_visibility"]["40"]["recall"],
        "R70": operating["by_visibility"]["70"]["recall"],
        "R100": operating["by_visibility"]["100"]["recall"],
        "pose": summary["results"][split]["recall_by_pose"],
        "latency_median_seconds": val["latency_median_seconds"],
        "latency_p95_seconds": val["latency_p95_seconds"],
        "peak_mps_driver_bytes": summary["observed_mps_driver_bytes"],
        "evaluation_only_matched_fp_diagnostic": sweep["matched_false_positive_budgets"]["0.425"],
        "validation_only_matched_fp_diagnostic": sweep["matched_false_positive_budgets"]["0.425"],
        "localization": localization_summary(ground_truth, predictions, threshold),
        "per_sequence": per_sequence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run", action="append", type=parse_run, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    image_ids, sequence, ground_truth = load_ground_truth(args.dataset_root, args.split)
    records = [
        summarize_run(label, directory, image_ids, sequence, ground_truth, args.split)
        for label, directory in args.run
    ]
    payload = {
        "protocol": {
            "dataset": f"ForestPersonsIR {args.split}",
            "sequences": sorted(set(sequence.values())),
            "locked_thresholds": "calibration100 only",
            "operating_budget": 0.425,
            "evaluation_only_curves": "diagnostic, non-deployable",
            "locked_test_accessed": args.split == "test",
            "evaluation_exposure": (
                "previously exposed locked final assessment"
                if args.split == "test" else "development validation"
            ),
        },
        "runs": records,
    }
    (args.output_dir / "benchmark.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    columns = (
        "label", "AP", "AP50", "AP75", "AR100", "precision", "recall",
        "false_negatives", "fp_per_image", "R20", "R40", "R70", "R100",
        "threshold", "latency_median_seconds", "peak_mps_driver_bytes", "checkpoint_sha256", "wandb_url",
    )
    with (args.output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in records)
    print(json.dumps({row["label"]: {key: row[key] for key in columns[1:14]} for row in records}, indent=2))


if __name__ == "__main__":
    main()
