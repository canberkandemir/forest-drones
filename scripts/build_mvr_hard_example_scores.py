#!/usr/bin/env python3
"""Build capped train-only hard-example weights from saved FCOS predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from forestpersons import ForestPersonsDataset


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, width, height = (float(value) for value in box)
    return [x, y, x + width, y + height]


def iou(first: list[float], second: list[float]) -> float:
    left = max(first[0], second[0]); top = max(first[1], second[1])
    right = min(first[2], second[2]); bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def image_difficulty(
    gt: list[list[float]],
    predictions: list[dict[str, Any]],
    match_iou: float,
    positive_confidence: float,
    negative_confidence: float,
    miss_weight: float,
    localization_weight: float,
    negative_weight: float,
    negative_cap: int,
    maximum_weight: float,
) -> dict[str, Any]:
    ranked = sorted(predictions, key=lambda item: float(item["score"]), reverse=True)
    best_ious = [max((iou(box, candidate["box"]) for candidate in ranked), default=0.0) for box in gt]
    unmatched = set(range(len(gt)))
    false_positives = 0
    matched = 0
    for candidate in ranked:
        if float(candidate["score"]) < positive_confidence:
            overlaps_person = max(
                (iou(candidate["box"], box) for box in gt), default=0.0
            ) >= match_iou
            if float(candidate["score"]) >= negative_confidence and not overlaps_person:
                false_positives += 1
            continue
        best = max(unmatched, key=lambda index: iou(candidate["box"], gt[index]), default=None)
        overlap = iou(candidate["box"], gt[best]) if best is not None else 0.0
        if best is not None and overlap >= match_iou:
            unmatched.remove(best); matched += 1
        elif float(candidate["score"]) >= negative_confidence:
            false_positives += 1
    missed_fraction = len(unmatched) / len(gt) if gt else 0.0
    localization_deficit = (
        sum(1.0 - value for value in best_ious) / len(best_ious) if best_ious else 0.0
    )
    negative_fraction = min(false_positives, negative_cap) / max(negative_cap, 1)
    raw = (
        1.0
        + miss_weight * missed_fraction
        + localization_weight * localization_deficit
        + negative_weight * negative_fraction
    )
    return {
        "sampling_weight": min(maximum_weight, raw),
        "ground_truth": len(gt),
        "matched": matched,
        "missed": len(unmatched),
        "difficult_negatives": false_positives,
        "mean_best_iou": (sum(best_ious) / len(best_ious) if best_ious else None),
        "weight_before_cap": raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prediction-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--positive-confidence", type=float, default=0.55)
    parser.add_argument("--negative-confidence", type=float, default=0.30)
    parser.add_argument("--miss-weight", type=float, default=1.25)
    parser.add_argument("--localization-weight", type=float, default=0.50)
    parser.add_argument("--negative-weight", type=float, default=0.50)
    parser.add_argument("--negative-cap", type=int, default=3)
    parser.add_argument("--maximum-weight", type=float, default=3.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    dataset = ForestPersonsDataset(args.root, split="train")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))["images"]
    manifest_ids = {int(item["image_id"]) for item in manifest}
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    metadata = json.loads(args.prediction_metadata.read_text(encoding="utf-8"))
    if metadata.get("split") != "train":
        raise ValueError("Hard-example predictions must come from the training split")
    if metadata.get("manifest_sha256") != manifest_sha:
        raise ValueError("Prediction metadata does not match the train manifest")
    if int(metadata.get("images", -1)) != len(manifest):
        raise ValueError("Prediction export did not cover every train-manifest image")
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    prediction_ids = {int(item["image_id"]) for item in predictions}
    if not prediction_ids.issubset(manifest_ids):
        raise ValueError("Prediction file contains non-training-manifest image IDs")
    by_prediction: dict[int, list[dict[str, Any]]] = {image_id: [] for image_id in manifest_ids}
    for item in predictions:
        by_prediction[int(item["image_id"])].append(
            {"box": xywh_to_xyxy(item["bbox"]), "score": float(item["score"])}
        )

    rows = []
    for item in manifest:
        image_id = int(item["image_id"])
        sample = by_id[image_id]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={image_id}")
        gt = [xywh_to_xyxy(annotation["bbox"]) for annotation in sample.annotations]
        diagnostic = image_difficulty(
            gt, by_prediction[image_id], args.match_iou, args.positive_confidence,
            args.negative_confidence,
            args.miss_weight, args.localization_weight, args.negative_weight,
            args.negative_cap, args.maximum_weight,
        )
        rows.append({"image_id": image_id, "file_name": sample.file_name, **diagnostic})
    payload = {
        "method": "capped_missed_positive_localization_difficult_negative_weight",
        "training_only": True,
        "parameters": {
            "match_iou": args.match_iou,
            "positive_confidence": args.positive_confidence,
            "negative_confidence": args.negative_confidence,
            "miss_weight": args.miss_weight,
            "localization_weight": args.localization_weight,
            "negative_weight": args.negative_weight,
            "negative_cap": args.negative_cap,
            "maximum_weight": args.maximum_weight,
        },
        "images": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
