#!/usr/bin/env python3
"""Summarize paired operating-point errors for Phase 16A.13."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou, evaluate_image_matches
from forestpersons.evaluation import annotations_to_eval_ground_truth


def load_samples(root: Path, split: str, manifest: Path) -> list[Any]:
    by_id = {int(row.image_id): row for row in ForestPersonsDataset(root, split=split).samples}
    items = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    return [by_id[int(item["image_id"])] for item in items]


def prediction_map(path: Path, threshold: float) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        if float(row["score"]) < threshold:
            continue
        x, y, width, height = [float(value) for value in row["bbox"]]
        result[int(row["image_id"])].append({
            "box": [x, y, x + width, y + height], "confidence": float(row["score"])
        })
    return result


def analyze(samples: list[Any], predictions: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    matched_keys: set[tuple[int, int | str | None]] = set()
    duplicates = background = 0
    sequence: dict[str, dict[str, int]] = defaultdict(lambda: {"ground_truth": 0, "matched": 0, "false_positives": 0, "images": 0})
    for sample in samples:
        image_id = int(sample.image_id)
        ground_truth = annotations_to_eval_ground_truth(image_id, sample.annotations)
        gt_rows = [{"box": row.box, "visibility_level": row.visibility_level} for row in ground_truth]
        pred_rows = sorted(predictions.get(image_id, []), key=lambda row: row["confidence"], reverse=True)
        matches, _, matched_prediction_indices, _, _ = evaluate_image_matches(
            gt_rows, pred_rows, 0.50
        )
        false_positive_indices = [
            index for index in range(len(pred_rows))
            if index not in matched_prediction_indices
        ]
        for match in matches:
            target = ground_truth[match["gt_index"]]
            matched_keys.add((image_id, target.annotation_id))
        for index in false_positive_indices:
            overlap = max((box_iou(pred_rows[index]["box"], target.box) for target in ground_truth), default=0.0)
            if overlap >= 0.50: duplicates += 1
            else: background += 1
        scene = sample.file_name.split("/", 1)[0]
        sequence[scene]["images"] += 1
        sequence[scene]["ground_truth"] += len(ground_truth)
        sequence[scene]["matched"] += len(matches)
        sequence[scene]["false_positives"] += len(false_positive_indices)
    sequence_rows = []
    for name, row in sorted(sequence.items()):
        sequence_rows.append({
            "sequence": name, **row,
            "recall": row["matched"] / row["ground_truth"] if row["ground_truth"] else 0.0,
            "fp_per_image": row["false_positives"] / row["images"] if row["images"] else 0.0,
        })
    return {
        "matched_keys": matched_keys,
        "duplicate_false_positives": duplicates,
        "background_proxy_false_positives": background,
        "sequence_rows": sequence_rows,
    }


def summarize_dataset(root: Path, split: str, manifest: Path, evaluation_dir: Path) -> dict[str, Any]:
    metrics = {row["label"]: row for row in json.loads((evaluation_dir / "metrics.json").read_text())}
    samples = load_samples(root, split, manifest)
    analyses = {}
    for label, row in metrics.items():
        analyses[label] = analyze(
            samples,
            prediction_map(evaluation_dir / f"{label}_predictions.json", float(row["confidence_threshold"])),
        )
    block9, full = analyses["block9"]["matched_keys"], analyses["full_mvr"]["matched_keys"]
    return {
        "metrics": list(metrics.values()),
        "paired_block9_vs_full_mvr": {
            "detected_by_both": len(block9 & full),
            "block9_only": len(block9 - full),
            "full_mvr_only": len(full - block9),
            "block9_total": len(block9),
            "full_mvr_total": len(full),
        },
        "false_positive_attribution": {
            label: {
                "duplicate": row["duplicate_false_positives"],
                "background_proxy": row["background_proxy_false_positives"],
            }
            for label, row in analyses.items()
        },
        "per_sequence": {label: row["sequence_rows"] for label, row in analyses.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-root", type=Path, required=True)
    parser.add_argument("--rgb-manifest", type=Path, required=True)
    parser.add_argument("--rgb-evaluation", type=Path, required=True)
    parser.add_argument("--thermal-root", type=Path, required=True)
    parser.add_argument("--thermal-manifest", type=Path, required=True)
    parser.add_argument("--thermal-evaluation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "rgb": summarize_dataset(args.rgb_root, "val", args.rgb_manifest, args.rgb_evaluation),
        "thermal": summarize_dataset(args.thermal_root, "val", args.thermal_manifest, args.thermal_evaluation),
    }
    (args.output_dir / "paired_error_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for modality in ("rgb", "thermal"):
        rows = summary[modality]["metrics"]
        columns = ["label", "layers", "AP", "AP50", "AP75", "AR100", "precision", "recall", "R20", "R40", "R70", "R100", "false_positives_per_image", "confidence_threshold", "calibration_fp_per_image"]
        with (args.output_dir / f"{modality}_benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({column: "+".join(map(str, row["layers"])) if column == "layers" else row.get(column) for column in columns})
    print(json.dumps({key: value["paired_block9_vs_full_mvr"] for key, value in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
