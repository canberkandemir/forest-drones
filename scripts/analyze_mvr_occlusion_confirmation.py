#!/usr/bin/env python3
"""Analyze matched multi-seed vegetation augmentation confirmation outputs."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from forestpersons import ForestPersonsDataset
from scripts.analyze_mvr_sampling_results import matched


PAIRS = (
    ("20261012", "baseline", "vegetation_s12"),
    ("20261013", "control_s13", "vegetation_s13"),
    ("20261014", "control_s14", "vegetation_s14"),
)


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_average_recall_delta(
    per_image: dict[int, dict[str, Any]],
    visibility: int | None,
    iterations: int = 10000,
    seed: int = 20261027,
) -> tuple[float, float]:
    image_ids = sorted(per_image)
    rng = random.Random(seed + (visibility or 0))
    values = []
    for _ in range(iterations):
        numerator = denominator = 0.0
        for _ in image_ids:
            row = per_image[image_ids[rng.randrange(len(image_ids))]]
            bucket = row["all"] if visibility is None else row["visibility"][str(visibility)]
            numerator += bucket["augmentation_tp_sum"] - bucket["control_tp_sum"]
            denominator += bucket["ground_truth"] * len(PAIRS)
        values.append(numerator / denominator if denominator else 0.0)
    return percentile(values, 0.025), percentile(values, 0.975)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    summary = json.loads((args.results_dir / "summary.json").read_text())
    items = json.loads(args.manifest.read_text())["images"]
    dataset = ForestPersonsDataset(args.root, split="val")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    model_names = {name for _seed, control, augmentation in PAIRS for name in (control, augmentation)}
    predictions: dict[str, dict[int, list[dict[str, Any]]]] = {}
    thresholds = {}
    for name in model_names:
        rows = json.loads((args.results_dir / f"{name}_holdout1200_predictions_coco.json").read_text())
        grouped = {int(item["image_id"]): [] for item in items}
        for row in rows:
            grouped[int(row["image_id"])].append(row)
        predictions[name] = grouped
        thresholds[name] = float(
            summary["models"][name]["calibration200"]["locked_metrics"]["0.425"]["confidence_threshold"]
        )

    per_seed_rows = []
    per_gt_rows = []
    per_image: dict[int, dict[str, Any]] = {}
    scene_totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for item in items:
        image_id = int(item["image_id"]); sample = by_id[image_id]
        scene = Path(sample.file_name).parts[0]
        visibility_counts = defaultdict(int)
        for annotation in sample.annotations:
            visibility_counts[str(int(annotation["metadata"]["visibility_level"]))] += 1
        per_image[image_id] = {
            "all": {"ground_truth": len(sample.annotations), "control_tp_sum": 0, "augmentation_tp_sum": 0},
            "visibility": {
                value: {"ground_truth": visibility_counts[value], "control_tp_sum": 0, "augmentation_tp_sum": 0}
                for value in ("20", "40", "70", "100")
            },
        }
        for seed, control, augmentation in PAIRS:
            control_matches = matched(sample.annotations, predictions[control][image_id], thresholds[control])
            augmentation_matches = matched(sample.annotations, predictions[augmentation][image_id], thresholds[augmentation])
            per_image[image_id]["all"]["control_tp_sum"] += len(control_matches)
            per_image[image_id]["all"]["augmentation_tp_sum"] += len(augmentation_matches)
            for annotation in sample.annotations:
                annotation_id = int(annotation["id"])
                visibility = int(annotation["metadata"]["visibility_level"])
                control_found = annotation_id in control_matches
                augmentation_found = annotation_id in augmentation_matches
                per_image[image_id]["visibility"][str(visibility)]["control_tp_sum"] += int(control_found)
                per_image[image_id]["visibility"][str(visibility)]["augmentation_tp_sum"] += int(augmentation_found)
                per_gt_rows.append({
                    "seed": seed, "image_id": image_id, "file_name": sample.file_name,
                    "scene": scene, "annotation_id": annotation_id, "visibility": visibility,
                    "control_detected": control_found, "augmentation_detected": augmentation_found,
                    "outcome": "both" if control_found and augmentation_found else (
                        "augmentation_only" if augmentation_found else (
                            "control_only" if control_found else "neither"
                        )
                    ),
                })
                scene_totals[scene]["ground_truth"] += 1
                scene_totals[scene]["control_tp"] += int(control_found)
                scene_totals[scene]["augmentation_tp"] += int(augmentation_found)

    metric_names = ("AP", "AP75", "AR100", "recall", "R20", "R40", "R70", "R100", "FP_per_image")
    deltas: dict[str, list[float]] = {name: [] for name in metric_names}
    for seed, control, augmentation in PAIRS:
        pair_values = {}
        for role, name in (("control", control), ("augmentation", augmentation)):
            result = summary["models"][name]["holdout1200"]
            locked = result["locked_metrics"]["0.425"]
            pair_values[role] = {
                "AP": result["AP"], "AP75": result["AP75"], "AR100": result["AR100"],
                "recall": locked["overall"]["recall"],
                "R20": locked["by_visibility"]["20"]["recall"],
                "R40": locked["by_visibility"]["40"]["recall"],
                "R70": locked["by_visibility"]["70"]["recall"],
                "R100": locked["by_visibility"]["100"]["recall"],
                "FP_per_image": locked["false_positives_per_image"],
                "threshold": locked["confidence_threshold"],
            }
        row = {"seed": seed}
        for metric in metric_names:
            row[f"control_{metric}"] = pair_values["control"][metric]
            row[f"augmentation_{metric}"] = pair_values["augmentation"][metric]
            row[f"delta_{metric}"] = pair_values["augmentation"][metric] - pair_values["control"][metric]
            deltas[metric].append(row[f"delta_{metric}"])
        row["control_threshold"] = pair_values["control"]["threshold"]
        row["augmentation_threshold"] = pair_values["augmentation"]["threshold"]
        per_seed_rows.append(row)

    aggregate = {
        metric: {
            "mean_delta": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "seed_deltas": values,
        }
        for metric, values in deltas.items()
    }
    aggregate["recall"]["paired_image_bootstrap_95_ci"] = bootstrap_average_recall_delta(per_image, None)
    for visibility in (20, 40, 70, 100):
        aggregate[f"R{visibility}"]["paired_image_bootstrap_95_ci"] = bootstrap_average_recall_delta(
            per_image, visibility
        )
    scenes = {
        name: {
            **dict(values),
            "mean_recall_delta_across_seeds": (
                (values["augmentation_tp"] - values["control_tp"])
                / (values["ground_truth"] if values["ground_truth"] else 1)
            ),
        }
        for name, values in scene_totals.items()
    }
    output = {
        "protocol": {
            "thresholds": "selected on calibration200 only and applied unchanged",
            "test_manifest": str(args.manifest.resolve()),
            "test_images": len(items), "seeds": [seed for seed, _c, _a in PAIRS],
            "uncertainty": (
                "sample SD across three seeds plus paired image bootstrap; "
                f"{len(scenes)} scene(s) represented"
            ),
        },
        "per_seed": per_seed_rows,
        "aggregate": aggregate,
        "scene_deltas": scenes,
    }
    (args.results_dir / "confirmation_analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    with (args.results_dir / "confirmation_per_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_seed_rows[0])); writer.writeheader(); writer.writerows(per_seed_rows)
    with (args.results_dir / "confirmation_per_gt.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_gt_rows[0])); writer.writeheader(); writer.writerows(per_gt_rows)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
