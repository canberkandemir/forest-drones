#!/usr/bin/env python3
"""Select Full-MVR tiling on calibration200 and evaluate locked holdout1200."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from forestpersons import ForestPersonsDataset
from forestpersons.detection import greedy_match, xywh_to_xyxy
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.mvr_tiling import merge_detection_sets
from scripts.evaluate_dinov3_mvr_fcos import FP_BUDGETS, THRESHOLDS


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_dataset(
    root: Path, manifest_path: Path,
) -> tuple[list[int], dict[int, list[EvaluationGroundTruth]], dict[int, dict[str, Any]]]:
    dataset = ForestPersonsDataset(root, split="val")
    samples = {int(sample.image_id): sample for sample in dataset.samples}
    image_ids: list[int] = []
    ground_truth: dict[int, list[EvaluationGroundTruth]] = {}
    manifest: dict[int, dict[str, Any]] = {}
    for item in read_json(manifest_path)["images"]:
        image_id = int(item["image_id"])
        sample = samples[image_id]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={image_id}")
        image_ids.append(image_id)
        manifest[image_id] = item
        ground_truth[image_id] = annotations_to_eval_ground_truth(image_id, sample.annotations)
    return image_ids, ground_truth, manifest


def load_predictions(path: Path, image_ids: list[int]) -> dict[int, list[EvaluationPrediction]]:
    output: dict[int, list[EvaluationPrediction]] = {image_id: [] for image_id in image_ids}
    allowed = set(image_ids)
    for item in read_json(path):
        image_id = int(item["image_id"])
        if image_id not in allowed:
            raise ValueError(f"Prediction image_id {image_id} is not in the manifest")
        output[image_id].append(EvaluationPrediction(
            image_id=image_id,
            box=xywh_to_xyxy([float(value) for value in item["bbox"]]),
            confidence=float(item["score"]),
        ))
    return output


def merge_predictions(
    full: dict[int, list[EvaluationPrediction]],
    tiled: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
) -> tuple[dict[int, list[EvaluationPrediction]], int]:
    output: dict[int, list[EvaluationPrediction]] = {}
    removed = 0
    for image_id in image_ids:
        sets = []
        for source, values in (("full", full[image_id]), ("tile", tiled[image_id])):
            sets.append([
                {"box": item.box, "confidence": item.confidence, "source": source}
                for item in values
            ])
        merged, image_removed = merge_detection_sets(*sets, nms_iou=0.50, max_detections=300)
        removed += image_removed
        output[image_id] = [
            EvaluationPrediction(
                image_id=image_id,
                box=[float(value) for value in item["box"]],
                confidence=float(item["confidence"]),
            )
            for item in merged
        ]
    return output, removed


def evaluate_ranked(
    image_ids: list[int],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
) -> tuple[dict[str, float], dict[str, Any]]:
    flat_gt = [gt for image_id in image_ids for gt in ground_truth[image_id]]
    flat_predictions = [pred for image_id in image_ids for pred in predictions[image_id]]
    coco = evaluate_coco_style(flat_gt, flat_predictions, image_ids)
    sweep = evaluate_confidence_sweep(
        ground_truth, predictions, image_ids, THRESHOLDS,
        iou_threshold=0.50, fp_budgets=FP_BUDGETS,
    )
    return {
        "AP": float(coco["AP"]),
        "AP50": float(coco["AP50"]),
        "AP75": float(coco["AP75"]),
        "AR100": float(coco["AR_by_max_dets"]["100"]),
    }, sweep


def row_from_metric(
    arm: str,
    split: str,
    configuration: str,
    budget: float,
    metric: dict[str, Any],
    coco: dict[str, float],
    *,
    locked: bool,
    seconds_per_image: float,
    tiles_per_image: float,
    duplicates_removed_per_image: float,
) -> dict[str, Any]:
    visibility = metric["by_visibility"]
    return {
        "arm": arm,
        "split": split,
        "configuration": configuration,
        "fp_budget": budget,
        "threshold": metric["confidence_threshold"],
        "threshold_locked_from_calibration": locked,
        "AP": coco["AP"],
        "AP50": coco["AP50"],
        "AP75": coco["AP75"],
        "AR100": coco["AR100"],
        "TP": metric["overall"]["true_positives"],
        "FP": metric["overall"]["false_positives"],
        "FN": metric["overall"]["false_negatives"],
        "recall": metric["overall"]["recall"],
        "precision": metric["overall"]["precision"],
        "R20": visibility.get("20", {}).get("recall", 0.0),
        "R40": visibility.get("40", {}).get("recall", 0.0),
        "R70": visibility.get("70", {}).get("recall", 0.0),
        "R100": visibility.get("100", {}).get("recall", 0.0),
        "false_positives_per_image": metric["false_positives_per_image"],
        "fp_budget_satisfied": metric["false_positives_per_image"] <= budget,
        "seconds_per_image": seconds_per_image,
        "tiles_per_image": tiles_per_image,
        "duplicates_removed_per_image": duplicates_removed_per_image,
    }


def select_tiled(calibration_rows: list[dict[str, Any]], arm: str) -> str:
    rows = [
        row for row in calibration_rows
        if row["arm"] == arm and row["fp_budget"] == 0.425
        and row["configuration"] in ("grid2", "grid3") and row["fp_budget_satisfied"]
    ]
    if not rows:
        raise RuntimeError(f"No tiled configuration meets calibration FP budget for {arm}")
    return str(max(
        rows,
        key=lambda row: (
            row["recall"], row["R20"] + row["R40"], row["precision"],
            row["configuration"] == "grid2",
        ),
    )["configuration"])


def match_stats(
    image_ids: list[int],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    threshold: float,
) -> tuple[set[int], dict[int, dict[str, int]], set[tuple[int, int]]]:
    matched_annotations: set[int] = set()
    image_stats: dict[int, dict[str, int]] = {}
    false_positives: set[tuple[int, int]] = set()
    for image_id in image_ids:
        gts = [
            {"box": gt.box, "annotation_id": int(gt.annotation_id), "visibility_level": gt.visibility_level}
            for gt in ground_truth[image_id]
        ]
        preds = [
            {"box": item.box, "confidence": item.confidence, "prediction_index": index}
            for index, item in enumerate(predictions[image_id]) if item.confidence >= threshold
        ]
        matches, _, matched_pred = greedy_match(gts, preds, 0.50)
        matched_annotations.update(int(gts[item["gt_index"]]["annotation_id"]) for item in matches)
        false_positives.update(
            (image_id, int(preds[index]["prediction_index"]))
            for index in range(len(preds)) if index not in matched_pred
        )
        image_stats[image_id] = {
            "gt": len(gts), "tp": len(matches),
            "gt20": sum(item["visibility_level"] == 20 for item in gts),
            "tp20": sum(gts[item["gt_index"]]["visibility_level"] == 20 for item in matches),
        }
    return matched_annotations, image_stats, false_positives


def bootstrap(
    baseline: dict[int, dict[str, int]],
    experiment: dict[int, dict[str, int]],
    *,
    seed: int = 20261026,
    replicates: int = 5000,
) -> dict[str, Any]:
    image_ids = np.asarray(sorted(baseline), dtype=np.int64)
    rng = np.random.default_rng(seed)
    overall: list[float] = []
    r20: list[float] = []
    for _ in range(replicates):
        sampled = rng.choice(image_ids, size=len(image_ids), replace=True)
        gt = sum(baseline[int(image_id)]["gt"] for image_id in sampled)
        gt20 = sum(baseline[int(image_id)]["gt20"] for image_id in sampled)
        overall.append(
            (sum(experiment[int(image_id)]["tp"] for image_id in sampled)
             - sum(baseline[int(image_id)]["tp"] for image_id in sampled)) / gt
        )
        r20.append(
            (sum(experiment[int(image_id)]["tp20"] for image_id in sampled)
             - sum(baseline[int(image_id)]["tp20"] for image_id in sampled)) / gt20
            if gt20 else 0.0
        )
    def summarize(values: list[float]) -> dict[str, float]:
        array = np.asarray(values)
        return {
            "mean": float(array.mean()),
            "ci95_low": float(np.quantile(array, 0.025)),
            "ci95_high": float(np.quantile(array, 0.975)),
            "probability_gt_zero": float((array > 0).mean()),
        }
    return {
        "replicates": replicates, "seed": seed,
        "overall_recall_difference": summarize(overall),
        "R20_difference": summarize(r20),
    }


def paired_rows(
    arm: str,
    configuration: str,
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    image_ids: list[int],
    baseline_matches: set[int],
    experiment_matches: set[int],
) -> list[dict[str, Any]]:
    rows = []
    for image_id in image_ids:
        for gt in ground_truth[image_id]:
            annotation_id = int(gt.annotation_id)
            baseline = annotation_id in baseline_matches
            experiment = annotation_id in experiment_matches
            outcome = (
                "both" if baseline and experiment else
                "full_only" if baseline else
                "experiment_only" if experiment else "neither"
            )
            width = gt.box[2] - gt.box[0]
            height = gt.box[3] - gt.box[1]
            area = width * height
            area_group = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            rows.append({
                "arm": arm, "configuration": configuration,
                "image_id": image_id, "annotation_id": annotation_id,
                "visibility": gt.visibility_level,
                "gt_width": width, "gt_height": height, "gt_area": area,
                "area_group": area_group, "outcome": outcome,
            })
    return rows


def draw_panel(
    image: Image.Image,
    title: str,
    ground_truth: list[EvaluationGroundTruth],
    predictions: list[EvaluationPrediction],
    threshold: float,
) -> Image.Image:
    panel = image.copy()
    draw = ImageDraw.Draw(panel)
    for gt in ground_truth:
        draw.rectangle(gt.box, outline="lime", width=4)
        draw.text((gt.box[0], max(0, gt.box[1] - 15)), f"GT v{gt.visibility_level}", fill="lime")
    for prediction in predictions:
        if prediction.confidence >= threshold:
            draw.rectangle(prediction.box, outline="red", width=3)
            draw.text((prediction.box[0], prediction.box[3] + 2), f"{prediction.confidence:.2f}", fill="red")
    draw.rectangle((0, 0, min(720, panel.width), 30), fill="black")
    draw.text((8, 8), title, fill="white")
    return panel


def gallery(
    output_dir: Path,
    root: Path,
    manifest: dict[int, dict[str, Any]],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[str, dict[int, list[EvaluationPrediction]]],
    thresholds: dict[str, float],
    pair_rows: list[dict[str, Any]],
    arm: str,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for configuration in ("tiled", "full_plus_grid2"):
        for outcome in ("experiment_only", "full_only"):
            subset = [
                row for row in pair_rows
                if row["arm"] == arm and row["configuration"] == configuration
                and row["outcome"] == outcome
            ]
            seen: set[int] = set()
            for row in sorted(subset, key=lambda item: (item["visibility"], item["gt_area"])):
                if row["image_id"] not in seen:
                    selected.append(row); seen.add(row["image_id"])
                if len(seen) == 2:
                    break
    gallery_dir = output_dir / "visualizations"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for number, row in enumerate(selected, 1):
        image_id = int(row["image_id"])
        with Image.open(root / "images" / manifest[image_id]["file_name"]) as opened:
            source = opened.convert("RGB")
        configuration = str(row["configuration"])
        panels = [
            draw_panel(source, f"{arm}: full", ground_truth[image_id], predictions["full"][image_id], thresholds["full"]),
            draw_panel(source, f"{arm}: {configuration}", ground_truth[image_id], predictions[configuration][image_id], thresholds[configuration]),
        ]
        canvas = Image.new("RGB", (source.width * 2, source.height))
        canvas.paste(panels[0], (0, 0)); canvas.paste(panels[1], (source.width, 0))
        canvas.thumbnail((2400, 1400))
        name = f"{number:02d}_{arm}_{configuration}_{row['outcome']}_img{image_id}_ann{row['annotation_id']}.jpg"
        canvas.save(gallery_dir / name, quality=91)
        index.append({"file": f"visualizations/{name}", **row})
    return index


def plot_sweeps(
    output_dir: Path,
    split: str,
    sweeps: dict[str, dict[str, dict[str, Any]]],
) -> None:
    for visibility, suffix, label in (
        (None, "recall", "Recall"), ("20", "r20", "Recall visibility 20"),
        ("40", "r40", "Recall visibility 40"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for axis, arm in zip(axes, ("frozen", "lora")):
            for configuration, sweep in sweeps[arm].items():
                points = []
                for row in sweep["rows"]:
                    value = row["overall"]["recall"] if visibility is None else row["by_visibility"].get(visibility, {}).get("recall", 0.0)
                    points.append((row["false_positives_per_image"], value))
                points.sort()
                axis.plot([x for x, _ in points], [y for _, y in points], label=configuration)
            axis.axvline(0.425, color="gray", linestyle="--", linewidth=1)
            axis.set_xlim(0, 1.0); axis.set_ylim(0, 1.0)
            axis.set_title(arm); axis.set_xlabel("False positives per image")
            axis.grid(alpha=0.2); axis.legend(fontsize=8)
        axes[0].set_ylabel(label)
        fig.tight_layout(); fig.savefig(output_dir / f"{split}_{suffix}_vs_fp.png", dpi=180); plt.close(fig)


def metadata_cost(metadata_path: Path) -> dict[str, float]:
    data = read_json(metadata_path)
    return {
        "seconds_per_image": float(data["seconds_per_image"]),
        "tiles_per_image": float(data.get("tiles_per_image", 1.0)),
        "duplicates_removed_per_image": float(data.get("duplicates_removed", 0)) / int(data["images"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument(
        "--full-input-root", type=Path, required=True,
        help="Existing raw-export root containing {split}_{arm}/ canonical outputs",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    split_data = {}
    for split, manifest_path in (("calibration200", args.calibration_manifest), ("holdout1200", args.holdout_manifest)):
        split_data[split] = load_dataset(args.root, manifest_path)

    all_predictions: dict[str, dict[str, dict[str, dict[int, list[EvaluationPrediction]]]]] = defaultdict(lambda: defaultdict(dict))
    costs: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    merged_removed: dict[str, dict[str, int]] = defaultdict(dict)
    split = "calibration200"
    image_ids = split_data[split][0]
    for arm in ("frozen", "lora"):
        for configuration in ("full", "grid2", "grid3"):
            source_dir = (
                args.full_input_root / f"{split}_{arm}"
                if configuration == "full"
                else args.input_root / f"{split}_{arm}_{configuration}"
            )
            filename = "canonical_predictions_coco.json" if configuration == "full" else "predictions_coco.json"
            all_predictions[split][arm][configuration] = load_predictions(source_dir / filename, image_ids)
            costs[split][arm][configuration] = metadata_cost(source_dir / "metadata.json")
        merged, removed = merge_predictions(
            all_predictions[split][arm]["full"],
            all_predictions[split][arm]["grid2"], image_ids,
        )
        all_predictions[split][arm]["full_plus_grid2"] = merged
        merged_removed[split][arm] = removed
        costs[split][arm]["full_plus_grid2"] = {
            "seconds_per_image": costs[split][arm]["full"]["seconds_per_image"] + costs[split][arm]["grid2"]["seconds_per_image"],
            "tiles_per_image": 1.0 + costs[split][arm]["grid2"]["tiles_per_image"],
            "duplicates_removed_per_image": removed / len(image_ids),
        }

    calibration_rows: list[dict[str, Any]] = []
    calibration_metrics: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    calibration_sweeps: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for arm in ("frozen", "lora"):
        image_ids, gt, _ = split_data["calibration200"]
        for configuration in ("full", "grid2", "grid3", "full_plus_grid2"):
            coco, sweep = evaluate_ranked(image_ids, gt, all_predictions["calibration200"][arm][configuration])
            calibration_metrics[arm][configuration] = coco
            calibration_sweeps[arm][configuration] = sweep
            for budget in FP_BUDGETS:
                metric = sweep["matched_false_positive_budgets"][str(budget)]
                if metric is not None:
                    calibration_rows.append(row_from_metric(
                        arm, "calibration200", configuration, budget, metric, coco,
                        locked=False, **costs["calibration200"][arm][configuration],
                    ))
    selected_tiled = {arm: select_tiled(calibration_rows, arm) for arm in ("frozen", "lora")}
    write_csv(args.output_dir / "calibration_comparison.csv", calibration_rows)
    plot_sweeps(args.output_dir, "calibration200", calibration_sweeps)

    # Holdout inference is intentionally required only for grid2 (the fixed
    # full+tile arm) and the tiled configuration selected on calibration200.
    split = "holdout1200"
    image_ids = split_data[split][0]
    for arm in ("frozen", "lora"):
        required = {"full", "grid2", selected_tiled[arm]}
        for configuration in required:
            source_dir = (
                args.full_input_root / f"{split}_{arm}"
                if configuration == "full"
                else args.input_root / f"{split}_{arm}_{configuration}"
            )
            filename = "canonical_predictions_coco.json" if configuration == "full" else "predictions_coco.json"
            all_predictions[split][arm][configuration] = load_predictions(source_dir / filename, image_ids)
            costs[split][arm][configuration] = metadata_cost(source_dir / "metadata.json")
        merged, removed = merge_predictions(
            all_predictions[split][arm]["full"],
            all_predictions[split][arm]["grid2"], image_ids,
        )
        all_predictions[split][arm]["full_plus_grid2"] = merged
        merged_removed[split][arm] = removed
        costs[split][arm]["full_plus_grid2"] = {
            "seconds_per_image": costs[split][arm]["full"]["seconds_per_image"] + costs[split][arm]["grid2"]["seconds_per_image"],
            "tiles_per_image": 1.0 + costs[split][arm]["grid2"]["tiles_per_image"],
            "duplicates_removed_per_image": removed / len(image_ids),
        }

    holdout_rows: list[dict[str, Any]] = []
    posthoc_rows: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    bootstrap_results: dict[str, dict[str, Any]] = defaultdict(dict)
    holdout_sweeps: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    gallery_rows: list[dict[str, Any]] = []
    for arm in ("frozen", "lora"):
        image_ids, gt, manifest = split_data["holdout1200"]
        labels = {
            "full": "full",
            "tiled": selected_tiled[arm],
            "full_plus_grid2": "full_plus_grid2",
        }
        arm_predictions = {
            label: all_predictions["holdout1200"][arm][configuration]
            for label, configuration in labels.items()
        }
        arm_thresholds: dict[str, float] = {}
        arm_matches: dict[str, set[int]] = {}
        arm_stats: dict[str, dict[int, dict[str, int]]] = {}
        for label, configuration in labels.items():
            predictions = arm_predictions[label]
            coco, sweep = evaluate_ranked(image_ids, gt, predictions)
            holdout_sweeps[arm][label] = sweep
            flat = [item for image_id in image_ids for item in predictions[image_id]]
            (args.output_dir / f"{arm}_{label}_holdout_predictions_coco.json").write_text(
                json.dumps(predictions_to_coco_results(flat)) + "\n", encoding="utf-8"
            )
            for budget in FP_BUDGETS:
                calibration_metric = calibration_sweeps[arm][configuration]["matched_false_positive_budgets"][str(budget)]
                threshold = float(calibration_metric["confidence_threshold"])
                locked = evaluate_custom_metrics(gt, predictions, image_ids, threshold, 0.50)
                holdout_rows.append(row_from_metric(
                    arm, "holdout1200", label, budget, locked, coco,
                    locked=True, **costs["holdout1200"][arm][configuration],
                ))
                diagnostic = sweep["matched_false_positive_budgets"][str(budget)]
                if diagnostic is not None:
                    posthoc_rows.append(row_from_metric(
                        arm, "holdout1200_posthoc", label, budget, diagnostic, coco,
                        locked=False, **costs["holdout1200"][arm][configuration],
                    ))
                if budget == 0.425:
                    arm_thresholds[label] = threshold
            matches, stats, _ = match_stats(image_ids, gt, predictions, arm_thresholds[label])
            arm_matches[label] = matches; arm_stats[label] = stats
        for label in ("tiled", "full_plus_grid2"):
            rows = paired_rows(arm, label, gt, image_ids, arm_matches["full"], arm_matches[label])
            paired.extend(rows)
            bootstrap_results[arm][label] = bootstrap(arm_stats["full"], arm_stats[label])
        gallery_rows.extend(gallery(
            args.output_dir, args.root, manifest, gt, arm_predictions,
            arm_thresholds, paired, arm,
        ))
    write_csv(args.output_dir / "holdout_locked_comparison.csv", holdout_rows)
    write_csv(args.output_dir / "holdout_posthoc_matched_budget_diagnostic.csv", posthoc_rows)
    write_csv(args.output_dir / "per_gt_comparison.csv", paired)
    write_csv(args.output_dir / "visualization_index.csv", gallery_rows)
    plot_sweeps(args.output_dir, "holdout1200_posthoc", holdout_sweeps)

    area_breakdown = []
    for arm in ("frozen", "lora"):
        for configuration in ("tiled", "full_plus_grid2"):
            subset = [row for row in paired if row["arm"] == arm and row["configuration"] == configuration]
            for area_group in ("small", "medium", "large"):
                group = [row for row in subset if row["area_group"] == area_group]
                area_breakdown.append({
                    "arm": arm, "configuration": configuration, "area_group": area_group,
                    "GT": len(group),
                    "full_recall": sum(row["outcome"] in ("both", "full_only") for row in group) / len(group) if group else 0.0,
                    "experiment_recall": sum(row["outcome"] in ("both", "experiment_only") for row in group) / len(group) if group else 0.0,
                    "recovered": sum(row["outcome"] == "experiment_only" for row in group),
                    "lost": sum(row["outcome"] == "full_only" for row in group),
                })
    write_csv(args.output_dir / "area_breakdown.csv", area_breakdown)
    summary = {
        "status": "calibration200-selected, holdout1200-locked tiled-inference evaluation",
        "selected_tiled_configuration": selected_tiled,
        "protocol": {
            "IoU": 0.50,
            "candidate_floor": 0.001,
            "local_and_cross_source_nms_iou": 0.50,
            "max_detections": 300,
            "tile_overlap_fraction": 0.20,
            "threshold_selection": "calibration200 only",
            "holdout_parameter_tuning": False,
            "splits": "image-disjoint but not proven scene-disjoint",
        },
        "calibration_rows": calibration_rows,
        "holdout_locked_rows": holdout_rows,
        "holdout_posthoc_rows": posthoc_rows,
        "paired_counts": {
            arm: {
                configuration: dict(Counter(
                    row["outcome"] for row in paired
                    if row["arm"] == arm and row["configuration"] == configuration
                ))
                for configuration in ("tiled", "full_plus_grid2")
            }
            for arm in ("frozen", "lora")
        },
        "bootstrap": bootstrap_results,
        "merged_duplicates_removed": merged_removed,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "selected_tiled_configuration": selected_tiled,
        "paired_counts": summary["paired_counts"],
        "bootstrap": bootstrap_results,
    }, indent=2))


if __name__ == "__main__":
    main()
