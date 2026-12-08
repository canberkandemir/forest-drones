#!/usr/bin/env python3
"""Create group-aware Phase 16A.15 diagnostics from locked saved predictions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou, xywh_to_xyxy
from forestpersons.evaluation import (
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_custom_metrics,
)
from forestpersons.scene_disjoint import bootstrap_group_gap, generalization_gap, verified_group


def load_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
    output: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        image_id = int(row["image_id"])
        output[image_id].append(EvaluationPrediction(
            image_id=image_id,
            box=xywh_to_xyxy([float(value) for value in row["bbox"]]),
            confidence=float(row["score"]),
        ))
    return output


def greedy_matches(gt: list[Any], predictions: list[EvaluationPrediction], threshold: float) -> tuple[set[int], int, list[EvaluationPrediction]]:
    remaining = set(range(len(gt)))
    matched: set[int] = set()
    false_predictions: list[EvaluationPrediction] = []
    selected = sorted((p for p in predictions if p.confidence >= threshold), key=lambda p: p.confidence, reverse=True)
    for prediction in selected:
        best = max(remaining, key=lambda index: box_iou(prediction.box, gt[index].box), default=None)
        if best is not None and box_iou(prediction.box, gt[best].box) >= 0.50:
            matched.add(best); remaining.remove(best)
        else:
            false_predictions.append(prediction)
    return matched, len(false_predictions), false_predictions


def group_rows(samples: list[Any], gt_by_image: dict[int, list[Any]], pred_by_image: dict[int, list[EvaluationPrediction]], threshold: float) -> list[dict[str, Any]]:
    grouped: dict[str, list[Any]] = defaultdict(list)
    for sample in samples:
        grouped[verified_group({"file_name": sample.file_name})].append(sample)
    rows = []
    for group, group_samples in sorted(grouped.items()):
        ids = [int(sample.image_id) for sample in group_samples]
        metrics = evaluate_custom_metrics(gt_by_image, pred_by_image, ids, threshold, 0.50)
        overall = metrics["overall"]
        rows.append({
            "group": group,
            "images": len(ids),
            "ground_truth": overall["ground_truth"],
            "true_positives": overall["true_positives"],
            "false_positives": overall["false_positives"],
            "false_negatives": overall["false_negatives"],
            "recall": overall["recall"],
            "precision": overall["precision"],
            "fp_per_image": metrics["false_positives_per_image"],
        })
    return rows


def subgroup_rows(samples: list[Any], gt_by_image: dict[int, list[Any]], pred_by_image: dict[int, list[EvaluationPrediction]], threshold: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sample_by_id = {int(sample.image_id): sample for sample in samples}
    matched_by_image: dict[int, set[int]] = {}
    for image_id, gt in gt_by_image.items():
        matched_by_image[image_id] = greedy_matches(gt, pred_by_image.get(image_id, []), threshold)[0]
    for attribute in ("visibility", "pose", "size", "season"):
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for image_id, gt in gt_by_image.items():
            sample = sample_by_id[image_id]
            season = verified_group({"file_name": sample.file_name}).split("_")[3] if len(verified_group({"file_name": sample.file_name}).split("_")) > 3 else "unknown"
            for index, item in enumerate(gt):
                width = item.box[2] - item.box[0]; height = item.box[3] - item.box[1]
                area = width * height
                values = {
                    "visibility": str(item.visibility_level),
                    "pose": str(item.pose or "unknown"),
                    "size": "small" if area < 32 ** 2 else ("medium" if area < 96 ** 2 else "large"),
                    "season": season,
                }
                key = values[attribute]
                counts[key]["ground_truth"] += 1
                if index in matched_by_image[image_id]: counts[key]["true_positives"] += 1
        for value, count in sorted(counts.items()):
            gt = count["ground_truth"]; tp = count["true_positives"]
            rows.append({"attribute": attribute, "value": value, "ground_truth": gt, "true_positives": tp, "false_negatives": gt - tp, "recall": tp / gt if gt else 0.0})
    return rows


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = list(image.convert("L").resize((9, 8)).getdata())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | int(pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return value


def near_duplicate_audit(first: list[Any], second: list[Any], max_hamming: int = 2) -> dict[str, Any]:
    first_hashes = [(sample.file_name, dhash(sample.image_path)) for sample in first]
    second_hashes = [(sample.file_name, dhash(sample.image_path)) for sample in second]
    candidates = []
    for first_name, first_hash in first_hashes:
        for second_name, second_hash in second_hashes:
            distance = (first_hash ^ second_hash).bit_count()
            if distance <= max_hamming:
                candidates.append({"first": first_name, "second": second_name, "hamming": distance})
    return {"algorithm": "64-bit grayscale dHash", "candidate_threshold": max_hamming, "candidate_count": len(candidates), "candidates": candidates, "interpretation": "suspected visual similarity only; not confirmed duplication"}


def draw_gallery(samples: list[Any], gt_by_image: dict[int, list[Any]], predictions: dict[str, dict[int, list[EvaluationPrediction]]], thresholds: dict[str, float], output: Path) -> None:
    categories: dict[str, tuple[Any, dict[str, set[int]]]] = {}
    for sample in samples:
        image_id = int(sample.image_id); gt = gt_by_image[image_id]
        matched = {name: greedy_matches(gt, model.get(image_id, []), thresholds[name])[0] for name, model in predictions.items()}
        labels = []
        if matched["baseline"] and matched["scene_disjoint"]: labels.append("both_detect")
        if matched["baseline"] - matched["scene_disjoint"]: labels.append("image_only")
        if matched["scene_disjoint"] - matched["baseline"]: labels.append("scene_only")
        if gt and not matched["baseline"] and not matched["scene_disjoint"]: labels.append("both_miss")
        for label in labels:
            categories.setdefault(label, (sample, matched))
    panels = []
    colors = {"baseline": "#00b7ff", "scene_disjoint": "#ff9500"}
    for label in ("both_detect", "image_only", "scene_only", "both_miss"):
        if label not in categories: continue
        sample, _ = categories[label]
        with Image.open(sample.image_path) as source:
            image = source.convert("RGB"); image.thumbnail((600, 360))
        sx = image.width / float(sample.width or image.width); sy = image.height / float(sample.height or image.height)
        draw = ImageDraw.Draw(image)
        for gt in gt_by_image[int(sample.image_id)]:
            draw.rectangle([gt.box[0]*sx, gt.box[1]*sy, gt.box[2]*sx, gt.box[3]*sy], outline="#00ff66", width=3)
        for model_name, model_predictions in predictions.items():
            for pred in model_predictions.get(int(sample.image_id), []):
                if pred.confidence < thresholds[model_name]: continue
                draw.rectangle([pred.box[0]*sx, pred.box[1]*sy, pred.box[2]*sx, pred.box[3]*sy], outline=colors[model_name], width=2)
        draw.rectangle([0, 0, image.width, 25], fill="black")
        draw.text((5, 5), f"{label} | group={verified_group({'file_name': sample.file_name})}", fill="white")
        panels.append(image)
    if not panels: return
    width = max(panel.width for panel in panels); height = sum(panel.height for panel in panels)
    sheet = Image.new("RGB", (width, height), "white"); y = 0
    for panel in panels: sheet.paste(panel, (0, y)); y += panel.height
    output.parent.mkdir(parents=True, exist_ok=True); sheet.save(output)


def draw_metric_charts(group_tables: dict[str, list[dict[str, Any]]], subgroup_tables: dict[str, list[dict[str, Any]]], output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    groups = [row["group"] for row in group_tables["baseline"]]
    baseline = {row["group"]: row for row in group_tables["baseline"]}
    scene = {row["group"]: row for row in group_tables["scene_disjoint"]}
    ordered = sorted(groups, key=lambda group: float(baseline[group]["recall"]))
    x = range(len(ordered))
    fig, axis = plt.subplots(figsize=(12, 4.5))
    axis.plot(x, [baseline[group]["recall"] for group in ordered], marker="o", label="image-disjoint")
    axis.plot(x, [scene[group]["recall"] for group in ordered], marker="o", label="scene-disjoint")
    axis.set(xlabel="Verified sequence folder (ordered by image-disjoint recall)", ylabel="Recall", ylim=(-0.03, 1.03), title="Locked evaluation recall by released sequence folder")
    axis.legend(); axis.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(output_dir / "scene_recall_variation.png", dpi=180); plt.close(fig)

    def visibility(model: str) -> dict[str, float]:
        return {row["value"]: row["recall"] for row in subgroup_tables[model] if row["attribute"] == "visibility"}
    first = visibility("baseline"); second = visibility("scene_disjoint"); labels = ["20", "40", "70", "100"]
    fig, axis = plt.subplots(figsize=(7.5, 4.5)); positions = list(range(len(labels))); width = 0.36
    axis.bar([value - width/2 for value in positions], [first[label] for label in labels], width, label="image-disjoint")
    axis.bar([value + width/2 for value in positions], [second[label] for label in labels], width, label="scene-disjoint")
    axis.set_xticks(positions, labels); axis.set(xlabel="Visibility label", ylabel="Recall", ylim=(0, 1), title="Visibility-specific recall on identical locked images")
    axis.legend(); axis.grid(axis="y", alpha=0.25); fig.tight_layout()
    fig.savefig(output_dir / "visibility_recall.png", dpi=180); plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows: return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    dataset = ForestPersonsDataset(args.root, split="train")
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    manifests = {name: json.loads((args.protocol_dir / f"{name}.json").read_text()) for name in ("image_disjoint_train400", "scene_disjoint_train400", "calibration100", "locked_evaluation200")}
    selected = {name: [by_id[int(row["image_id"])] for row in payload["images"]] for name, payload in manifests.items()}
    samples = selected["locked_evaluation200"]
    gt_by_image = {int(sample.image_id): annotations_to_eval_ground_truth(sample.image_id, sample.annotations) for sample in samples}
    evaluation = json.loads((args.evaluation_dir / "summary.json").read_text())
    predictions = {name: load_predictions(args.evaluation_dir / f"{name}_locked_evaluation200_predictions_coco.json") for name in ("baseline", "scene_disjoint")}
    thresholds = {name: float(evaluation["calibration_selection"]["candidates"][name]["threshold"]) for name in predictions}
    group_tables = {name: group_rows(samples, gt_by_image, prediction, thresholds[name]) for name, prediction in predictions.items()}
    subgroup_tables = {name: subgroup_rows(samples, gt_by_image, prediction, thresholds[name]) for name, prediction in predictions.items()}
    for name in predictions:
        write_csv(args.output_dir / f"{name}_group_metrics.csv", group_tables[name])
        write_csv(args.output_dir / f"{name}_subgroup_metrics.csv", subgroup_tables[name])
    locked = {}
    for name, model in evaluation["models"].items():
        ranked = model["locked_evaluation200"]
        op = ranked["locked_metrics"]["0.425"]
        locked[name] = {"AP": ranked["AP"], "AP50": ranked["AP50"], "AP75": ranked["AP75"], "AR100": ranked["AR100"], "recall": op["overall"]["recall"], "precision": op["overall"]["precision"], "R20": op["by_visibility"]["20"]["recall"], "R40": op["by_visibility"]["40"]["recall"], "R70": op["by_visibility"]["70"]["recall"], "R100": op["by_visibility"]["100"]["recall"], "FP_per_image": op["false_positives_per_image"], "threshold": op["confidence_threshold"]}
    summary = {
        "protocol": evaluation["protocol"],
        "locked_metrics": locked,
        "generalization_gap_scene_minus_image": generalization_gap(locked["baseline"], locked["scene_disjoint"]),
        "relative_retention": {metric: locked["scene_disjoint"][metric] / locked["baseline"][metric] if locked["baseline"][metric] else None for metric in ("AP", "AP75", "AR100", "recall", "R20", "R40")},
        "paired_group_bootstrap": bootstrap_group_gap(group_tables["baseline"], group_tables["scene_disjoint"], seed=args.seed),
        "near_duplicate_audit": near_duplicate_audit(selected["scene_disjoint_train400"], samples),
        "group_counts": {name: len(rows) for name, rows in group_tables.items()},
        "subgroups": subgroup_tables,
        "paired_at_0.425": evaluation["paired_at_0.425"],
        "calibration_transfer": {name: {"calibration_fp_per_image": evaluation["calibration_selection"]["candidates"][name]["FP_per_image"], "evaluation_fp_per_image": locked[name]["FP_per_image"], "absolute_error": locked[name]["FP_per_image"] - evaluation["calibration_selection"]["candidates"][name]["FP_per_image"], "budget_satisfied_on_evaluation": locked[name]["FP_per_image"] <= 0.425} for name in predictions},
        "uncertainty_extension": {"status": "not_executed", "reason": "Phase 16A.14 uncertainty evidence was produced by different checkpoints/prediction sets; no compatible locked uncertainty scores exist for these newly trained heads."},
    }
    (args.output_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "locked_metrics.csv", [{"model": name, **values} for name, values in locked.items()])
    draw_gallery(samples, gt_by_image, predictions, thresholds, args.output_dir / "visualizations" / "matched_examples.png")
    draw_metric_charts(group_tables, subgroup_tables, args.output_dir / "visualizations")
    print(json.dumps({"output": str(args.output_dir), "locked_metrics": locked, "gap": summary["generalization_gap_scene_minus_image"], "near_duplicate_candidates": summary["near_duplicate_audit"]["candidate_count"]}, indent=2))


if __name__ == "__main__":
    main()
