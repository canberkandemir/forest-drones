#!/usr/bin/env python3
"""Calibrate MVR-FCOS post-processing on calibration200 and lock holdout1200."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou, greedy_match
from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    annotations_to_eval_ground_truth,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
    predictions_to_coco_results,
)
from forestpersons.mvr_postprocessing import (
    PREDECLARED_CONFIGS,
    PostprocessConfig,
    candidate_scores,
    postprocess_candidates,
)
from scripts.evaluate_dinov3_mvr_fcos import FP_BUDGETS, THRESHOLDS


class RawCandidates:
    def __init__(self, path: Path) -> None:
        data = np.load(path)
        self.image_ids = data["image_ids"]
        self.offsets = data["offsets"]
        self.boxes = data["boxes"]
        self.class_scores = data["class_scores"]
        self.centerness_scores = data["centerness_scores"]
        self.flat_indices = data["flat_indices"]
        self.lookup = {int(image_id): index for index, image_id in enumerate(self.image_ids)}

    def image(self, image_id: int) -> dict[str, np.ndarray]:
        index = self.lookup[image_id]
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        return {
            "boxes": self.boxes[start:end],
            "class_scores": self.class_scores[start:end],
            "centerness_scores": self.centerness_scores[start:end],
            "flat_indices": self.flat_indices[start:end],
        }


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def load_dataset(
    root: Path, manifest_path: Path
) -> tuple[list[int], dict[int, list[EvaluationGroundTruth]], dict[int, dict[str, Any]]]:
    dataset = ForestPersonsDataset(root, split="val")
    samples = {int(sample.image_id): sample for sample in dataset.samples}
    items = read_json(manifest_path)["images"]
    image_ids: list[int] = []
    ground_truth: dict[int, list[EvaluationGroundTruth]] = {}
    manifest: dict[int, dict[str, Any]] = {}
    for item in items:
        image_id = int(item["image_id"])
        sample = samples[image_id]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest mismatch for image_id={image_id}")
        image_ids.append(image_id); manifest[image_id] = item
        ground_truth[image_id] = annotations_to_eval_ground_truth(image_id, sample.annotations)
    return image_ids, ground_truth, manifest


def build_predictions(
    raw: RawCandidates, image_ids: list[int], config: PostprocessConfig
) -> tuple[dict[int, list[EvaluationPrediction]], dict[str, Any]]:
    predictions: dict[int, list[EvaluationPrediction]] = {}
    floor_total = topk_total = nms_total = 0
    started = time.perf_counter()
    for image_id in image_ids:
        candidates = raw.image(image_id)
        result = postprocess_candidates(
            candidates["boxes"], candidates["class_scores"],
            candidates["centerness_scores"], config,
        )
        predictions[image_id] = [
            EvaluationPrediction(image_id=image_id, box=box.tolist(), confidence=float(score))
            for box, score in zip(result["boxes"], result["scores"])
        ]
        floor_total += int(result["floor_count"])
        topk_total += int(result["topk_count"])
        nms_total += int(result["nms_count"])
    elapsed = time.perf_counter() - started
    return predictions, {
        "raw_candidates": int(sum(len(raw.image(image_id)["boxes"]) for image_id in image_ids)),
        "after_candidate_floor": floor_total, "after_topk": topk_total,
        "after_nms_and_max_detections": nms_total,
        "postprocessing_seconds": elapsed,
        "postprocessing_seconds_per_image": elapsed / len(image_ids),
    }


def evaluate_ranked(
    image_ids: list[int],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    flat_gt = [item for image_id in image_ids for item in ground_truth[image_id]]
    flat_predictions = [item for image_id in image_ids for item in predictions[image_id]]
    coco = evaluate_coco_style(flat_gt, flat_predictions, image_ids)
    sweep = evaluate_confidence_sweep(
        ground_truth, predictions, image_ids, THRESHOLDS,
        iou_threshold=0.50, fp_budgets=FP_BUDGETS,
    )
    return {
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"],
    }, sweep


def result_row(
    arm: str, split: str, config: PostprocessConfig, coco: dict[str, Any],
    metric: dict[str, Any], budget: float, stage: dict[str, Any], locked: bool,
) -> dict[str, Any]:
    by_visibility = metric["by_visibility"]
    return {
        "arm": arm, "split": split, "method": config.name, "fp_budget": budget,
        "threshold": metric["confidence_threshold"], "threshold_locked_from_calibration": locked,
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"], "AR100": coco["AR100"],
        "true_positives": metric["overall"]["true_positives"],
        "false_positives": metric["overall"]["false_positives"],
        "false_negatives": metric["overall"]["false_negatives"],
        "recall": metric["overall"]["recall"], "precision": metric["overall"]["precision"],
        "R20": by_visibility.get("20", {}).get("recall", 0.0),
        "R40": by_visibility.get("40", {}).get("recall", 0.0),
        "R70": by_visibility.get("70", {}).get("recall", 0.0),
        "R100": by_visibility.get("100", {}).get("recall", 0.0),
        "false_positives_per_image": metric["false_positives_per_image"],
        "fp_budget_satisfied": metric["false_positives_per_image"] <= budget,
        "postprocessing_seconds_per_image": stage["postprocessing_seconds_per_image"],
    }


def select_method(calibration_rows: list[dict[str, Any]], arm: str) -> str:
    eligible = [
        row for row in calibration_rows
        if row["arm"] == arm and row["fp_budget"] == 0.425 and row["fp_budget_satisfied"]
    ]
    chosen = max(
        eligible,
        key=lambda row: (row["recall"], row["R20"] + row["R40"], row["precision"], row["method"] == "baseline"),
    )
    return str(chosen["method"])


def matched_annotations(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    image_ids: list[int], threshold: float,
) -> tuple[set[int], dict[int, dict[str, int]]]:
    matched: set[int] = set()
    image_stats: dict[int, dict[str, int]] = {}
    for image_id in image_ids:
        gts = [
            {"box": gt.box, "annotation_id": int(gt.annotation_id), "visibility_level": gt.visibility_level}
            for gt in ground_truth[image_id]
        ]
        preds = [
            {"box": pred.box, "confidence": pred.confidence}
            for pred in predictions[image_id] if pred.confidence >= threshold
        ]
        matches, _, matched_pred = greedy_match(gts, preds, 0.50)
        for item in matches:
            matched.add(int(gts[item["gt_index"]]["annotation_id"]))
        image_stats[image_id] = {
            "gt": len(gts), "tp": len(matches), "fp": len(preds) - len(matched_pred),
            "gt20": sum(gt["visibility_level"] == 20 for gt in gts),
            "tp20": sum(gts[item["gt_index"]]["visibility_level"] == 20 for item in matches),
        }
    return matched, image_stats


def bootstrap_difference(
    baseline: dict[int, dict[str, int]], selected: dict[int, dict[str, int]],
    seed: int = 20261025, replicates: int = 5000,
) -> dict[str, Any]:
    image_ids = np.asarray(sorted(baseline), dtype=np.int64)
    rng = np.random.default_rng(seed)
    overall: list[float] = []; r20: list[float] = []
    for _ in range(replicates):
        sample = rng.choice(image_ids, size=len(image_ids), replace=True)
        gt = sum(baseline[int(i)]["gt"] for i in sample)
        gt20 = sum(baseline[int(i)]["gt20"] for i in sample)
        overall.append(
            (sum(selected[int(i)]["tp"] for i in sample) - sum(baseline[int(i)]["tp"] for i in sample)) / gt
        )
        r20.append(
            (sum(selected[int(i)]["tp20"] for i in sample) - sum(baseline[int(i)]["tp20"] for i in sample)) / gt20
            if gt20 else 0.0
        )
    def summarize(values: list[float]) -> dict[str, float]:
        array = np.asarray(values)
        return {
            "mean": float(array.mean()), "ci95_low": float(np.quantile(array, 0.025)),
            "ci95_high": float(np.quantile(array, 0.975)), "probability_gt_zero": float((array > 0).mean()),
        }
    return {"replicates": replicates, "seed": seed, "overall_recall_difference": summarize(overall), "R20_difference": summarize(r20)}


def per_gt_comparison(
    ground_truth: dict[int, list[EvaluationGroundTruth]], image_ids: list[int],
    baseline_matches: set[int], selected_matches: set[int], arm: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for image_id in image_ids:
        for gt in ground_truth[image_id]:
            annotation_id = int(gt.annotation_id)
            baseline = annotation_id in baseline_matches; selected = annotation_id in selected_matches
            outcome = "both" if baseline and selected else "baseline_only" if baseline else "selected_only" if selected else "neither"
            rows.append({
                "arm": arm, "image_id": image_id, "annotation_id": annotation_id,
                "visibility": gt.visibility_level, "paired_outcome": outcome,
                "gt_x1": gt.box[0], "gt_y1": gt.box[1], "gt_x2": gt.box[2], "gt_y2": gt.box[3],
            })
    return rows


def raw_failure_rows(
    arm: str, raw: RawCandidates, image_ids: list[int],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]], threshold: float,
    config: PostprocessConfig, matched: set[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for image_id in image_ids:
        candidates = raw.image(image_id)
        processed = postprocess_candidates(
            candidates["boxes"], candidates["class_scores"], candidates["centerness_scores"], config
        )
        scores = candidate_scores(
            torch.from_numpy(candidates["boxes"]), torch.from_numpy(candidates["class_scores"]),
            torch.from_numpy(candidates["centerness_scores"]), config.score_formula,
        ).numpy()
        topk = set(np.asarray(processed["topk_indices"]).tolist())
        retained = set(np.asarray(processed["indices"]).tolist())
        retained_score = {
            int(index): float(score) for index, score in zip(processed["indices"], processed["scores"])
        }
        for gt in ground_truth[image_id]:
            annotation_id = int(gt.annotation_id)
            if annotation_id in matched:
                continue
            ious = np.asarray([box_iou(gt.box, box.tolist()) for box in candidates["boxes"]])
            best = int(np.argmax(ious)); best_iou = float(ious[best])
            if best_iou < 0.10:
                reason = "no_meaningful_raw_overlap"
            elif best_iou < 0.50:
                reason = "localization_below_iou50"
            elif best not in topk:
                reason = "removed_by_topk"
            elif best not in retained:
                reason = "removed_by_nms"
            elif retained_score[best] < threshold:
                reason = "retained_below_final_threshold"
            else:
                reason = "one_to_one_matching_competition"
            rows.append({
                "arm": arm, "image_id": image_id, "annotation_id": annotation_id,
                "visibility": gt.visibility_level, "best_raw_iou": best_iou,
                "best_raw_score": float(scores[best]), "failure_stage": reason,
                "best_flat_index": int(candidates["flat_indices"][best]),
            })
    return rows


def render_gallery(
    output_dir: Path, root: Path, manifest: dict[int, dict[str, Any]],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    baseline_predictions: dict[int, list[EvaluationPrediction]], baseline_threshold: float,
    selected_predictions: dict[int, list[EvaluationPrediction]], selected_threshold: float,
    paired_rows: list[dict[str, Any]], arm: str,
) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    for outcome in ("selected_only", "baseline_only", "neither"):
        subset = sorted(
            [row for row in paired_rows if row["arm"] == arm and row["paired_outcome"] == outcome],
            key=lambda row: (int(row["visibility"]), int(row["image_id"])),
        )
        seen: set[int] = set()
        for row in subset:
            if int(row["image_id"]) in seen:
                continue
            chosen.append(row); seen.add(int(row["image_id"]))
            if len(seen) == 3:
                break
    gallery = output_dir / "visualizations"; gallery.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    for number, row in enumerate(chosen, 1):
        image_id = int(row["image_id"])
        with Image.open(root / "images" / manifest[image_id]["file_name"]) as opened:
            source = opened.convert("RGB")
        panels = []
        for title, predictions, threshold in (
            ("baseline", baseline_predictions[image_id], baseline_threshold),
            ("selected post-processing", selected_predictions[image_id], selected_threshold),
        ):
            panel = source.copy(); draw = ImageDraw.Draw(panel)
            for gt in ground_truth[image_id]:
                draw.rectangle(gt.box, outline="lime", width=4)
                draw.text((gt.box[0], max(0, gt.box[1] - 14)), f"GT v{gt.visibility_level}", fill="lime")
            for pred in predictions:
                if pred.confidence >= threshold:
                    draw.rectangle(pred.box, outline="red", width=3)
                    draw.text((pred.box[0], pred.box[3] + 2), f"{pred.confidence:.2f}", fill="red")
            draw.rectangle((0, 0, min(600, panel.width), 28), fill="black"); draw.text((8, 7), title, fill="white")
            panels.append(panel)
        canvas = Image.new("RGB", (source.width * 2, source.height)); canvas.paste(panels[0], (0, 0)); canvas.paste(panels[1], (source.width, 0))
        canvas.thumbnail((2400, 1400))
        filename = f"{number:02d}_{arm}_{row['paired_outcome']}_img{image_id}_ann{row['annotation_id']}.jpg"
        canvas.save(gallery / filename, quality=91)
        index.append({"file": f"visualizations/{filename}", **row})
    return index


def plot_sweeps(
    sweeps: dict[str, dict[str, dict[str, Any]]],
    methods: dict[str, list[str]],
    output_dir: Path,
    prefix: str,
) -> None:
    for visibility_key, filename, ylabel in (
        (None, "recall_vs_fp.png", "Overall recall"),
        ("20", "r20_vs_fp.png", "Recall at visibility 20%"),
        ("40", "r40_vs_fp.png", "Recall at visibility 40%"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for axis, arm in zip(axes, ("frozen", "lora")):
            for method in methods[arm]:
                rows = sweeps[arm][method]["rows"]
                points = []
                for row in rows:
                    recall = (
                        row["overall"]["recall"] if visibility_key is None
                        else row["by_visibility"].get(visibility_key, {}).get("recall", 0.0)
                    )
                    points.append((row["false_positives_per_image"], recall))
                points.sort()
                axis.plot([x for x, _ in points], [y for _, y in points], label=method)
            for budget in FP_BUDGETS:
                axis.axvline(budget, color="gray", alpha=0.25, linewidth=0.8)
            axis.set_xlim(0, 0.8); axis.set_ylim(0, 1.0)
            axis.set_title(arm); axis.set_xlabel("False positives per image")
            axis.grid(alpha=0.2); axis.legend(fontsize=7)
        axes[0].set_ylabel(ylabel)
        fig.tight_layout(); fig.savefig(output_dir / f"{prefix}_{filename}", dpi=180); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--calibration-frozen", type=Path, required=True)
    parser.add_argument("--calibration-lora", type=Path, required=True)
    parser.add_argument("--holdout-frozen", type=Path, required=True)
    parser.add_argument("--holdout-lora", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    calibration_ids, calibration_gt, _ = load_dataset(args.root, args.calibration_manifest)
    holdout_ids, holdout_gt, holdout_manifest = load_dataset(args.root, args.holdout_manifest)
    raw_paths = {
        "frozen": {"calibration": args.calibration_frozen, "holdout": args.holdout_frozen},
        "lora": {"calibration": args.calibration_lora, "holdout": args.holdout_lora},
    }
    calibration_rows: list[dict[str, Any]] = []
    calibration_details: dict[str, dict[str, Any]] = defaultdict(dict)
    for arm in ("frozen", "lora"):
        raw = RawCandidates(raw_paths[arm]["calibration"])
        for config in PREDECLARED_CONFIGS:
            predictions, stage = build_predictions(raw, calibration_ids, config)
            coco, sweep = evaluate_ranked(calibration_ids, calibration_gt, predictions)
            calibration_details[arm][config.name] = {"coco": coco, "sweep": sweep, "stage": stage}
            for budget in FP_BUDGETS:
                metric = sweep["matched_false_positive_budgets"][str(budget)]
                if metric is not None:
                    calibration_rows.append(result_row(arm, "calibration200", config, coco, metric, budget, stage, False))
    selected = {arm: select_method(calibration_rows, arm) for arm in ("frozen", "lora")}
    write_csv(args.output_dir / "calibration_all_methods.csv", calibration_rows)

    holdout_rows: list[dict[str, Any]] = []
    holdout_diagnostic_rows: list[dict[str, Any]] = []
    holdout_sweeps: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    holdout_predictions: dict[str, dict[str, dict[int, list[EvaluationPrediction]]]] = defaultdict(dict)
    bootstrap: dict[str, Any] = {}; paired_rows: list[dict[str, Any]] = []; failure_rows: list[dict[str, Any]] = []
    gallery_index: list[dict[str, Any]] = []
    for arm in ("frozen", "lora"):
        raw = RawCandidates(raw_paths[arm]["holdout"])
        method_names = ["baseline"] + ([] if selected[arm] == "baseline" else [selected[arm]])
        metrics_by_method: dict[str, dict[str, Any]] = {}
        for method_name in method_names:
            config = next(item for item in PREDECLARED_CONFIGS if item.name == method_name)
            predictions, stage = build_predictions(raw, holdout_ids, config)
            holdout_predictions[arm][method_name] = predictions
            flat = [item for image_id in holdout_ids for item in predictions[image_id]]
            coco_data = evaluate_coco_style(
                [item for image_id in holdout_ids for item in holdout_gt[image_id]], flat, holdout_ids
            )
            coco = {"AP": coco_data["AP"], "AP50": coco_data["AP50"], "AP75": coco_data["AP75"], "AR100": coco_data["AR_by_max_dets"]["100"]}
            metrics_by_method[method_name] = {"coco": coco, "stage": stage}
            holdout_sweep = evaluate_confidence_sweep(
                holdout_gt, predictions, holdout_ids, THRESHOLDS,
                iou_threshold=0.50, fp_budgets=FP_BUDGETS,
            )
            holdout_sweeps[arm][method_name] = holdout_sweep
            (args.output_dir / f"{arm}_{method_name}_holdout_predictions_coco.json").write_text(
                json.dumps(predictions_to_coco_results(flat)) + "\n", encoding="utf-8"
            )
            for budget in FP_BUDGETS:
                calibration_metric = calibration_details[arm][method_name]["sweep"]["matched_false_positive_budgets"][str(budget)]
                threshold = float(calibration_metric["confidence_threshold"])
                locked = evaluate_custom_metrics(holdout_gt, predictions, holdout_ids, threshold, 0.50)
                holdout_rows.append(result_row(arm, "holdout1200", config, coco, locked, budget, stage, True))
                diagnostic = holdout_sweep["matched_false_positive_budgets"][str(budget)]
                if diagnostic is not None:
                    holdout_diagnostic_rows.append(
                        result_row(
                            arm, "holdout1200_posthoc_diagnostic", config, coco,
                            diagnostic, budget, stage, False,
                        )
                    )
        baseline_threshold = float(calibration_details[arm]["baseline"]["sweep"]["matched_false_positive_budgets"]["0.425"]["confidence_threshold"])
        selected_threshold = float(calibration_details[arm][selected[arm]]["sweep"]["matched_false_positive_budgets"]["0.425"]["confidence_threshold"])
        baseline_matches, baseline_stats = matched_annotations(
            holdout_gt, holdout_predictions[arm]["baseline"], holdout_ids, baseline_threshold
        )
        selected_matches, selected_stats = matched_annotations(
            holdout_gt, holdout_predictions[arm][selected[arm]], holdout_ids, selected_threshold
        )
        bootstrap[arm] = bootstrap_difference(baseline_stats, selected_stats)
        arm_paired = per_gt_comparison(holdout_gt, holdout_ids, baseline_matches, selected_matches, arm)
        paired_rows.extend(arm_paired)
        failure_rows.extend(raw_failure_rows(
            arm, raw, holdout_ids, holdout_gt, holdout_predictions[arm]["baseline"],
            baseline_threshold, PREDECLARED_CONFIGS[0], baseline_matches,
        ))
        gallery_index.extend(render_gallery(
            args.output_dir, args.root, holdout_manifest, holdout_gt,
            holdout_predictions[arm]["baseline"], baseline_threshold,
            holdout_predictions[arm][selected[arm]], selected_threshold,
            arm_paired, arm,
        ))
    write_csv(args.output_dir / "holdout_locked_results.csv", holdout_rows)
    write_csv(args.output_dir / "holdout_posthoc_matched_budget_diagnostic.csv", holdout_diagnostic_rows)
    write_csv(args.output_dir / "paired_per_gt.csv", paired_rows)
    write_csv(args.output_dir / "baseline_raw_failure_stages.csv", failure_rows)
    write_csv(args.output_dir / "visualization_index.csv", gallery_index)
    plot_sweeps(
        {
            arm: {method: details["sweep"] for method, details in calibration_details[arm].items()}
            for arm in ("frozen", "lora")
        },
        {arm: [config.name for config in PREDECLARED_CONFIGS] for arm in ("frozen", "lora")},
        args.output_dir,
        "calibration200",
    )
    plot_sweeps(
        holdout_sweeps,
        {
            arm: ["baseline"] + ([] if selected[arm] == "baseline" else [selected[arm]])
            for arm in ("frozen", "lora")
        },
        args.output_dir,
        "holdout1200_posthoc",
    )
    summary = {
        "status": "calibration200-selected, holdout1200-locked evaluation",
        "selection_rule": "highest calibration recall at FP/image<=0.425; tie low-visibility recall sum, precision, then baseline",
        "selected_methods": selected,
        "protocol": {
            "iou": 0.50, "fp_budgets": list(FP_BUDGETS),
            "calibration_images": len(calibration_ids), "holdout_images": len(holdout_ids),
            "holdout_thresholds_are_locked_from_calibration": True,
            "candidate_floor": 0.001,
        },
        "calibration_rows": calibration_rows,
        "holdout_rows": holdout_rows,
        "holdout_posthoc_diagnostic_rows": holdout_diagnostic_rows,
        "paired_counts": {
            arm: dict(Counter(row["paired_outcome"] for row in paired_rows if row["arm"] == arm))
            for arm in ("frozen", "lora")
        },
        "failure_stage_counts": {
            arm: dict(Counter(row["failure_stage"] for row in failure_rows if row["arm"] == arm))
            for arm in ("frozen", "lora")
        },
        "bootstrap": bootstrap,
        "limitations": [
            "Calibration200 and holdout1200 are exact-image-disjoint but not scene-disjoint.",
            "The detector checkpoints were trained on ForestPersons train5000 only.",
            "No holdout labels were used for method or threshold selection.",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_methods": selected, "paired_counts": summary["paired_counts"], "bootstrap": bootstrap}, indent=2))


if __name__ == "__main__":
    main()
