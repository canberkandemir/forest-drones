#!/usr/bin/env python3
"""Build Phase 16A.11 scalar diagnostics and genuine local galleries."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from forestpersons.detection import box_iou, evaluate_image_matches
from forestpersons.evaluation import EvaluationPrediction
from forestpersons.thermal_preprocessing import ThermalPreprocessingConfig, preprocess_thermal


def load_summary(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "summary.json").read_text(encoding="utf-8"))


def load_predictions(path: Path) -> dict[int, list[EvaluationPrediction]]:
    result: dict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        x, y, width, height = map(float, row["bbox"])
        result[int(row["image_id"])].append(EvaluationPrediction(
            image_id=int(row["image_id"]),
            box=[x, y, x + width, y + height],
            confidence=float(row["score"]),
        ))
    return result


def load_gt(root: Path) -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    payload = json.loads((root / "annotations" / "val.json").read_text(encoding="utf-8"))
    images = {int(row["id"]): row for row in payload["images"]}
    gt: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in payload["annotations"]:
        x, y, width, height = map(float, row["bbox"])
        gt[int(row["image_id"])].append({
            "annotation_id": int(row["id"]),
            "box": [x, y, x + width, y + height],
            "visibility": int(row["visibility_level"]),
            "pose": str(row["pose"]),
            "area": width * height,
        })
    return images, gt


def matched_annotations(
    gt: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[EvaluationPrediction]],
    threshold: float,
    iou_threshold: float = 0.50,
) -> set[tuple[int, int]]:
    matched: set[tuple[int, int]] = set()
    for image_id, rows in gt.items():
        selected = [
            {"box": item.box, "confidence": item.confidence}
            for item in predictions.get(image_id, []) if item.confidence >= threshold
        ]
        matches, _unmatched_gt, _unmatched_pred, _overall, _visibility = evaluate_image_matches(
            rows, selected, iou_threshold,
        )
        for item in matches:
            matched.add((image_id, int(rows[int(item["gt_index"])]["annotation_id"])))
    return matched


def diagnostics(
    gt: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[EvaluationPrediction]],
    threshold: float,
) -> dict[str, Any]:
    matched50 = matched_annotations(gt, predictions, threshold, 0.50)
    matched75 = matched_annotations(gt, predictions, threshold, 0.75)
    size = {name: {"ground_truth": 0, "matched": 0} for name in ("small", "medium", "large")}
    visibility = {str(value): {"ground_truth": 0, "matched": 0} for value in (20, 40, 70, 100)}
    best_ious = []
    candidate50 = candidate75 = 0
    for image_id, rows in gt.items():
        candidates = predictions.get(image_id, [])
        for row in rows:
            key = (image_id, int(row["annotation_id"]))
            group = "small" if row["area"] < 32**2 else "medium" if row["area"] < 96**2 else "large"
            size[group]["ground_truth"] += 1
            size[group]["matched"] += int(key in matched50)
            vrow = visibility[str(row["visibility"])]
            vrow["ground_truth"] += 1
            vrow["matched"] += int(key in matched50)
            best = max((box_iou(row["box"], item.box) for item in candidates), default=0.0)
            best_ious.append(best)
            candidate50 += int(best >= 0.50)
            candidate75 += int(best >= 0.75)
    for section in (size, visibility):
        for row in section.values():
            row["recall"] = row["matched"] / row["ground_truth"] if row["ground_truth"] else None
    total = sum(len(rows) for rows in gt.values())
    best_ious.sort()
    return {
        "threshold": threshold,
        "operating_iou50_matches": len(matched50),
        "operating_iou75_matches": len(matched75),
        "post_nms_candidate_iou50_coverage": candidate50 / total,
        "post_nms_candidate_iou75_coverage": candidate75 / total,
        "best_candidate_iou_median": best_ious[len(best_ious) // 2],
        "size_recall_coco_area": size,
        "visibility_recall": visibility,
    }


def draw_boxes(
    image: Image.Image,
    gt_rows: list[dict[str, Any]],
    prediction_rows: list[EvaluationPrediction],
    threshold: float,
) -> Image.Image:
    rendered = image.convert("RGB").copy()
    draw = ImageDraw.Draw(rendered)
    for row in gt_rows:
        draw.rectangle(row["box"], outline=(0, 255, 0), width=3)
        draw.text((row["box"][0], max(0, row["box"][1] - 12)), f"GT v{row['visibility']}", fill=(0, 255, 0))
    for item in prediction_rows:
        if item.confidence < threshold:
            continue
        draw.rectangle(item.box, outline=(255, 64, 64), width=2)
        draw.text((item.box[0], item.box[1]), f"{item.confidence:.2f}", fill=(255, 64, 64))
    return rendered


def create_gallery(
    root: Path,
    images: dict[int, dict[str, Any]],
    gt: dict[int, list[dict[str, Any]]],
    control: dict[int, list[EvaluationPrediction]],
    candidate: dict[int, list[EvaluationPrediction]],
    threshold: float,
    output: Path,
) -> dict[str, Any]:
    control_matches = matched_annotations(gt, control, threshold)
    candidate_matches = matched_annotations(gt, candidate, threshold)
    categories = {
        "recovered": candidate_matches - control_matches,
        "lost": control_matches - candidate_matches,
        "retained_low_visibility": {
            (image_id, int(row["annotation_id"]))
            for image_id, rows in gt.items() for row in rows
            if row["visibility"] in {20, 40}
            and (image_id, int(row["annotation_id"])) in control_matches & candidate_matches
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for category, keys in categories.items():
        for image_id, _annotation_id in sorted(keys)[:2]:
            source = root / "images" / str(images[image_id]["file_name"])
            with Image.open(source) as opened:
                original = draw_boxes(opened, gt[image_id], control[image_id], threshold)
                gaussian_input = preprocess_thermal(opened, ThermalPreprocessingConfig(method="gaussian"))
                gaussian = draw_boxes(gaussian_input, gt[image_id], candidate[image_id], threshold)
            canvas = Image.new("RGB", (original.width * 2, original.height + 28), "white")
            canvas.paste(original, (0, 28)); canvas.paste(gaussian, (original.width, 28))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 7), "Identity input / predictions", fill="black")
            draw.text((original.width + 8, 7), "Gaussian input / predictions", fill="black")
            path = output / f"{category}_{image_id}.png"
            canvas.save(path)
            written.append({"category": category, "image_id": image_id, "path": str(path)})
    return {
        "counts": {key: len(value) for key, value in categories.items()},
        "files": written,
        "legend": "green=ground truth; red=prediction at fixed threshold; local files only",
    }


def metric_row(label: str, summary: dict[str, Any], split: str = "val") -> dict[str, Any]:
    row = summary["results"][split]
    operating = row["locked_operating_point"]
    return {
        "dataset": "ForestPersonsIR val600",
        "experiment": label,
        "AP": row["AP"], "AP50": row["AP50"], "AP75": row["AP75"], "AR100": row["AR100"],
        "threshold": operating["confidence_threshold"],
        "precision": operating["overall"]["precision"],
        "recall": operating["overall"]["recall"],
        "R20": operating["by_visibility"]["20"]["recall"],
        "R40": operating["by_visibility"]["40"]["recall"],
        "R70": operating["by_visibility"]["70"]["recall"],
        "R100": operating["by_visibility"]["100"]["recall"],
        "FP_per_image": operating["false_positives_per_image"],
        "latency_ms": row["latency_median_seconds"] * 1000,
        "preprocessing_latency_ms": row.get("preprocessing_latency_median_seconds", 0.0) * 1000,
        "peak_mps_bytes": summary.get("observed_mps_driver_bytes"),
        "wandb_url": summary.get("wandb_url"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--historical-control", type=Path, required=True)
    parser.add_argument("--inference-candidate", type=Path, required=True)
    parser.add_argument("--matched-control", type=Path, required=True)
    parser.add_argument("--matched-candidate", type=Path, required=True)
    parser.add_argument("--pop-control", type=Path, required=True)
    parser.add_argument("--pop-candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    images, gt = load_gt(args.dataset_root)
    summaries = {
        "historical_identity": load_summary(args.historical_control),
        "inference_gaussian": load_summary(args.inference_candidate),
        "matched_identity": load_summary(args.matched_control),
        "matched_gaussian": load_summary(args.matched_candidate),
    }
    predictions = {
        key: load_predictions(path / "val_predictions_coco.json")
        for key, path in {
            "historical_identity": args.historical_control,
            "inference_gaussian": args.inference_candidate,
            "matched_identity": args.matched_control,
            "matched_gaussian": args.matched_candidate,
        }.items()
    }
    rows = [metric_row(label, summary) for label, summary in summaries.items()]
    detailed = {}
    for label, summary in summaries.items():
        threshold = float(summary["results"]["val"]["locked_operating_point"]["confidence_threshold"])
        detailed[label] = diagnostics(gt, predictions[label], threshold)
    fixed_threshold = 0.61
    detailed["inference_identity_fixed_0.61"] = diagnostics(gt, predictions["historical_identity"], fixed_threshold)
    detailed["inference_gaussian_fixed_0.61"] = diagnostics(gt, predictions["inference_gaussian"], fixed_threshold)
    gallery = create_gallery(
        args.dataset_root, images, gt,
        predictions["historical_identity"], predictions["inference_gaussian"],
        fixed_threshold, args.output_dir / "gallery",
    )
    pop_control = load_summary(args.pop_control)
    pop_candidate = load_summary(args.pop_candidate)
    pop_rows = []
    for label, summary in (("identity_mixed_b100", pop_control), ("gaussian_mixed_b100", pop_candidate)):
        for split in ("calibration", "development", "test"):
            source = summary["splits"]["val"][split] if split != "test" else summary["splits"]["test"]
            operating = source.get("operating") or source.get("target_calibrated_operating")
            pop_rows.append({
                "dataset": f"POP {split}", "experiment": label,
                "AP": source["AP"], "AP50": source["AP50"], "AP75": source["AP75"], "AR100": source["AR100"],
                "threshold": operating["confidence_threshold"],
                "precision": operating["overall"]["precision"], "recall": operating["overall"]["recall"],
                "FP_per_image": operating["false_positives_per_image"],
            })
    result = {
        "status": "completed",
        "selection": {
            "method": "gaussian", "radius": 1.0,
            "rule": "lowest summed AP75 rank over source and POP calibration; tie broken by summed AP75",
            "combined_skipped": "CLAHE degraded both calibration domains, so combined percentile+CLAHE was not justified",
        },
        "forestpersons_ir": rows,
        "forestpersons_ir_diagnostics": detailed,
        "pop": pop_rows,
        "gallery": gallery,
        "limitations": [
            "Saved predictions are post-NMS; raw pre-NMS coverage was not regenerated.",
            "POP has no visibility annotations, so R20/R40 are unsupported.",
            "Thermal pixels are rendered 8-bit intensities, not radiometric temperatures.",
        ],
    }
    (args.output_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    columns = list(rows[0])
    with (args.output_dir / "forestpersons_ir_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    columns = list(pop_rows[0])
    with (args.output_dir / "pop_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerows(pop_rows)
    print(json.dumps({"forestpersons_ir": rows, "pop": pop_rows, "gallery": gallery["counts"]}, indent=2))


if __name__ == "__main__":
    main()
