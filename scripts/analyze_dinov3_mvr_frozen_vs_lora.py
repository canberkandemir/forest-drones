#!/usr/bin/env python3
"""Offline paired analysis of frozen and LoRA Full-MVR FCOS predictions.

This script never loads a model or runs inference.  It uses the saved post-NMS,
top-300 COCO predictions and therefore cannot attribute missing candidates to
the detector's pre-NMS filtering stages.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from forestpersons.detection import box_iou, greedy_match, xywh_to_xyxy


VISIBILITIES = (20, 40, 70, 100)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_qualified_keys(manifest: dict[str, Any], split: str) -> set[str]:
    return {f"{split}:{item['file_name']}" for item in manifest["images"]}


def leakage_audit(train_manifest: Path, val_manifest: Path) -> dict[str, Any]:
    train = read_json(train_manifest)
    val = read_json(val_manifest)
    train_names = {str(item["file_name"]) for item in train["images"]}
    val_names = {str(item["file_name"]) for item in val["images"]}
    train_ids = {int(item["image_id"]) for item in train["images"]}
    val_ids = {int(item["image_id"]) for item in val["images"]}
    return {
        "train_images": len(train_names),
        "validation_images": len(val_names),
        "split_qualified_train_keys": len(split_qualified_keys(train, "train")),
        "split_qualified_validation_keys": len(split_qualified_keys(val, "val")),
        "filename_overlap": sorted(train_names & val_names),
        "numeric_image_id_overlap_not_used_for_identity": sorted(train_ids & val_ids),
        "leakage_definition": "split-qualified file_name overlap",
        "leakage_detected": bool(train_names & val_names),
    }


def load_ground_truth(
    annotations_path: Path, manifest_path: Path
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, dict[str, Any]]]:
    coco = read_json(annotations_path)
    manifest = read_json(manifest_path)
    manifest_by_id = {int(item["image_id"]): item for item in manifest["images"]}
    image_ids = set(manifest_by_id)
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco["annotations"]:
        image_id = int(annotation["image_id"])
        if image_id not in image_ids:
            continue
        attrs = annotation.get("attributes", {})
        visibility = attrs.get("visibility_level", annotation.get("visibility_level"))
        if visibility is None:
            continue
        x, y, width, height = map(float, annotation["bbox"])
        by_image[image_id].append(
            {
                "annotation_id": int(annotation["id"]),
                "image_id": image_id,
                "box": [x, y, x + width, y + height],
                "visibility_level": int(visibility),
                "pose": str(attrs.get("pose", annotation.get("pose", "unknown"))),
                "width": width,
                "height": height,
                "area": width * height,
            }
        )
    return by_image, manifest_by_id


def load_predictions(path: Path, image_ids: set[int]) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    invalid = 0
    for index, row in enumerate(read_json(path)):
        image_id = int(row["image_id"])
        if image_id not in image_ids or int(row.get("category_id", 1)) != 1:
            continue
        box = xywh_to_xyxy([float(value) for value in row["bbox"]])
        if box[2] <= box[0] or box[3] <= box[1]:
            invalid += 1
            continue
        by_image[image_id].append(
            {"source_index": index, "box": box, "score": float(row["score"])}
        )
    for predictions in by_image.values():
        predictions.sort(key=lambda item: item["score"], reverse=True)
    scores = [row["score"] for rows in by_image.values() for row in rows]
    return by_image, {
        "path": str(path),
        "sha256": sha256(path),
        "predictions": len(scores),
        "images_with_predictions": len(by_image),
        "score_min": min(scores) if scores else None,
        "score_max": max(scores) if scores else None,
        "invalid_boxes": invalid,
        "candidate_scope": "saved post-NMS, post-top-300 predictions",
    }


def match_at_threshold(
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    threshold: float,
    iou_threshold: float = 0.5,
) -> tuple[dict[int, dict[str, Any]], dict[int, set[int]], dict[int, set[int]]]:
    matched_by_annotation: dict[int, dict[str, Any]] = {}
    matched_gt_by_image: dict[int, set[int]] = {}
    matched_pred_by_image: dict[int, set[int]] = {}
    for image_id, gts in ground_truth.items():
        selected = [
            {"box": row["box"], "confidence": row["score"], "source_index": row["source_index"]}
            for row in predictions.get(image_id, [])
            if row["score"] >= threshold
        ]
        matches, matched_gt, matched_pred = greedy_match(gts, selected, iou_threshold)
        matched_gt_by_image[image_id] = matched_gt
        matched_pred_by_image[image_id] = matched_pred
        for match in matches:
            gt = gts[match["gt_index"]]
            pred = selected[match["prediction_index"]]
            matched_by_annotation[int(gt["annotation_id"])] = {
                "iou": float(match["iou"]),
                "score": float(pred["confidence"]),
                "box": pred["box"],
                "source_index": pred["source_index"],
            }
    return matched_by_annotation, matched_gt_by_image, matched_pred_by_image


def best_candidate(gt: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not predictions:
        return None
    candidate = max(predictions, key=lambda row: box_iou(gt["box"], row["box"]))
    return {**candidate, "iou": box_iou(gt["box"], candidate["box"])}


def miss_reason(detected: bool, candidate: dict[str, Any] | None, threshold: float) -> str:
    if detected:
        return "detected"
    if candidate is None or candidate["iou"] < 0.10:
        return "no_useful_saved_post_nms_candidate"
    if candidate["iou"] < 0.50:
        return "localization_below_iou50"
    if candidate["score"] < threshold:
        return "confidence_below_threshold"
    return "one_to_one_competition"


def build_per_gt_rows(
    ground_truth: dict[int, list[dict[str, Any]]],
    frozen_predictions: dict[int, list[dict[str, Any]]],
    lora_predictions: dict[int, list[dict[str, Any]]],
    frozen_threshold: float,
    lora_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frozen_matches, _, frozen_matched_pred = match_at_threshold(
        ground_truth, frozen_predictions, frozen_threshold
    )
    lora_matches, _, lora_matched_pred = match_at_threshold(
        ground_truth, lora_predictions, lora_threshold
    )
    rows: list[dict[str, Any]] = []
    for image_id, gts in ground_truth.items():
        for gt in gts:
            annotation_id = int(gt["annotation_id"])
            frozen_detected = annotation_id in frozen_matches
            lora_detected = annotation_id in lora_matches
            outcome = (
                "both" if frozen_detected and lora_detected
                else "frozen_only" if frozen_detected
                else "lora_only" if lora_detected
                else "missed_by_both"
            )
            frozen_best = best_candidate(gt, frozen_predictions.get(image_id, []))
            lora_best = best_candidate(gt, lora_predictions.get(image_id, []))
            row = {
                "image_id": image_id,
                "annotation_id": annotation_id,
                "visibility": gt["visibility_level"],
                "pose": gt["pose"],
                "gt_x1": gt["box"][0], "gt_y1": gt["box"][1],
                "gt_x2": gt["box"][2], "gt_y2": gt["box"][3],
                "gt_width": gt["width"], "gt_height": gt["height"], "gt_area": gt["area"],
                "paired_outcome": outcome,
            }
            for model, detected, match, candidate, threshold in (
                ("frozen", frozen_detected, frozen_matches.get(annotation_id), frozen_best, frozen_threshold),
                ("lora", lora_detected, lora_matches.get(annotation_id), lora_best, lora_threshold),
            ):
                row.update(
                    {
                        f"{model}_detected": detected,
                        f"{model}_match_iou": match["iou"] if match else "",
                        f"{model}_match_score": match["score"] if match else "",
                        f"{model}_best_saved_iou": candidate["iou"] if candidate else 0.0,
                        f"{model}_best_saved_score": candidate["score"] if candidate else "",
                        f"{model}_miss_reason": miss_reason(detected, candidate, threshold),
                    }
                )
            rows.append(row)
    return rows, {"frozen": frozen_matched_pred, "lora": lora_matched_pred}


def false_positive_rows(
    model: str,
    ground_truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[dict[str, Any]]],
    matched_prediction_indices: dict[int, set[int]],
    threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for image_id, gts in ground_truth.items():
        selected = [row for row in predictions.get(image_id, []) if row["score"] >= threshold]
        for prediction_index, prediction in enumerate(selected):
            if prediction_index in matched_prediction_indices.get(image_id, set()):
                continue
            nearest = max(gts, key=lambda gt: box_iou(gt["box"], prediction["box"])) if gts else None
            rows.append(
                {
                    "model": model,
                    "image_id": image_id,
                    "source_index": prediction["source_index"],
                    "score": prediction["score"],
                    "pred_x1": prediction["box"][0], "pred_y1": prediction["box"][1],
                    "pred_x2": prediction["box"][2], "pred_y2": prediction["box"][3],
                    "best_gt_iou": box_iou(nearest["box"], prediction["box"]) if nearest else 0.0,
                    "nearest_annotation_id": nearest["annotation_id"] if nearest else "",
                    "nearest_visibility": nearest["visibility_level"] if nearest else "",
                }
            )
    return rows


def paired_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = Counter(row["paired_outcome"] for row in rows)
    by_visibility: dict[str, Any] = {}
    for visibility in VISIBILITIES:
        subset = [row for row in rows if int(row["visibility"]) == visibility]
        counts = Counter(row["paired_outcome"] for row in subset)
        by_visibility[str(visibility)] = {"ground_truth": len(subset), **dict(counts)}
    by_pose = {}
    for pose in sorted({str(row["pose"]) for row in rows}):
        subset = [row for row in rows if str(row["pose"]) == pose]
        by_pose[pose] = {"ground_truth": len(subset), **dict(Counter(row["paired_outcome"] for row in subset))}
    by_size = {}
    size_groups = {
        "small_area_lt_32sq": lambda row: float(row["gt_area"]) < 32.0 ** 2,
        "medium_area_32sq_to_96sq": lambda row: 32.0 ** 2 <= float(row["gt_area"]) < 96.0 ** 2,
        "large_area_ge_96sq": lambda row: float(row["gt_area"]) >= 96.0 ** 2,
    }
    for name, predicate in size_groups.items():
        subset = [row for row in rows if predicate(row)]
        by_size[name] = {"ground_truth": len(subset), **dict(Counter(row["paired_outcome"] for row in subset))}
    return {
        "overall": {"ground_truth": len(rows), **dict(total)},
        "by_visibility": by_visibility,
        "by_pose": by_pose,
        "by_size": by_size,
    }


def localization_summary(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    ious = np.asarray([float(row[f"{model}_best_saved_iou"]) for row in rows], dtype=float)
    paired = [
        (float(row[f"{model}_best_saved_score"]), float(row[f"{model}_best_saved_iou"]))
        for row in rows if row[f"{model}_best_saved_score"] != ""
    ]
    correlation = None
    if len(paired) >= 2:
        scores, overlaps = zip(*paired)
        score_ranks = np.argsort(np.argsort(np.asarray(scores, dtype=float)))
        iou_ranks = np.argsort(np.argsort(np.asarray(overlaps, dtype=float)))
        correlation = float(np.corrcoef(score_ranks, iou_ranks)[0, 1])
    return {
        "candidate_scope": "saved post-NMS, post-top-300",
        "ground_truth": len(rows),
        "mean_best_iou": float(ious.mean()) if len(ious) else None,
        "median_best_iou": float(np.median(ious)) if len(ious) else None,
        "best_iou_ge_050": int((ious >= 0.50).sum()),
        "best_iou_ge_075": int((ious >= 0.75).sum()),
        "score_best_iou_rank_correlation": correlation,
        "pre_nms_available": False,
    }


def per_image_rows(rows: list[dict[str, Any]], manifest: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["image_id"])].append(row)
    output: list[dict[str, Any]] = []
    for image_id in sorted(manifest):
        image_rows = grouped.get(image_id, [])
        counts = Counter(row["paired_outcome"] for row in image_rows)
        output.append(
            {
                "image_id": image_id,
                "file_name": manifest[image_id]["file_name"],
                "ground_truth": len(image_rows),
                "both": counts["both"],
                "frozen_only": counts["frozen_only"],
                "lora_only": counts["lora_only"],
                "missed_by_both": counts["missed_by_both"],
                "frozen_true_positives": counts["both"] + counts["frozen_only"],
                "lora_true_positives": counts["both"] + counts["lora_only"],
            }
        )
    return output


def image_path(data_root: Path, manifest_row: dict[str, Any]) -> Path:
    return data_root / "images" / str(manifest_row["file_name"])


def draw_panel(
    source: Image.Image,
    gts: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    threshold: float,
    title: str,
) -> Image.Image:
    image = source.copy()
    draw = ImageDraw.Draw(image)
    for gt in gts:
        draw.rectangle(gt["box"], outline="lime", width=4)
        draw.text((gt["box"][0], max(0, gt["box"][1] - 14)), f"GT v{gt['visibility_level']}", fill="lime")
    for prediction in predictions:
        if prediction["score"] < threshold:
            continue
        draw.rectangle(prediction["box"], outline="red", width=3)
        draw.text((prediction["box"][0], prediction["box"][3] + 2), f"{prediction['score']:.2f}", fill="red")
    draw.rectangle((0, 0, min(image.width, 520), 28), fill="black")
    draw.text((8, 7), title, fill="white")
    return image


def render_examples(
    output_dir: Path,
    rows: list[dict[str, Any]],
    ground_truth: dict[int, list[dict[str, Any]]],
    manifest: dict[int, dict[str, Any]],
    data_root: Path,
    frozen_predictions: dict[int, list[dict[str, Any]]],
    lora_predictions: dict[int, list[dict[str, Any]]],
    frozen_threshold: float,
    lora_threshold: float,
) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    for outcome in ("lora_only", "frozen_only", "missed_by_both"):
        candidates = sorted(
            [row for row in rows if row["paired_outcome"] == outcome],
            key=lambda row: (int(row["visibility"]), -float(row["gt_area"]), int(row["image_id"])),
        )
        used_images: set[int] = set()
        for row in candidates:
            if int(row["image_id"]) in used_images:
                continue
            chosen.append(row)
            used_images.add(int(row["image_id"]))
            if len(used_images) == 4:
                break
    gallery_dir = output_dir / "visualizations"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    for number, row in enumerate(chosen, 1):
        image_id = int(row["image_id"])
        path = image_path(data_root, manifest[image_id])
        with Image.open(path) as opened:
            source = opened.convert("RGB")
        frozen = draw_panel(source, ground_truth[image_id], frozen_predictions.get(image_id, []), frozen_threshold, "Frozen Full MVR")
        lora = draw_panel(source, ground_truth[image_id], lora_predictions.get(image_id, []), lora_threshold, "LoRA Full MVR")
        canvas = Image.new("RGB", (source.width * 2, source.height), "white")
        canvas.paste(frozen, (0, 0)); canvas.paste(lora, (source.width, 0))
        filename = f"{number:02d}_{row['paired_outcome']}_img{image_id}_ann{row['annotation_id']}.jpg"
        canvas.thumbnail((2400, 1400))
        canvas.save(gallery_dir / filename, quality=91)
        index.append(
            {
                "file": f"visualizations/{filename}",
                "image_id": image_id,
                "annotation_id": row["annotation_id"],
                "outcome": row["paired_outcome"],
                "visibility": row["visibility"],
                "source_image": str(path),
            }
        )
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("val", "test"), default="val",
        help="Annotation split represented by --val-manifest (legacy argument name retained)",
    )
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    parser.add_argument("--lora-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frozen-threshold", type=float, default=0.58)
    parser.add_argument("--lora-threshold", type=float, default=0.59)
    parser.add_argument(
        "--threshold-provenance",
        default="separately selected on reused val600 at FP/image <= 0.425; exploratory",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    ground_truth, manifest = load_ground_truth(
        args.data_root / "annotations" / f"{args.split}.json", args.val_manifest
    )
    image_ids = set(manifest)
    frozen_predictions, frozen_audit = load_predictions(args.frozen_predictions, image_ids)
    lora_predictions, lora_audit = load_predictions(args.lora_predictions, image_ids)
    per_gt, matched_prediction_indices = build_per_gt_rows(
        ground_truth, frozen_predictions, lora_predictions,
        args.frozen_threshold, args.lora_threshold,
    )
    false_positives = false_positive_rows(
        "frozen", ground_truth, frozen_predictions, matched_prediction_indices["frozen"], args.frozen_threshold
    ) + false_positive_rows(
        "lora", ground_truth, lora_predictions, matched_prediction_indices["lora"], args.lora_threshold
    )
    gallery = render_examples(
        args.output_dir, per_gt, ground_truth, manifest, args.data_root,
        frozen_predictions, lora_predictions, args.frozen_threshold, args.lora_threshold,
    )
    summary = {
        "protocol": {
            "iou_threshold": 0.5,
            "frozen_confidence_threshold": args.frozen_threshold,
            "lora_confidence_threshold": args.lora_threshold,
            "threshold_provenance": args.threshold_provenance,
            "matching": "existing one-to-one IoU-greedy custom metric",
            "candidate_limitation": "saved candidates are post-NMS and post-top-300; pre-NMS causes cannot be inferred",
        },
        "leakage_audit": leakage_audit(args.train_manifest, args.val_manifest),
        "prediction_audit": {"frozen": frozen_audit, "lora": lora_audit},
        "paired": paired_summary(per_gt),
        "localization": {
            model: localization_summary(per_gt, model) for model in ("frozen", "lora")
        },
        "miss_reasons": {
            model: dict(Counter(row[f"{model}_miss_reason"] for row in per_gt))
            for model in ("frozen", "lora")
        },
        "false_positives": dict(Counter(row["model"] for row in false_positives)),
        "visualizations": len(gallery),
    }
    write_csv(args.output_dir / "per_gt_comparison.csv", per_gt)
    write_csv(args.output_dir / "per_image_comparison.csv", per_image_rows(per_gt, manifest))
    write_csv(args.output_dir / "false_positives.csv", false_positives)
    write_csv(args.output_dir / "visualization_index.csv", gallery)
    (args.output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["paired"], indent=2))


if __name__ == "__main__":
    main()
