#!/usr/bin/env python3
"""Geometry-only audit of production stride-16 FCOS positive assignment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forestpersons import ForestPersonsDataset
from forestpersons.dinov3_detector import PATCH_SIZE, PreprocessInfo, annotations_to_ground_truth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--val-localization-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--short-side", type=int, default=672)
    parser.add_argument("--stride", type=int, default=PATCH_SIZE)
    parser.add_argument("--center-radius", type=float, default=1.5)
    return parser.parse_args()


def preprocess_info(width: int, height: int, short_side: int) -> PreprocessInfo:
    scale = short_side / min(width, height)
    resized_width = max(PATCH_SIZE, int(round(width * scale / PATCH_SIZE)) * PATCH_SIZE)
    resized_height = max(PATCH_SIZE, int(round(height * scale / PATCH_SIZE)) * PATCH_SIZE)
    return PreprocessInfo(
        original_width=width,
        original_height=height,
        resized_width=resized_width,
        resized_height=resized_height,
        scale=resized_width / width,
        grid_width=resized_width // PATCH_SIZE,
        grid_height=resized_height // PATCH_SIZE,
    )


def box_iou(first: list[float], second: list[float]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def resized_size_group(width: float, height: float, stride: int) -> str:
    maximum = max(width, height)
    if maximum < stride:
        return "tiny_lt_1_stride"
    if maximum < 2 * stride:
        return "small_1_2_strides"
    if maximum < 4 * stride:
        return "medium_2_4_strides"
    return "large_ge_4_strides"


def assign_image(
    ground_truth: list[dict[str, Any]],
    info: PreprocessInfo,
    stride: int = 16,
    center_radius: float = 1.5,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Replay production assignment while retaining per-GT ownership details."""

    grid_height = info.resized_height // stride
    grid_width = info.resized_width // stride
    grid_x = (torch.arange(grid_width, dtype=torch.float32) + 0.5) * stride
    grid_y = (torch.arange(grid_height, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    assigned_area = torch.full((grid_height, grid_width), float("inf"))
    owner = torch.full((grid_height, grid_width), -1, dtype=torch.long)
    candidate_count_map = torch.zeros((grid_height, grid_width), dtype=torch.int16)
    records: list[dict[str, Any]] = []
    candidate_masks: list[torch.Tensor] = []
    overwrites = 0

    for gt_index, gt in enumerate(ground_truth):
        x1 = max(0.0, min(gt["box"][0] * info.scale_x, info.resized_width - 1.0))
        y1 = max(0.0, min(gt["box"][1] * info.scale_y, info.resized_height - 1.0))
        x2 = max(0.0, min(gt["box"][2] * info.scale_x, info.resized_width - 1.0))
        y2 = max(0.0, min(gt["box"][3] * info.scale_y, info.resized_height - 1.0))
        width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
        area = width * height
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        left, top, right, bottom = xx - x1, yy - y1, x2 - xx, y2 - yy
        inside_box = (left > 0) & (top > 0) & (right > 0) & (bottom > 0)
        radius = center_radius * stride
        inside_center = (
            (xx >= max(x1, cx - radius))
            & (xx <= min(x2, cx + radius))
            & (yy >= max(y1, cy - radius))
            & (yy <= min(y2, cy + radius))
        )
        candidates = inside_box & inside_center
        used_fallback = False
        if width > 0 and height > 0 and not candidates.any():
            gx = min(grid_width - 1, max(0, int(cx // stride)))
            gy = min(grid_height - 1, max(0, int(cy // stride)))
            candidates[gy, gx] = True
            used_fallback = True
        candidate_masks.append(candidates.clone())
        candidate_count_map += candidates.to(torch.int16)
        records.append(
            {
                "annotation_id": gt.get("annotation_id"),
                "visibility": int(gt.get("visibility_level", -1)),
                "pose": gt.get("pose", "unknown"),
                "resized_box": [x1, y1, x2, y2],
                "resized_width": width,
                "resized_height": height,
                "resized_area": area,
                "size_group": resized_size_group(width, height, stride),
                "candidate_locations": int(candidates.sum()),
                "used_center_fallback": used_fallback,
            }
        )
        if width <= 0 or height <= 0:
            continue
        assign = candidates & (area < assigned_area)
        overwrites += int((assign & (owner >= 0)).sum())
        assigned_area[assign] = area
        owner[assign] = gt_index

    for gt_index, (record, candidates) in enumerate(zip(records, candidate_masks)):
        assigned = owner == gt_index
        record["positive_locations"] = int(assigned.sum())
        record["contested_candidates"] = int((candidates & (candidate_count_map > 1)).sum())
        record["candidate_locations_lost"] = record["candidate_locations"] - record["positive_locations"]
        record["zero_final_positive"] = record["positive_locations"] == 0
        record["min_target_decode_iou"] = None
        record["max_target_decode_iou"] = None
        record["mean_centerness"] = None
        record["max_centerness"] = None
        record["closest_center_gt_diagonal"] = None
        record["target_distance_min"] = None
        record["target_distance_median"] = None
        record["target_distance_max"] = None
        if not assigned.any():
            continue
        x1, y1, x2, y2 = record["resized_box"]
        locations_x, locations_y = xx[assigned], yy[assigned]
        left = (locations_x - x1).clamp(min=1e-3)
        top = (locations_y - y1).clamp(min=1e-3)
        right = (x2 - locations_x).clamp(min=1e-3)
        bottom = (y2 - locations_y).clamp(min=1e-3)
        distances = torch.stack((left, top, right, bottom), dim=1)
        lr = torch.minimum(left, right) / torch.maximum(left, right)
        tb = torch.minimum(top, bottom) / torch.maximum(top, bottom)
        centerness = torch.sqrt((lr * tb).clamp(min=0.0, max=1.0))
        target_ious = []
        for x, y, values in zip(locations_x.tolist(), locations_y.tolist(), distances.tolist()):
            l, t, r, b = values
            target_ious.append(box_iou([x1, y1, x2, y2], [x - l, y - t, x + r, y + b]))
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        diagonal = max(math.hypot(record["resized_width"], record["resized_height"]), 1e-9)
        offsets = torch.sqrt((locations_x - cx).pow(2) + (locations_y - cy).pow(2))
        flat_distances = distances.flatten() / stride
        record.update(
            {
                "min_target_decode_iou": min(target_ious),
                "max_target_decode_iou": max(target_ious),
                "mean_centerness": float(centerness.mean()),
                "max_centerness": float(centerness.max()),
                "closest_center_gt_diagonal": float(offsets.min()) / diagonal,
                "target_distance_min": float(flat_distances.min()),
                "target_distance_median": float(flat_distances.median()),
                "target_distance_max": float(flat_distances.max()),
            }
        )

    stats = {
        "positive_cells": int((owner >= 0).sum()),
        "center_fallbacks": sum(bool(record["used_center_fallback"]) for record in records),
        "multi_gt_overwrites": overwrites,
        "contested_candidate_cells": int((candidate_count_map > 1).sum()),
        "annotations_touching_contested_cells": sum(
            int(record["contested_candidates"] > 0) for record in records
        ),
    }
    return records, stats


def load_split_rows(
    root: Path,
    split: str,
    manifest_path: Path,
    short_side: int,
    stride: int,
    center_radius: float,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    dataset = ForestPersonsDataset(root, split=split)
    by_id = {int(sample.image_id): sample for sample in dataset.samples}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    rows: list[dict[str, Any]] = []
    totals: Counter[str] = Counter()
    for item in manifest:
        sample = by_id[int(item["image_id"])]
        if sample.file_name != item["file_name"]:
            raise ValueError(f"Manifest filename mismatch for image_id {sample.image_id}")
        info = preprocess_info(int(item["width"]), int(item["height"]), short_side)
        image_rows, stats = assign_image(
            annotations_to_ground_truth(sample.annotations),
            info,
            stride,
            center_radius,
        )
        for row in image_rows:
            row["image_id"] = int(sample.image_id)
            row["file_name"] = sample.file_name
            rows.append(row)
        totals.update(stats)
    totals["images"] = len(manifest)
    totals["ground_truth"] = len(rows)
    totals["zero_final_positive"] = sum(row["zero_final_positive"] for row in rows)
    return rows, dict(totals)


def percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positives = [int(row["positive_locations"]) for row in rows]
    distances = [
        float(row[key])
        for row in rows
        for key in ("target_distance_min", "target_distance_median", "target_distance_max")
        if row[key] is not None
    ]
    centerness = [float(row["max_centerness"]) for row in rows if row["max_centerness"] is not None]
    return {
        "ground_truth": len(rows),
        "positive_mean": statistics.fmean(positives) if positives else 0.0,
        "positive_median": statistics.median(positives) if positives else 0.0,
        "positive_p10": percentile(positives, 10),
        "positive_p90": percentile(positives, 90),
        "positive_eq_1": sum(value == 1 for value in positives),
        "positive_le_4": sum(value <= 4 for value in positives),
        "positive_ge_9": sum(value >= 9 for value in positives),
        "zero_final_positive": sum(value == 0 for value in positives),
        "fallbacks": sum(bool(row["used_center_fallback"]) for row in rows),
        "gt_with_contested_candidates": sum(int(row["contested_candidates"] > 0) for row in rows),
        "candidate_locations_lost": sum(int(row["candidate_locations_lost"]) for row in rows),
        "max_centerness_median": percentile(centerness, 50),
        "max_centerness_p10": percentile(centerness, 10),
        "target_distance_stride_units_p10": percentile(distances, 10),
        "target_distance_stride_units_median": percentile(distances, 50),
        "target_distance_stride_units_p90": percentile(distances, 90),
        "imperfect_target_decode": sum(
            row["min_target_decode_iou"] is not None and row["min_target_decode_iou"] < 0.999
            for row in rows
        ),
    }


def regression_top4_projection(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count post-ownership regression samples retained by a top-4 rule."""

    selected = [min(int(row["positive_locations"]), 4) for row in rows]
    return {
        "ground_truth": len(rows),
        "original_regression_locations": sum(int(row["positive_locations"]) for row in rows),
        "projected_regression_locations": sum(selected),
        "projected_mean_per_gt": statistics.fmean(selected) if selected else 0.0,
        "zero_regression_gt": sum(value == 0 for value in selected),
    }


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def localization_relationship(rows: list[dict[str, Any]], localization_csv: Path) -> dict[str, Any]:
    localization = {}
    with localization_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            localization[(int(row["image_id"]), int(row["annotation_id"]))] = float(
                row["frozen_mvr_best_iou"]
            )
    joined = [
        {**row, "best_iou": localization[(int(row["image_id"]), int(row["annotation_id"]))]}
        for row in rows
    ]
    if len(joined) != len(localization):
        raise ValueError(f"Assignment/localization join mismatch: {len(joined)} vs {len(localization)}")
    bins = {
        "one": lambda value: value == 1,
        "two_to_four": lambda value: 2 <= value <= 4,
        "five_to_eight": lambda value: 5 <= value <= 8,
        "nine_or_more": lambda value: value >= 9,
    }
    def summarize_localization(subset: list[dict[str, Any]]) -> dict[str, Any]:
        subset_positives = np.asarray(
            [row["positive_locations"] for row in subset], dtype=float
        )
        subset_ious = np.asarray([row["best_iou"] for row in subset], dtype=float)
        correlation = None
        if len(subset) > 1 and len(set(subset_positives.tolist())) > 1:
            correlation = float(
                np.corrcoef(rankdata(subset_positives), rankdata(subset_ious))[0, 1]
            )
        return {
            "ground_truth": len(subset),
            "positive_mean": (
                statistics.fmean(row["positive_locations"] for row in subset) if subset else None
            ),
            "mean_best_iou": statistics.fmean(row["best_iou"] for row in subset) if subset else None,
            "iou_ge_050": sum(row["best_iou"] >= 0.50 for row in subset),
            "iou_ge_075": sum(row["best_iou"] >= 0.75 for row in subset),
            "iou_ge_075_rate": (
                sum(row["best_iou"] >= 0.75 for row in subset) / len(subset) if subset else None
            ),
            "positive_count_iou_spearman": correlation,
        }

    grouped = {}
    for name, predicate in bins.items():
        subset = [row for row in joined if predicate(int(row["positive_locations"]))]
        grouped[name] = summarize_localization(subset)
    positives = np.asarray([row["positive_locations"] for row in joined], dtype=float)
    ious = np.asarray([row["best_iou"] for row in joined], dtype=float)
    correlation = float(np.corrcoef(rankdata(positives), rankdata(ious))[0, 1])
    return {
        "joined_ground_truth": len(joined),
        "positive_count_iou_spearman": correlation,
        "by_positive_count": grouped,
        "by_visibility": {
            str(visibility): summarize_localization(
                [row for row in joined if int(row["visibility"]) == visibility]
            )
            for visibility in (20, 40, 70, 100)
        },
        "by_resized_size": {
            size: summarize_localization(
                [row for row in joined if row["size_group"] == size]
            )
            for size in sorted({str(row["size_group"]) for row in joined})
        },
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    train_rows, train_totals = load_split_rows(
        args.root, "train", args.train_manifest, args.short_side, args.stride, args.center_radius
    )
    val_rows, val_totals = load_split_rows(
        args.root, "val", args.val_manifest, args.short_side, args.stride, args.center_radius
    )
    by_visibility = defaultdict(list)
    by_size = defaultdict(list)
    for row in train_rows:
        by_visibility[int(row["visibility"])].append(row)
        by_size[str(row["size_group"])].append(row)
    summary = {
        "protocol": {
            "short_side": args.short_side,
            "stride": args.stride,
            "center_sampling_radius_strides": args.center_radius,
            "identity": "image_id with filename verification",
            "candidate_rule": "inside GT and 1.5-stride center region; nearest-center fallback",
            "overlap_rule": "smallest resized-area GT owns contested cells; strict area comparison",
        },
        "train5000": {
            "totals": train_totals,
            "overall": aggregate(train_rows),
            "by_visibility": {
                str(key): aggregate(value) for key, value in sorted(by_visibility.items())
            },
            "by_resized_size": {
                key: aggregate(value) for key, value in sorted(by_size.items())
            },
        },
        "val600": {
            "totals": val_totals,
            "overall": aggregate(val_rows),
            "localization_relationship": localization_relationship(
                val_rows, args.val_localization_csv
            ),
        },
        "regression_only_top4_projection": {
            "definition": (
                "After unchanged production ownership, retain at most four final-owned "
                "locations nearest each GT center for regression/centerness only; "
                "classification remains unchanged; count projection, not trained"
            ),
            "train5000": {
                "overall": regression_top4_projection(train_rows),
                "by_visibility": {
                    str(visibility): regression_top4_projection(
                        [row for row in train_rows if row["visibility"] == visibility]
                    )
                    for visibility in (20, 40, 70, 100)
                },
            },
            "val600": {
                "overall": regression_top4_projection(val_rows),
            },
        },
    }
    write_rows(args.output_dir / "train5000_per_gt_assignment.csv", train_rows)
    write_rows(args.output_dir / "val600_per_gt_assignment.csv", val_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
