#!/usr/bin/env python3
"""Validate the official RGBTDronePerson release without modifying source data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn
from scipy.optimize import linear_sum_assignment


CATEGORY_NAMES = {0: "person", 1: "rider", 2: "crowd", 3: "uncertain"}
HUMAN_CATEGORIES = {"person", "rider", "crowd"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "p95": percentile(values, 95),
        "max": float(max(values)),
    }


def iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def box_center(box: list[float]) -> tuple[float, float]:
    x, y, w, h = box
    return x + 0.5 * w, y + 0.5 * h


def load_coco(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"images", "annotations", "categories"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"{path} lacks keys: {sorted(missing)}")
    return payload


def coco_index(payload: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    id_to_image = {int(row["id"]): row for row in payload["images"]}
    by_filename = {str(row["file_name"]): row for row in payload["images"]}
    annotations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in payload["annotations"]:
        image = id_to_image.get(int(ann["image_id"]))
        if image is not None:
            annotations[str(image["file_name"])].append(ann)
    for rows in annotations.values():
        rows.sort(key=lambda row: int(row["id"]))
    return by_filename, annotations


def parse_xml(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    size = root.find("size")
    objects = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        objects.append(
            {
                "name": str(obj.findtext("name")),
                "bbox_voc": [
                    int(box.findtext("xmin")),
                    int(box.findtext("ymin")),
                    int(box.findtext("xmax")),
                    int(box.findtext("ymax")),
                ],
                "difficult": int(obj.findtext("difficult", "0")),
                "truncated": int(obj.findtext("truncated", "0")),
            }
        )
    return {
        "folder": root.findtext("folder"),
        "filename": root.findtext("filename"),
        "path": root.findtext("path"),
        "width": int(size.findtext("width")),
        "height": int(size.findtext("height")),
        "depth": int(size.findtext("depth")),
        "objects": objects,
    }


def phash(path: Path) -> int:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    coeff = dctn(array, type=2, norm="ortho")[:8, :8]
    flat = coeff.reshape(-1)
    median = float(np.median(flat[1:]))
    bits = flat > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def thumbnail_correlation(first: Path, second: Path) -> float:
    arrays = []
    for path in (first, second):
        with Image.open(path) as image:
            array = np.asarray(image.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float64)
        array -= array.mean()
        norm = float(np.linalg.norm(array))
        arrays.append(array / norm if norm > 0 else array)
    return float(np.sum(arrays[0] * arrays[1]))


def validate_coco(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    images = payload["images"]
    annotations = payload["annotations"]
    categories = {int(row["id"]): str(row["name"]) for row in payload["categories"]}
    image_ids = [int(row["id"]) for row in images]
    filenames = [str(row["file_name"]) for row in images]
    ann_ids = [int(row["id"]) for row in annotations]
    image_by_id = {int(row["id"]): row for row in images}
    invalid = []
    class_counts: Counter[str] = Counter()
    widths: list[float] = []
    heights: list[float] = []
    areas: list[float] = []
    for ann in annotations:
        image = image_by_id.get(int(ann["image_id"]))
        category = categories.get(int(ann["category_id"]))
        if image is None:
            invalid.append({"annotation_id": ann.get("id"), "reason": "unknown image_id"})
            continue
        if category is None:
            invalid.append({"annotation_id": ann.get("id"), "reason": "unknown category_id"})
            continue
        box = [float(value) for value in ann["bbox"]]
        x, y, width, height = box
        if width <= 0 or height <= 0:
            invalid.append({"annotation_id": ann.get("id"), "reason": "non-positive box"})
        if x < 0 or y < 0 or x + width > float(image["width"]) or y + height > float(image["height"]):
            invalid.append({"annotation_id": ann.get("id"), "reason": "out-of-bounds box", "bbox": box})
        if not math.isclose(float(ann.get("area", width * height)), width * height, rel_tol=0.0, abs_tol=1e-6):
            invalid.append({"annotation_id": ann.get("id"), "reason": "area mismatch"})
        class_counts[category] += 1
        widths.append(width)
        heights.append(height)
        areas.append(width * height)
    return {
        "name": name,
        "images": len(images),
        "annotations": len(annotations),
        "categories": categories,
        "class_counts": dict(sorted(class_counts.items())),
        "duplicate_image_ids": len(image_ids) - len(set(image_ids)),
        "duplicate_filenames": len(filenames) - len(set(filenames)),
        "duplicate_annotation_ids": len(ann_ids) - len(set(ann_ids)),
        "invalid_annotations": invalid,
        "box_width": summarize(widths),
        "box_height": summarize(heights),
        "box_area": summarize(areas),
    }


def validate_split(
    dataset_root: Path,
    split: str,
    coco_payload: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, tuple[str, str]], dict[str, tuple[int, int]]]:
    split_root = dataset_root / split
    modality_files = {
        modality: {path.name: path for path in sorted((split_root / modality).glob("*.jpg"))}
        for modality in ("visible", "thermal")
    }
    xml_files = {path.stem + ".jpg": path for path in sorted((split_root / "annotation").glob("*.xml"))}
    visible_names = set(modality_files["visible"])
    thermal_names = set(modality_files["thermal"])
    xml_names = set(xml_files)
    coco_names = {str(row["file_name"]) for row in coco_payload["images"]}
    all_names = sorted(visible_names | thermal_names | xml_names | coco_names)
    coco_by_filename, coco_annotations = coco_index(coco_payload)
    errors = []
    warnings = []
    pairs = []
    hashes: dict[str, tuple[str, str]] = {}
    phashes: dict[str, tuple[int, int]] = {}
    dimension_counts: Counter[tuple[int, int, str, str]] = Counter()
    xml_class_counts: Counter[str] = Counter()
    xml_json_mismatches = []
    for filename in all_names:
        paths = {modality: modality_files[modality].get(filename) for modality in ("visible", "thermal")}
        xml_path = xml_files.get(filename)
        coco_image = coco_by_filename.get(filename)
        missing = [name for name, value in {**paths, "xml": xml_path, "coco": coco_image}.items() if value is None]
        if missing:
            errors.append({"filename": filename, "reason": "missing components", "components": missing})
            continue
        image_info: dict[str, dict[str, Any]] = {}
        for modality, path in paths.items():
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    size = image.size
                    mode = image.mode
            except Exception as error:
                errors.append({"filename": filename, "reason": f"unreadable {modality}", "error": repr(error)})
                continue
            image_info[modality] = {"size": size, "mode": mode, "path": path}
            dimension_counts[(size[0], size[1], modality, mode)] += 1
        if len(image_info) != 2:
            continue
        xml = parse_xml(xml_path)
        for obj in xml["objects"]:
            xml_class_counts[obj["name"]] += 1
        expected = []
        for obj in xml["objects"]:
            xmin, ymin, xmax, ymax = obj["bbox_voc"]
            expected.append((obj["name"], [xmin - 1, ymin - 1, xmax - xmin, ymax - ymin]))
        observed = [
            (CATEGORY_NAMES.get(int(ann["category_id"]), str(ann["category_id"])), [int(v) for v in ann["bbox"]])
            for ann in coco_annotations.get(filename, [])
        ]
        if expected != observed:
            xml_json_mismatches.append({"filename": filename, "xml": expected, "json": observed})
        if xml["filename"] != filename:
            errors.append({"filename": filename, "reason": "XML filename mismatch", "xml_filename": xml["filename"]})
        for modality, info in image_info.items():
            if info["size"] != (xml["width"], xml["height"]):
                warnings.append(
                    {
                        "filename": filename,
                        "reason": f"{modality}/XML annotation-canvas dimension mismatch",
                        "image_dimensions": list(info["size"]),
                        "annotation_canvas_dimensions": [xml["width"], xml["height"]],
                    }
                )
        if (int(coco_image["width"]), int(coco_image["height"])) != (xml["width"], xml["height"]):
            errors.append({"filename": filename, "reason": "COCO/XML dimension mismatch"})
        visible_sha = sha256_file(paths["visible"])
        thermal_sha = sha256_file(paths["thermal"])
        hashes[filename] = (visible_sha, thermal_sha)
        visible_phash = phash(paths["visible"])
        thermal_phash = phash(paths["thermal"])
        phashes[filename] = (visible_phash, thermal_phash)
        pairs.append(
            {
                "split": split,
                "filename": filename,
                "visible_path": str(paths["visible"].resolve()),
                "thermal_path": str(paths["thermal"].resolve()),
                "annotation_xml": str(xml_path.resolve()),
                "width": xml["width"],
                "height": xml["height"],
                "visible_mode": image_info["visible"]["mode"],
                "thermal_mode": image_info["thermal"]["mode"],
                "visible_sha256": visible_sha,
                "thermal_sha256": thermal_sha,
                "object_count": len(xml["objects"]),
            }
        )
    summary = {
        "split": split,
        "visible_files": len(visible_names),
        "thermal_files": len(thermal_names),
        "xml_files": len(xml_names),
        "coco_images": len(coco_names),
        "complete_pairs": len(pairs),
        "errors": errors,
        "warnings": warnings,
        "xml_json_mismatch_count": len(xml_json_mismatches),
        "xml_json_mismatch_examples": xml_json_mismatches[:5],
        "xml_class_counts": dict(sorted(xml_class_counts.items())),
        "dimension_mode_counts": [
            {"width": key[0], "height": key[1], "modality": key[2], "mode": key[3], "count": count}
            for key, count in sorted(dimension_counts.items())
        ],
    }
    return summary, pairs, hashes, phashes


def annotation_alignment(
    thermal_payload: dict[str, Any], visible_payload: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    thermal_images, thermal = coco_index(thermal_payload)
    visible_images, visible = coco_index(visible_payload)
    filenames = sorted(set(thermal_images) & set(visible_images))
    rows: list[dict[str, Any]] = []
    unmatched_thermal = 0
    unmatched_visible = 0
    for filename in filenames:
        thermal_by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
        visible_by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in thermal.get(filename, []):
            thermal_by_class[int(ann["category_id"])].append(ann)
        for ann in visible.get(filename, []):
            visible_by_class[int(ann["category_id"])].append(ann)
        for category_id in sorted(set(thermal_by_class) | set(visible_by_class)):
            thermal_rows = thermal_by_class[category_id]
            visible_rows = visible_by_class[category_id]
            if not thermal_rows or not visible_rows:
                unmatched_thermal += len(thermal_rows)
                unmatched_visible += len(visible_rows)
                continue
            costs = np.zeros((len(thermal_rows), len(visible_rows)), dtype=np.float64)
            for ti, tann in enumerate(thermal_rows):
                tcx, tcy = box_center([float(v) for v in tann["bbox"]])
                for vi, vann in enumerate(visible_rows):
                    vcx, vcy = box_center([float(v) for v in vann["bbox"]])
                    costs[ti, vi] = math.hypot(vcx - tcx, vcy - tcy)
            thermal_indices, visible_indices = linear_sum_assignment(costs)
            unmatched_thermal += len(thermal_rows) - len(thermal_indices)
            unmatched_visible += len(visible_rows) - len(visible_indices)
            for ti, vi in zip(thermal_indices.tolist(), visible_indices.tolist()):
                tann, vann = thermal_rows[ti], visible_rows[vi]
                tbox = [float(v) for v in tann["bbox"]]
                vbox = [float(v) for v in vann["bbox"]]
                tcx, tcy = box_center(tbox)
                vcx, vcy = box_center(vbox)
                distance = math.hypot(vcx - tcx, vcy - tcy)
                rows.append(
                    {
                        "filename": filename,
                        "category_id": category_id,
                        "category": CATEGORY_NAMES.get(category_id, str(category_id)),
                        "thermal_annotation_id": int(tann["id"]),
                        "visible_annotation_id": int(vann["id"]),
                        "thermal_bbox": tbox,
                        "visible_bbox": vbox,
                        "dx_visible_minus_thermal": vcx - tcx,
                        "dy_visible_minus_thermal": vcy - tcy,
                        "center_distance_px": distance,
                        "center_distance_short672_px": distance * (672.0 / 512.0),
                        "same_coordinate_iou": iou_xywh(tbox, vbox),
                        "width_ratio_visible_over_thermal": vbox[2] / tbox[2] if tbox[2] > 0 else None,
                        "height_ratio_visible_over_thermal": vbox[3] / tbox[3] if tbox[3] > 0 else None,
                        "high_confidence_match": distance <= 32.0,
                    }
                )
    human = [row for row in rows if row["category"] in HUMAN_CATEGORIES]
    confident = [row for row in human if row["high_confidence_match"]]
    distances = [float(row["center_distance_px"]) for row in human]
    scaled = [float(row["center_distance_short672_px"]) for row in human]
    confident_scaled = [float(row["center_distance_short672_px"]) for row in confident]
    ious = [float(row["same_coordinate_iou"]) for row in human]
    summary = {
        "paired_subset_images": len(filenames),
        "matched_annotations_all_classes": len(rows),
        "matched_human_annotations": len(human),
        "high_confidence_human_matches_distance_le_32px": len(confident),
        "unmatched_thermal_annotations": unmatched_thermal,
        "unmatched_visible_annotations": unmatched_visible,
        "human_center_distance_original_px": summarize(distances),
        "human_center_distance_short672_px": summarize(scaled),
        "high_confidence_human_center_distance_short672_px": summarize(confident_scaled),
        "human_same_coordinate_iou": summarize(ious),
        "human_dx_visible_minus_thermal": summarize([float(row["dx_visible_minus_thermal"]) for row in human]),
        "human_dy_visible_minus_thermal": summarize([float(row["dy_visible_minus_thermal"]) for row in human]),
        "human_iou_ge_0_50": sum(value >= 0.5 for value in ious),
        "human_iou_ge_0_75": sum(value >= 0.75 for value in ious),
    }
    summary["by_category"] = {}
    for category in sorted(HUMAN_CATEGORIES):
        category_rows = [row for row in human if row["category"] == category]
        summary["by_category"][category] = {
            "matches": len(category_rows),
            "center_distance_original_px": summarize([float(row["center_distance_px"]) for row in category_rows]),
            "same_coordinate_iou": summarize([float(row["same_coordinate_iou"]) for row in category_rows]),
            "iou_ge_0_50": sum(float(row["same_coordinate_iou"]) >= 0.5 for row in category_rows),
        }
    median = summary["high_confidence_human_center_distance_short672_px"]["median"]
    p95 = summary["high_confidence_human_center_distance_short672_px"]["p95"]
    summary["same_cell_mean_alignment_gate"] = {
        "criterion": "median <= 8 and p95 <= 16 resized pixels",
        "passed": bool(median is not None and p95 is not None and median <= 8.0 and p95 <= 16.0),
    }
    return rows, summary


def duplicate_summary(
    dataset_root: Path,
    train_hashes: dict[str, tuple[str, str]],
    val_hashes: dict[str, tuple[str, str]],
    train_phashes: dict[str, tuple[int, int]],
    val_phashes: dict[str, tuple[int, int]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    exact = {}
    for modality_index, modality in enumerate(("visible", "thermal")):
        reverse: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for split, hashes in (("train", train_hashes), ("val", val_hashes)):
            for filename, pair in hashes.items():
                reverse[pair[modality_index]].append((split, filename))
        groups = [members for members in reverse.values() if len(members) > 1]
        cross = [members for members in groups if {split for split, _ in members} == {"train", "val"}]
        exact[modality] = {"duplicate_hash_groups": len(groups), "cross_split_duplicate_groups": len(cross), "cross_split_examples": cross[:20]}
    train_items = sorted(train_phashes.items())
    near_rows = []
    for val_name, (visible_hash, thermal_hash) in sorted(val_phashes.items()):
        best = None
        for train_name, (train_visible, train_thermal) in train_items:
            visible_distance = (visible_hash ^ train_visible).bit_count()
            thermal_distance = (thermal_hash ^ train_thermal).bit_count()
            combined = visible_distance + thermal_distance
            candidate = (combined, visible_distance, thermal_distance, train_name)
            if best is None or candidate < best:
                best = candidate
        near_rows.append(
            {
                "val_filename": val_name,
                "nearest_train_filename": best[3],
                "combined_phash_hamming": best[0],
                "visible_phash_hamming": best[1],
                "thermal_phash_hamming": best[2],
                "numeric_id_gap": abs(int(Path(val_name).stem) - int(Path(best[3]).stem)),
                "visible_thumbnail_correlation": thumbnail_correlation(
                    dataset_root / "val/visible" / val_name,
                    dataset_root / "train/visible" / best[3],
                ),
                "thermal_thumbnail_correlation": thumbnail_correlation(
                    dataset_root / "val/thermal" / val_name,
                    dataset_root / "train/thermal" / best[3],
                ),
            }
        )
    near_rows.sort(key=lambda row: (row["combined_phash_hamming"], row["numeric_id_gap"], row["val_filename"]))
    summary = {
        "exact_duplicates": exact,
        "near_duplicate_diagnostic": {
            "method": "paired 64-bit pHash; nearest train pair minimizes visible+thermal Hamming distance",
            "val_pairs": len(near_rows),
            "combined_hamming_le_8": sum(row["combined_phash_hamming"] <= 8 for row in near_rows),
            "combined_hamming_le_16": sum(row["combined_phash_hamming"] <= 16 for row in near_rows),
            "minimum": min((row["combined_phash_hamming"] for row in near_rows), default=None),
            "median": statistics.median(row["combined_phash_hamming"] for row in near_rows) if near_rows else None,
            "strong_candidates_phash_le_8_and_both_correlations_ge_0_95": sum(
                row["combined_phash_hamming"] <= 8
                and row["visible_thumbnail_correlation"] >= 0.95
                and row["thermal_thumbnail_correlation"] >= 0.95
                for row in near_rows
            ),
        },
    }
    return summary, near_rows


def write_alignment_gallery(
    dataset_root: Path,
    thermal_payload: dict[str, Any],
    visible_payload: dict[str, Any],
    alignment_rows: list[dict[str, Any]],
    output_path: Path,
    seed: int,
) -> list[str]:
    thermal_images, thermal = coco_index(thermal_payload)
    visible_images, visible = coco_index(visible_payload)
    by_filename: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in alignment_rows:
        if row["category"] in HUMAN_CATEGORIES:
            by_filename[row["filename"]].append(row)
    ranked = sorted(by_filename, key=lambda name: statistics.median(r["center_distance_px"] for r in by_filename[name]))
    if not ranked:
        return []
    indices = np.linspace(0, len(ranked) - 1, num=min(12, len(ranked)), dtype=int)
    selected = [ranked[index] for index in indices]
    tiles = []
    for filename in selected:
        visible_path = dataset_root / "train/visible" / filename
        thermal_path = dataset_root / "train/thermal" / filename
        with Image.open(visible_path) as image:
            visible_image = image.convert("RGB")
        with Image.open(thermal_path) as image:
            thermal_image = image.convert("RGB")
        for image, rows, color in (
            (visible_image, visible.get(filename, []), (0, 255, 0)),
            (thermal_image, thermal.get(filename, []), (255, 80, 30)),
        ):
            draw = ImageDraw.Draw(image)
            for ann in rows:
                if CATEGORY_NAMES.get(int(ann["category_id"])) not in HUMAN_CATEGORIES:
                    continue
                x, y, width, height = [float(v) for v in ann["bbox"]]
                draw.rectangle((x, y, x + width, y + height), outline=color, width=2)
        tile = Image.new("RGB", (1280, 544), "white")
        tile.paste(visible_image, (0, 32))
        tile.paste(thermal_image, (640, 32))
        draw = ImageDraw.Draw(tile)
        median_distance = statistics.median(row["center_distance_px"] for row in by_filename[filename])
        draw.text((8, 8), f"{filename} visible boxes (green)", fill="black")
        draw.text((648, 8), f"thermal boxes (orange); median matched center shift={median_distance:.1f}px", fill="black")
        tiles.append(tile.resize((960, 408), Image.Resampling.LANCZOS))
    sheet = Image.new("RGB", (960, 408 * len(tiles)), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (0, index * 408))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)
    return selected


def write_near_duplicate_gallery(dataset_root: Path, near_rows: list[dict[str, Any]], output_path: Path) -> list[dict[str, Any]]:
    selected = near_rows[:12]
    tiles = []
    for row in selected:
        names = [("TRAIN", row["nearest_train_filename"]), ("VAL", row["val_filename"])]
        tile = Image.new("RGB", (1280, 1056), "white")
        draw = ImageDraw.Draw(tile)
        draw.text(
            (8, 8),
            f"paired pHash={row['combined_phash_hamming']}  visible corr={row['visible_thumbnail_correlation']:.3f}  thermal corr={row['thermal_thumbnail_correlation']:.3f}",
            fill="black",
        )
        for column, (split_label, filename) in enumerate(names):
            split = split_label.lower()
            with Image.open(dataset_root / split / "visible" / filename) as image:
                visible = image.convert("RGB")
            with Image.open(dataset_root / split / "thermal" / filename) as image:
                thermal = image.convert("RGB")
            x = column * 640
            tile.paste(visible, (x, 32))
            tile.paste(thermal, (x, 544))
            draw.text((x + 8, 516), f"{split_label} {filename}: visible / thermal", fill="white", stroke_width=2, stroke_fill="black")
        tiles.append(tile.resize((640, 528), Image.Resampling.LANCZOS))
    sheet = Image.new("RGB", (640, 528 * len(tiles)), "white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (0, index * 528))
    sheet.save(output_path, quality=92)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261104)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    coco_paths = {
        "train_thermal": args.annotation_root / "train_thermal.json",
        "val_thermal": args.annotation_root / "val_thermal.json",
        "sub_train_thermal": args.annotation_root / "sub_train_thermal.json",
        "sub_train_visible": args.annotation_root / "sub_train_visible.json",
    }
    coco = {name: load_coco(path) for name, path in coco_paths.items()}
    coco_summaries = {name: validate_coco(name, payload) for name, payload in coco.items()}

    train_summary, train_pairs, train_hashes, train_phashes = validate_split(args.dataset_root, "train", coco["train_thermal"])
    val_summary, val_pairs, val_hashes, val_phashes = validate_split(args.dataset_root, "val", coco["val_thermal"])

    alignment_rows, alignment_summary = annotation_alignment(coco["sub_train_thermal"], coco["sub_train_visible"])
    duplicate_report, near_rows = duplicate_summary(args.dataset_root, train_hashes, val_hashes, train_phashes, val_phashes)

    full_train_images, full_train_annotations = coco_index(coco["train_thermal"])
    sub_images, sub_annotations = coco_index(coco["sub_train_thermal"])
    subset_mismatches = []
    for filename in sorted(sub_images):
        full_rows = [(int(row["category_id"]), [float(v) for v in row["bbox"]]) for row in full_train_annotations.get(filename, [])]
        sub_rows = [(int(row["category_id"]), [float(v) for v in row["bbox"]]) for row in sub_annotations.get(filename, [])]
        if full_rows != sub_rows:
            subset_mismatches.append(filename)

    metadata_files = [
        str(path.relative_to(args.dataset_root))
        for path in args.dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() not in IMAGE_SUFFIXES | {".xml"}
    ]
    split_summary = {
        "official_splits": {"train_pairs": len(train_pairs), "val_pairs": len(val_pairs), "test_split_present": False},
        "train_val_filename_overlap": sorted({row["filename"] for row in train_pairs} & {row["filename"] for row in val_pairs}),
        "metadata_files_beyond_images_and_xml": metadata_files,
        "flight_scene_video_identifiers_verified": False,
        "scene_disjoint_claim_supported": False,
        "reason": "release contains numeric filenames, modality folders, and thermal-referenced XML only; no authoritative scene/flight/video metadata",
        "sub_train_thermal_matches_full_train": len(subset_mismatches) == 0,
        "sub_train_mismatch_count": len(subset_mismatches),
        "duplicate_analysis": duplicate_report,
    }

    archive_summary = {
        "path": str(args.archive.resolve()),
        "bytes": args.archive.stat().st_size,
        "sha256": sha256_file(args.archive),
        "expected_official_drive_bytes": 1573829771,
        "size_matches_official_drive": args.archive.stat().st_size == 1573829771,
    }
    integrity = {
        "archive": archive_summary,
        "dataset_root": str(args.dataset_root.resolve()),
        "annotation_root": str(args.annotation_root.resolve()),
        "train": train_summary,
        "val": val_summary,
        "coco": coco_summaries,
        "total_complete_pairs": len(train_pairs) + len(val_pairs),
        "expected_pairs": 6125,
        "pair_count_matches_expected": len(train_pairs) + len(val_pairs) == 6125,
        "total_full_thermal_annotations": len(coco["train_thermal"]["annotations"]) + len(coco["val_thermal"]["annotations"]),
        "expected_total_instances": 70880,
    }
    integrity["annotation_count_matches_expected"] = integrity["total_full_thermal_annotations"] == integrity["expected_total_instances"]

    with (args.output_dir / "pairs_all.jsonl").open("w", encoding="utf-8") as handle:
        for row in train_pairs + val_pairs:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    (args.output_dir / "integrity_summary.json").write_text(json.dumps(integrity, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "alignment_summary.json").write_text(json.dumps(alignment_summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "split_integrity.json").write_text(json.dumps(split_summary, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "alignment_matches.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(alignment_rows[0]))
        writer.writeheader()
        for row in alignment_rows:
            writer.writerow({**row, "thermal_bbox": json.dumps(row["thermal_bbox"]), "visible_bbox": json.dumps(row["visible_bbox"])})
    with (args.output_dir / "near_duplicate_diagnostic.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(near_rows[0]))
        writer.writeheader()
        writer.writerows(near_rows)
    selected = write_alignment_gallery(
        args.dataset_root,
        coco["sub_train_thermal"],
        coco["sub_train_visible"],
        alignment_rows,
        args.output_dir / "alignment_gallery.jpg",
        args.seed,
    )
    near_selected = write_near_duplicate_gallery(args.dataset_root, near_rows, args.output_dir / "near_duplicate_gallery.jpg")
    fatal = bool(
        train_summary["errors"]
        or val_summary["errors"]
        or train_summary["xml_json_mismatch_count"]
        or val_summary["xml_json_mismatch_count"]
        or not integrity["pair_count_matches_expected"]
        or not integrity["annotation_count_matches_expected"]
    )
    known_defects = (
        len(train_summary["warnings"])
        + len(val_summary["warnings"])
        + sum(len(summary["invalid_annotations"]) for summary in coco_summaries.values())
    )
    run_summary = {
        "status": "INVALID" if fatal else ("VALID_WITH_KNOWN_DEFECTS" if known_defects else "VALID"),
        "integrity_summary": "integrity_summary.json",
        "alignment_summary": "alignment_summary.json",
        "split_integrity": "split_integrity.json",
        "gallery_selected_filenames": selected,
        "near_duplicate_gallery_rows": near_selected,
        "known_defect_records": known_defects,
        "seed": args.seed,
    }
    (args.output_dir / "validation_run_summary.json").write_text(json.dumps(run_summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run": run_summary, "pairs": integrity["total_complete_pairs"], "annotations": integrity["total_full_thermal_annotations"], "alignment": alignment_summary, "split": split_summary}, indent=2))


if __name__ == "__main__":
    main()
