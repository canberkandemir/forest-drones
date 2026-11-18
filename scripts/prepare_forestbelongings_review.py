#!/usr/bin/env python3
"""Prepare a local-only deterministic review package for Phase 10B candidates."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


COLORS = {
    "person": "#2ecc71", "clothes": "#e74c3c", "bag": "#f39c12",
    "shoes": "#9b59b6", "hat": "#3498db", "gloves": "#1abc9c", "etc": "#95a5a6",
}


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, width, height = map(float, box)
    return [x, y, x + width, y + height]


def parse_box(value: str) -> list[float]:
    box = ast.literal_eval(value)
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError(f"invalid serialized box: {value}")
    return [float(item) for item in box]


def box_iou(first: list[float], second: list[float]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union else 0.0


def load_candidates(specifications: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for specification in specifications:
        model, path_text = specification.split("=", 1)
        with Path(path_text).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["outcome"] not in (
                    "belonging_overlap_requires_review", "ignored_region", "ambiguous_or_other"
                ):
                    continue
                rows.append({
                    **row, "model": model, "image_id": int(row["image_id"]),
                    "score": float(row["score"]), "box": parse_box(row["box"]),
                    "overlap_iou": float(row["overlap_iou"]),
                })
    by_image: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    for row in rows:
        row["model_disagreement"] = not any(
            other["model"] != row["model"] and box_iou(row["box"], other["box"]) >= 0.5
            for other in by_image[row["image_id"]]
        )
    priority = {"belonging_overlap_requires_review": 0, "ignored_region": 1, "ambiguous_or_other": 2}
    return sorted(rows, key=lambda row: (
        priority[row["outcome"]], not row["model_disagreement"],
        -row["score"], row["model"], row["image_id"],
    ))


def select_representative(rows: list[dict[str, Any]], maximum: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    per_bucket: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    per_image: defaultdict[int, int] = defaultdict(int)
    for row in rows:
        category = row.get("belonging_category") or "none"
        bucket = (row["model"], row["outcome"], category)
        if per_bucket[bucket] >= 4 or per_image[row["image_id"]] >= 2:
            continue
        selected.append(row); per_bucket[bucket] += 1; per_image[row["image_id"]] += 1
        if len(selected) >= maximum:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--attributions", action="append", required=True, help="MODEL=CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=60)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    manifest = {
        int(row["image_id"]): row for row in
        (json.loads(line) for line in args.manifest.read_text().splitlines() if line)
        if row["primary_evaluation_eligible"]
    }
    coco = json.loads(args.annotations.read_text())
    category_names = {int(row["id"]): row["name"] for row in coco["categories"]}
    annotations: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in coco["annotations"]:
        if int(row["image_id"]) in manifest:
            annotations[int(row["image_id"])].append(row)
    selected = select_representative(load_candidates(args.attributions), args.max_cases)
    args.output_dir.mkdir(parents=True)
    review_rows = []
    for index, row in enumerate(selected, 1):
        record = manifest[row["image_id"]]
        image_path = args.image_root / record["file_name"]
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        draw = ImageDraw.Draw(image)
        for annotation in annotations[row["image_id"]]:
            category = category_names[int(annotation["category_id"])]
            box = xywh_to_xyxy(annotation["bbox"])
            draw.rectangle(box, outline=COLORS[category], width=3)
            draw.text((box[0] + 2, box[1] + 2), category, fill=COLORS[category], stroke_fill="black", stroke_width=2)
        draw.rectangle(row["box"], outline="white", width=4)
        label = f"{row['model']} person {row['score']:.3f} {row['outcome']}"
        draw.text((max(0, row["box"][0]), max(0, row["box"][1] - 18)), label, fill="white", stroke_fill="black", stroke_width=2)
        output_name = f"{index:03d}_{row['model']}_{row['image_id']}.jpg"
        image.save(args.output_dir / output_name, quality=90)
        review_rows.append({
            "case_id": index, "review_image": output_name, "model": row["model"],
            "image_id": row["image_id"], "source_file": record["file_name"],
            "score": row["score"], "outcome": row["outcome"],
            "belonging_category": row.get("belonging_category", ""),
            "overlap_iou": row["overlap_iou"], "review_status": "", "reviewer_note": "",
            "model_disagreement": row["model_disagreement"],
        })
    with (args.output_dir / "review_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_rows[0]) if review_rows else ["case_id"])
        writer.writeheader(); writer.writerows(review_rows)
    (args.output_dir / "README.txt").write_text(
        "Local manual-review package. White: detector person prediction; colored: released GT.\n"
        "Candidate overlap is not a confirmed false positive. Fill review_status manually.\n",
        encoding="utf-8",
    )
    print(json.dumps({"cases": len(review_rows), "output": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
