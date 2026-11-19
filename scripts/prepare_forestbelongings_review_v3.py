#!/usr/bin/env python3
"""Upgrade the frozen Phase 10B selection into an auditable local review package."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from forestpersons.forestbelongings_review import stable_detection_id


MODEL_COLORS = {"yolo": "#ffffff", "frozen": "#00d7ff", "lora": "#ff4fd8"}
MODEL_TITLES = {"yolo": "YOLO11s", "frozen": "Frozen MVR", "lora": "LoRA MVR"}
THRESHOLDS = {"yolo": 0.04, "frozen": 0.59, "lora": 0.59}


def _box(value: str) -> list[float]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValueError(f"invalid attribution box: {value}")
    return [float(item) for item in parsed]


def _xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, width, height = map(float, box)
    return [x, y, x + width, y + height]


def _load_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    return {
        int(row["image_id"]): row
        for row in (json.loads(line) for line in path.read_text().splitlines() if line)
    }


def _load_attributions(specifications: list[str]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for specification in specifications:
        model, text_path = specification.split("=", 1)
        with Path(text_path).open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row["image_id"] = int(row["image_id"])
            row["score"] = float(row["score"])
            row["box_xyxy"] = _box(row["box"])
            row["overlap_iou"] = float(row["overlap_iou"])
        result[model] = rows
    return result


def _load_predictions(specifications: list[str]) -> dict[str, dict[int, list[dict[str, Any]]]]:
    result: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for specification in specifications:
        model, text_path = specification.split("=", 1)
        grouped: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in json.loads(Path(text_path).read_text(encoding="utf-8")):
            if float(row["score"]) >= THRESHOLDS[model]:
                grouped[int(row["image_id"])].append({
                    "box_xyxy": _xywh_to_xyxy(row["bbox"]),
                    "score": float(row["score"]),
                })
        for rows in grouped.values():
            rows.sort(key=lambda item: -item["score"])
            del rows[300:]
        result[model] = dict(grouped)
    return result


def _match_target(row: dict[str, str], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    compatible = [
        candidate for candidate in candidates
        if candidate["image_id"] == int(row["image_id"])
        and candidate["outcome"] == row["outcome"]
        and candidate.get("belonging_category", "") == row["belonging_category"]
    ]
    if not compatible:
        raise ValueError(f"cannot reconstruct review case {row['case_id']}")
    target = min(compatible, key=lambda item: abs(item["score"] - float(row["score"])))
    if abs(target["score"] - float(row["score"])) > 1e-7:
        raise ValueError(f"score mismatch for review case {row['case_id']}")
    return target


def _draw_predictions(
    image: Image.Image, predictions: dict[str, dict[int, list[dict[str, Any]]]],
    image_id: int, target_model: str, target_box: list[float],
) -> Image.Image:
    rendered = image.copy()
    draw = ImageDraw.Draw(rendered)
    for model in ("yolo", "frozen", "lora"):
        color = MODEL_COLORS[model]
        for prediction in predictions[model].get(image_id, []):
            box = prediction["box_xyxy"]
            draw.rectangle(box, outline=color, width=2)
            draw.text(
                (max(0, box[0]), max(0, box[1] - 13)),
                f"{MODEL_TITLES[model]} {prediction['score']:.2f}", fill=color,
                stroke_fill="black", stroke_width=2,
            )
    draw.rectangle(target_box, outline="#ffe600", width=5)
    draw.text(
        (max(0, target_box[0]), max(0, target_box[1] - 30)),
        f"REVIEW TARGET: {MODEL_TITLES[target_model]}", fill="#ffe600",
        stroke_fill="black", stroke_width=2,
    )
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-package", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--attributions", action="append", required=True, help="MODEL=CSV")
    parser.add_argument("--predictions", action="append", required=True, help="MODEL=JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")

    manifest = _load_jsonl(args.manifest)
    attributions = _load_attributions(args.attributions)
    predictions = _load_predictions(args.predictions)
    with (args.legacy_package / "review_manifest.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        legacy_rows = list(csv.DictReader(handle))
    if len(legacy_rows) != 60:
        raise ValueError(f"expected frozen 60-case selection, found {len(legacy_rows)}")

    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True)
    cases: list[dict[str, Any]] = []
    for legacy in legacy_rows:
        model = legacy["model"]
        target = _match_target(legacy, attributions[model])
        image_id = int(legacy["image_id"])
        record = manifest[image_id]
        if not record["primary_evaluation_eligible"]:
            raise ValueError(f"review image {image_id} is outside frozen primary evaluation")
        source = args.image_root / record["file_name"]
        with Image.open(source) as opened:
            original = opened.convert("RGB")
        right = _draw_predictions(original, predictions, image_id, model, target["box_xyxy"])
        legacy_overlay_path = args.legacy_package / legacy["review_image"]
        with Image.open(legacy_overlay_path) as opened:
            left = opened.convert("RGB")
        if left.size != right.size:
            left = left.resize(right.size)
        composite = Image.new("RGB", (left.width + right.width, left.height), "black")
        composite.paste(left, (0, 0)); composite.paste(right, (left.width, 0))
        draw = ImageDraw.Draw(composite)
        draw.rectangle((0, 0, left.width, 25), fill="black")
        draw.rectangle((left.width, 0, composite.width, 25), fill="black")
        draw.text((8, 6), "Released GT + selected target (legacy overlay)", fill="white")
        draw.text((left.width + 8, 6), "Original RGB + all fixed-threshold predictions", fill="white")
        output_name = f"{int(legacy['case_id']):03d}_{model}_{image_id}.jpg"
        composite.save(image_dir / output_name, quality=92)
        detection_id = stable_detection_id(model, image_id, target["box_xyxy"], target["score"])
        cases.append({
            "case_number": int(legacy["case_id"]),
            "detection_id": detection_id,
            "image_id": image_id,
            "model_id": model,
            "acquisition_group": record["acquisition_group"],
            "sequence_id": record["sequence_id"],
            "source_file": record["file_name"],
            "box_xyxy": target["box_xyxy"],
            "score": target["score"],
            "candidate_outcome": target["outcome"],
            "belonging_category": target.get("belonging_category", ""),
            "belonging_overlap_iou": target["overlap_iou"],
            "model_disagreement": legacy["model_disagreement"].lower() == "true",
            "review_image": f"images/{output_name}",
            "held_out_phase10b_primary": True,
            "eligible_for_filter_training_or_calibration": False,
        })

    package = {
        "schema_version": 1,
        "selection": {
            "source": str(args.legacy_package),
            "cases": len(cases),
            "unique_images": len({case["image_id"] for case in cases}),
            "sampling": "category-balanced and enriched for model disagreement",
            "population_rate_estimation_valid": False,
        },
        "labels": [
            "confirmed_person", "confirmed_belonging_false_positive",
            "other_confirmed_false_positive", "ambiguous", "ignore_crowd",
        ],
        "cases": cases,
    }
    (args.output_dir / "cases.json").write_text(
        json.dumps(package, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True) + "\n")
    (args.output_dir / "reviews.json").write_text(
        json.dumps({"schema_version": 1, "reviews": {}}, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "README.txt").write_text(
        "Phase 10C local review package. No case is human-reviewed initially.\n"
        "Left panel: released GT and selected target from the frozen Phase 10B package.\n"
        "Right panel: original RGB with YOLO (white), Frozen MVR (cyan), LoRA MVR "
        "(magenta), and selected target (yellow).\n"
        "These held-out cases are qualitative/evaluation annotations only and must never "
        "train or calibrate a filter.\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output_dir), "cases": len(cases),
                      "unique_images": package["selection"]["unique_images"]}, indent=2))


if __name__ == "__main__":
    main()
