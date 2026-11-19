#!/usr/bin/env python3
"""Build isolated Phase 10D review packages from saved development predictions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from forestpersons.forestbelongings import attribute_person_predictions, box_iou, load_coco  # noqa: E402
from forestpersons.forestbelongings_hard_negative import (  # noqa: E402
    confidence_stratum,
    stratified_review_sample,
)
from forestpersons.forestbelongings_review import stable_detection_id  # noqa: E402


COLORS = {
    "person": "#2ecc71", "clothes": "#e74c3c", "bag": "#f39c12",
    "shoes": "#9b59b6", "hat": "#3498db", "gloves": "#1abc9c", "etc": "#95a5a6",
}
DEFAULT_LIMITS = {"training": 120, "calibration": 60, "development_evaluation": 60}


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, width, height = map(float, box)
    return [x, y, x + width, y + height]


def load_prediction_spec(specification: str) -> tuple[str, list[dict[str, Any]]]:
    model_id, path_text = specification.split("=", 1)
    payload = json.loads(Path(path_text).read_text(encoding="utf-8"))
    return model_id, [{
        "image_id": int(row["image_id"]),
        "box": xywh_to_xyxy(row["bbox"]),
        "score": float(row["score"]),
    } for row in payload]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--predictions", action="append", required=True, help="MODEL=COCO_JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")

    coco = load_coco(args.annotations)
    categories = {int(row["id"]): str(row["name"]) for row in coco["categories"]}
    annotations: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in coco["annotations"]:
        annotations[int(row["image_id"])].append(row)

    manifests: dict[str, list[dict[str, Any]]] = {}
    records: dict[int, dict[str, Any]] = {}
    for partition in DEFAULT_LIMITS:
        path = args.manifest_dir / f"{partition}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        manifests[partition] = rows
        for row in rows:
            image_id = int(row["image_id"])
            if image_id in records:
                raise ValueError(f"duplicate development image ID: {image_id}")
            records[image_id] = row

    by_model_image: dict[str, defaultdict[int, list[dict[str, Any]]]] = {}
    for specification in args.predictions:
        model_id, predictions = load_prediction_spec(specification)
        if model_id in by_model_image:
            raise ValueError(f"duplicate model prediction input: {model_id}")
        grouped: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
        for prediction in predictions:
            if prediction["image_id"] in records:
                grouped[prediction["image_id"]].append(prediction)
        by_model_image[model_id] = grouped

    candidate_rows: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for image_id, record in records.items():
        people, belongings, ignores = [], [], []
        for annotation in annotations[image_id]:
            box = xywh_to_xyxy(annotation["bbox"])
            category = categories[int(annotation["category_id"])]
            if int(annotation.get("iscrowd", 0)):
                ignores.append(box)
            elif category == "person":
                people.append(box)
            else:
                belongings.append({
                    "box": box, "category": category,
                    "annotation_id": int(annotation["id"]),
                })
        for model_id, grouped in by_model_image.items():
            attributed = attribute_person_predictions(
                grouped[image_id], people, belongings, ignores
            )
            for row in attributed:
                detection_id = stable_detection_id(
                    model_id, image_id, row["box"], row["score"]
                )
                agreement = any(
                    other_model != model_id and any(
                        box_iou(row["box"], other["box"]) >= 0.5
                        for other in other_grouped[image_id]
                    )
                    for other_model, other_grouped in by_model_image.items()
                )
                candidate_rows[str(record["phase10d_partition"])].append({
                    "detection_id": detection_id,
                    "sample_key": str(record["sample_key"]),
                    "image_id": image_id,
                    "official_split": "train",
                    "phase10d_partition": str(record["phase10d_partition"]),
                    "model_id": model_id,
                    "detector_checkpoint_role": "fixed_historical_reference",
                    "acquisition_group": str(record["acquisition_group"]),
                    "sequence_id": str(record["sequence_id"]),
                    "source_file": str(record["file_name"]),
                    "box_xyxy": [float(value) for value in row["box"]],
                    "score": float(row["score"]),
                    "centerness": None,
                    "automatic_outcome": str(row["outcome"]),
                    "automatic_suggestion_only": True,
                    "belonging_category": row.get("belonging_category"),
                    "belonging_annotation_id": row.get("belonging_annotation_id"),
                    "belonging_overlap_iou": float(row.get("overlap_iou", 0.0)),
                    "confidence_stratum": confidence_stratum(model_id, float(row["score"])),
                    "detector_agreement": agreement,
                    "review_status": "unreviewed",
                })

    args.output_dir.mkdir(parents=True)
    global_summary: dict[str, Any] = {
        "schema_version": 1,
        "automatic_overlap_is_not_human_ground_truth": True,
        "partitions": {},
    }
    for partition, maximum in DEFAULT_LIMITS.items():
        selected = stratified_review_sample(candidate_rows[partition], maximum=maximum)
        package = args.output_dir / partition
        image_output = package / "images"
        image_output.mkdir(parents=True)
        cases = []
        for index, case in enumerate(selected, 1):
            image_path = args.image_root / case["source_file"]
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
            draw = ImageDraw.Draw(image)
            for annotation in annotations[case["image_id"]]:
                category = categories[int(annotation["category_id"])]
                box = xywh_to_xyxy(annotation["bbox"])
                draw.rectangle(box, outline=COLORS[category], width=3)
                draw.text((box[0] + 2, box[1] + 2), category, fill=COLORS[category],
                          stroke_fill="black", stroke_width=2)
            draw.rectangle(case["box_xyxy"], outline="white", width=4)
            label = (
                f"{case['model_id']} person {case['score']:.3f} "
                f"AUTO:{case['automatic_outcome']}"
            )
            draw.text(
                (max(0, case["box_xyxy"][0]), max(0, case["box_xyxy"][1] - 20)),
                label, fill="white", stroke_fill="black", stroke_width=2,
            )
            output_name = f"{index:03d}_{case['model_id']}_{case['image_id']}.jpg"
            image.save(image_output / output_name, quality=90)
            cases.append({**case, "review_image": f"images/{output_name}"})
        (package / "cases.json").write_text(
            json.dumps({"schema_version": 1, "cases": cases}, indent=2) + "\n",
            encoding="utf-8",
        )
        (package / "reviews.json").write_text(
            json.dumps({"schema_version": 1, "reviews": {}}, indent=2) + "\n",
            encoding="utf-8",
        )
        all_counts = Counter(
            (row["model_id"], row["automatic_outcome"], row["confidence_stratum"])
            for row in candidate_rows[partition]
        )
        selected_counts = Counter(
            (row["model_id"], row["automatic_outcome"], row["confidence_stratum"])
            for row in selected
        )
        summary = {
            "partition": partition,
            "source_images": len(manifests[partition]),
            "eligible_candidates": len(candidate_rows[partition]),
            "selected_cases": len(cases),
            "human_reviewed_cases": 0,
            "sampling_method": "deterministic_round_robin_by_model_outcome_category_confidence_agreement",
            "maximum_cases": maximum,
            "maximum_cases_per_image": 3,
            "selected_source_images": len({row["sample_key"] for row in cases}),
            "selected_strata": {"|".join(key): value for key, value in sorted(selected_counts.items())},
            "eligible_strata": {"|".join(key): value for key, value in sorted(all_counts.items())},
            "automatically_suggested_labels_are_human_labels": False,
        }
        (package / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        global_summary["partitions"][partition] = summary
    (args.output_dir / "summary.json").write_text(
        json.dumps(global_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(global_summary, indent=2))


if __name__ == "__main__":
    main()
