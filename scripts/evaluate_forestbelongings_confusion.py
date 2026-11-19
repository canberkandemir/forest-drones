#!/usr/bin/env python3
"""Evaluate saved person predictions against ForestBelongings conservatively.

This entry point requires online/offline W&B initialization because it performs
an actual model-output evaluation.  It never calls an overlap a confirmed false
positive without separate review evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from forestpersons.experiment_tracking import (  # noqa: E402
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)
from forestpersons.forestbelongings import (  # noqa: E402
    BELONGING_CATEGORIES,
    attribute_person_predictions,
    load_coco,
    summarize_attributions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--confidence-threshold", type=float, required=True)
    parser.add_argument("--include-overlap-excluded", action="store_true")
    parser.add_argument("--protocol-id", default="phase10_forestbelongings_confusion_v1")
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.wandb_group is None:
        args.wandb_group = "phase10_forestbelongings_confusion"
    if args.wandb_run_name is None:
        args.wandb_run_name = f"phase10_{args.model_name.lower().replace(' ', '_')}"
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def xywh_to_xyxy(box: list[float]) -> list[float]:
    if len(box) != 4:
        raise ValueError("COCO bbox must contain x,y,w,h")
    x, y, width, height = (float(value) for value in box)
    return [x, y, x + width, y + height]


def main() -> None:
    args = parse_args()
    if args.wandb_mode != "online":
        raise RuntimeError("Phase 10 actual evaluations require online W&B tracking")
    if not 0.0 <= args.confidence_threshold <= 1.0:
        raise ValueError("confidence threshold must be in [0, 1]")
    manifest_sha = sha256(args.manifest)
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "protocol": args.protocol_id,
            "dataset_revision": "380f4c82be633135bd73dcc477efa928d5738842",
            "manifest_sha256": manifest_sha,
            "model_name": args.model_name,
            "checkpoint_sha256": args.checkpoint_sha256,
            "confidence_threshold": args.confidence_threshold,
            "class_mapping": sorted(BELONGING_CATEGORIES),
            "person_iou": 0.5,
            "belonging_candidate_iou": 0.3,
            "ignore_iou": 0.5,
            "confirmed_fp_requires_manual_review": True,
        },
        job_type="evaluation",
    )
    try:
        manifest = [json.loads(line) for line in args.manifest.read_text().splitlines() if line]
        if not args.include_overlap_excluded:
            manifest = [item for item in manifest if item["primary_evaluation_eligible"]]
        image_ids = {int(item["image_id"]) for item in manifest}
        annotations = load_coco(args.annotations)
        categories = {int(item["id"]): item["name"] for item in annotations["categories"]}
        people: defaultdict[int, list[list[float]]] = defaultdict(list)
        belongings: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
        ignores: defaultdict[int, list[list[float]]] = defaultdict(list)
        belonging_object_counts: defaultdict[str, int] = defaultdict(int)
        for item in annotations["annotations"]:
            image_id = int(item["image_id"])
            if image_id not in image_ids:
                continue
            box = xywh_to_xyxy(item["bbox"])
            if int(item.get("iscrowd", 0)):
                ignores[image_id].append(box)
            elif categories[int(item["category_id"])] == "person":
                people[image_id].append(box)
            else:
                category = categories[int(item["category_id"])]
                belongings[image_id].append(
                    {"box": box, "category": category, "annotation_id": int(item["id"])}
                )
                belonging_object_counts[category] += 1
        prediction_payload = json.loads(args.predictions.read_text())
        predictions: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
        for item in prediction_payload:
            image_id = int(item["image_id"])
            score = float(item["score"])
            if image_id in image_ids and score >= args.confidence_threshold:
                predictions[image_id].append(
                    {"box": xywh_to_xyxy(item["bbox"]), "score": score}
                )
        rows: list[dict[str, Any]] = []
        for image_id in sorted(image_ids):
            attributed = attribute_person_predictions(
                predictions[image_id], people[image_id], belongings[image_id], ignores[image_id]
            )
            rows.extend({"image_id": image_id, **item} for item in attributed)
        summary = summarize_attributions(
            rows,
            images=len(image_ids),
            person_ground_truth=sum(len(value) for value in people.values()),
            belonging_object_counts=belonging_object_counts,
        )
        summary.update(
            {
                "model_name": args.model_name,
                "checkpoint_sha256": args.checkpoint_sha256,
                "confidence_threshold": args.confidence_threshold,
                "manifest_sha256": manifest_sha,
                "annotation_sha256": sha256(args.annotations),
                "overlap_excluded_groups_included": args.include_overlap_excluded,
                "wandb_url": getattr(tracker._run, "url", None),
            }
        )
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if rows:
            fieldnames = sorted({key for row in rows for key in row})
            with (args.output_dir / "attributions.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        tracker.log({"evaluation": summary})
        tracker.update_summary(summary)
        print(json.dumps(summary, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
