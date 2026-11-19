#!/usr/bin/env python3
"""Consolidate Phase 11 robustness from immutable saved evaluations."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

from forestpersons.experiment_tracking import ExperimentTracker, WandbConfig
from forestpersons.robustness import aggregate_binary_recall, annotation_metadata


def expanded_path(value: str) -> Path:
    return Path(os.path.expandvars(value)).expanduser()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_rgb_rows(per_gt_path: Path, annotations_path: Path) -> list[dict[str, Any]]:
    coco = load_json(annotations_path)
    images = {int(row["id"]): row for row in coco["images"]}
    categories = {int(row["id"]): str(row["name"]) for row in coco["categories"]}
    annotations = {int(row["id"]): row for row in coco["annotations"]}
    rows: list[dict[str, Any]] = []
    with per_gt_path.open(newline="", encoding="utf-8") as handle:
        for saved in csv.DictReader(handle):
            annotation = annotations[int(saved["annotation_id"])]
            image = images[int(saved["image_id"])]
            metadata = annotation_metadata(
                annotation, image, categories[int(annotation["category_id"])]
            )
            rows.append({
                **metadata,
                "image_id": int(saved["image_id"]),
                "annotation_id": int(saved["annotation_id"]),
                "yolo11s": saved["yolo11s_detected"] == "True",
                "frozen_mvr": saved["frozen_mvr_detected"] == "True",
                "lora_mvr": saved["lora_mvr_detected"] == "True",
            })
    return rows


def counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for row in rows:
        value = row.get(key)
        if value is None or str(value).strip() == "":
            continue
        label = str(value)
        result[label] = result.get(label, 0) + 1
    return dict(sorted(result.items()))


def model_overall(rgb_summary: dict[str, Any]) -> dict[str, Any]:
    output = {}
    for name, item in rgb_summary["models"].items():
        operating = item["operating_point"]
        output[name] = {
            key: item[key] for key in ("AP", "AP50", "AP75", "AR100")
        }
        output[name].update({
            "threshold": operating["confidence_threshold"],
            "recall": operating["overall"]["recall"],
            "precision": operating["overall"]["precision"],
            "FP_per_image": operating["false_positives_per_image"],
        })
    return output


def thermal_model(summary: dict[str, Any]) -> dict[str, Any]:
    result = summary["results"]["test"]
    operating = result["locked_operating_point"]
    return {
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "threshold": summary["threshold_from_calibration100"],
        **{key: result[key] for key in ("AP", "AP50", "AP75", "AR100")},
        "recall": operating["overall"]["recall"],
        "precision": operating["overall"]["precision"],
        "FP_per_image": operating["false_positives_per_image"],
        "by_visibility": operating["by_visibility"],
        "by_pose": result["recall_by_pose"],
        "per_sequence": result["per_sequence"],
    }


def write_recall_csv(path: Path, result: dict[str, Any]) -> None:
    rows = []
    for attribute, groups in result.items():
        for group, item in groups.items():
            for model, metrics in item["models"].items():
                rows.append({
                    "attribute": attribute,
                    "group": group,
                    "model": model,
                    "ground_truth": item["ground_truth"],
                    **metrics,
                })
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    config = load_json(args.config)
    paths = {key: expanded_path(value) for key, value in config["paths"].items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Phase 11 input(s): {missing}")

    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="online",
            project=config["wandb"]["project"],
            entity=config["wandb"].get("entity"),
            run_name=config["wandb"]["run_name"],
            group=config["wandb"]["group"],
            tags=tuple(config["wandb"].get("tags", [])),
        ),
        config={
            "phase": 11,
            "protocol_id": config["protocol_id"],
            "saved_predictions_only": True,
            "training": False,
            "threshold_tuning": False,
            "uploads_media_or_artifacts": False,
        },
        job_type="analysis",
    )
    try:
        args.output_dir.mkdir(parents=True)
        rgb_summary = load_json(paths["rgb_summary"])
        rgb_rows = load_rgb_rows(paths["rgb_per_gt"], paths["rgb_annotations"])
        model_keys = ("yolo11s", "frozen_mvr", "lora_mvr")
        rgb_subgroups = {
            attribute: aggregate_binary_recall(rgb_rows, attribute, model_keys)
            for attribute in ("visibility", "pose", "season", "weather", "place", "camera", "sequence")
        }
        thermal_annotations = load_json(paths["thermal_annotations"])
        thermal_images = thermal_annotations["images"]
        thermal_metadata = {
            "images": len(thermal_images),
            "ground_truth": len(thermal_annotations["annotations"]),
            "pose_counts": counts(thermal_annotations["annotations"], "pose"),
            "visibility_counts": counts(thermal_annotations["annotations"], "visibility_level"),
            "season_image_counts": counts(
                [{"season": (row.get("metadata") or {}).get("season")} for row in thermal_images],
                "season",
            ),
            "weather_values": counts(
                [{"weather": (row.get("metadata") or {}).get("weather")} for row in thermal_images],
                "weather",
            ),
            "sequence_image_counts": counts(
                [{"sequence": row.get("sequence_id")} for row in thermal_images], "sequence"
            ),
        }
        result = {
            "protocol": {
                "id": config["protocol_id"],
                "analysis": "saved predictions/evaluation summaries only",
                "matching": "one-to-one IoU=0.50 for operating recall",
                "thresholds": "preserved calibration-selected historical thresholds",
                "rgb_split": "holdout1200 image-disjoint but not scene-disjoint; previously examined",
                "thermal_split": "test1376 sequence-disjoint from train/cal/val but previously exposed",
                "subgroup_ap_policy": "not reported; pose/visibility can coexist within images",
            },
            "metadata": {
                "rgb": {
                    "images": rgb_summary["protocol"]["images"],
                    "ground_truth": len(rgb_rows),
                    **{f"{key}_counts": counts(rgb_rows, key) for key in (
                        "visibility", "pose", "season", "weather", "place", "camera", "sequence"
                    )},
                    "walking_available": False,
                },
                "thermal": {
                    **thermal_metadata,
                    "sitting_available": False,
                    "walking_available": False,
                    "season_analysis_supported": len(thermal_metadata["season_image_counts"]) > 1,
                    "camera_analysis_supported": False,
                },
            },
            "rgb": {
                "overall": model_overall(rgb_summary),
                "subgroup_recall": rgb_subgroups,
            },
            "thermal": {
                "frozen_mvr": thermal_model(load_json(paths["thermal_frozen_summary"])),
                "lora_mvr": thermal_model(load_json(paths["thermal_lora_summary"])),
                "yolo11s": {
                    "status": "unavailable_on_matching_locked_test",
                    "reason": "no saved YOLO11s predictions/evaluation for test sequences 055/076/084",
                },
            },
            "wandb_url": getattr(tracker._run, "url", None),
        }
        (args.output_dir / "summary.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        write_recall_csv(args.output_dir / "rgb_subgroup_recall.csv", rgb_subgroups)
        tracker.log({
            "rgb": result["rgb"]["overall"],
            "thermal": {
                name: {key: value for key, value in result["thermal"][name].items()
                       if isinstance(value, (int, float))}
                for name in ("frozen_mvr", "lora_mvr")
            },
        })
        tracker.update_summary({
            "rgb_images": result["metadata"]["rgb"]["images"],
            "rgb_ground_truth": result["metadata"]["rgb"]["ground_truth"],
            "thermal_images": result["metadata"]["thermal"]["images"],
            "thermal_ground_truth": result["metadata"]["thermal"]["ground_truth"],
        })
        print(json.dumps({
            "output": str(args.output_dir),
            "wandb_url": result["wandb_url"],
            "rgb_models": result["rgb"]["overall"],
        }, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
