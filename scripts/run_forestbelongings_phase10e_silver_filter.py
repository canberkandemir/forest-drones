#!/usr/bin/env python3
"""Train and evaluate geometry-only Phase 10E silver-label candidate filters."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from forestpersons.evaluation import (  # noqa: E402
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_custom_metrics,
)
from forestpersons.experiment_tracking import (  # noqa: E402
    ExperimentTracker,
    WandbConfig,
)
from forestpersons.forestbelongings import (  # noqa: E402
    attribute_person_predictions,
    box_iou,
    load_coco,
    summarize_attributions,
)
from forestpersons.forestbelongings_hard_negative import select_retention_threshold  # noqa: E402
from forestpersons.forestbelongings_review import load_review_cases  # noqa: E402
from forestpersons.forestbelongings_silver import (  # noqa: E402
    LogisticFilter,
    MLPFilter,
    SILVER_FEATURE_NAMES,
    Standardizer,
    count_model_parameters,
    fit_binary_filter,
    geometry_features,
    matched_person_candidates,
    person_probabilities,
    silver_belonging_negatives,
    xywh_to_xyxy,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line]
    payload = load_json(path)
    return list(payload["images"] if isinstance(payload, dict) else payload)


def grouped_predictions(path: Path) -> defaultdict[int, list[dict[str, Any]]]:
    grouped: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in load_json(path):
        grouped[int(row["image_id"])].append({
            "box_xyxy": xywh_to_xyxy(row["bbox"]), "score": float(row["score"])
        })
    return grouped


def image_and_annotation_maps(coco: dict[str, Any]) -> tuple[dict[int, dict], defaultdict[int, list]]:
    images = {int(row["id"]): row for row in coco["images"]}
    annotations: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in coco["annotations"]:
        annotations[int(row["image_id"])].append(row)
    return images, annotations


def forestpersons_gt(annotation: dict[str, Any], image_id: int) -> EvaluationGroundTruth:
    attributes = annotation.get("attributes", {})
    return EvaluationGroundTruth(
        image_id=image_id,
        annotation_id=int(annotation["id"]),
        box=xywh_to_xyxy(annotation["bbox"]),
        visibility_level=int(attributes["visibility_level"]),
        pose=str(attributes.get("pose", "unknown")),
    )


def build_positive_rows(
    annotations_path: Path, manifest_path: Path, predictions_path: Path,
) -> list[dict[str, Any]]:
    coco = load_json(annotations_path)
    images, annotations = image_and_annotation_maps(coco)
    records = {int(row["image_id"]): row for row in load_manifest(manifest_path)}
    predictions = grouped_predictions(predictions_path)
    rows = []
    for image_id, record in records.items():
        people = [xywh_to_xyxy(row["bbox"]) for row in annotations[image_id]]
        matched = matched_person_candidates(predictions[image_id], people)
        for candidate in matched:
            rows.append({
                **candidate, "label": 1, "image_id": image_id,
                "sample_key": f"forestpersons:{image_id}",
                "width": int(record.get("width", images[image_id]["width"])),
                "height": int(record.get("height", images[image_id]["height"])),
                "label_provenance": "ForestPersons person GT one-to-one IoU>=0.50",
            })
    return rows


def build_negative_rows(
    annotations_path: Path, manifest_path: Path, predictions_path: Path,
) -> list[dict[str, Any]]:
    coco = load_coco(annotations_path)
    images, annotations = image_and_annotation_maps(coco)
    categories = {int(row["id"]): str(row["name"]) for row in coco["categories"]}
    records = {int(row["image_id"]): row for row in load_manifest(manifest_path)}
    predictions = grouped_predictions(predictions_path)
    rows = []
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
                    "box_xyxy": box, "annotation_id": int(annotation["id"]),
                    "category": category,
                })
        selected = silver_belonging_negatives(
            predictions[image_id], person_boxes=people, belonging_rows=belongings,
            ignore_boxes=ignores,
        )
        for candidate in selected:
            rows.append({
                **candidate, "label": 0, "image_id": image_id,
                "sample_key": f"forestbelongings:train:{image_id}",
                "width": int(record.get("width", images[image_id]["width"])),
                "height": int(record.get("height", images[image_id]["height"])),
                "label_provenance": "silver/noisy belonging proxy",
            })
    return rows


def row_features(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.stack([
        geometry_features(row["box_xyxy"], image_width=row["width"], image_height=row["height"])
        for row in rows
    ])


def prediction_probability(
    row: MappingLike, standardizer: Standardizer, model: torch.nn.Module,
) -> float:
    values = geometry_features(
        row["box_xyxy"], image_width=int(row["width"]), image_height=int(row["height"])
    )[None]
    return float(person_probabilities(model, standardizer.transform(values))[0])


MappingLike = dict[str, Any]


def filter_predictions(
    predictions_path: Path,
    manifest_path: Path,
    annotations_path: Path,
    standardizer: Standardizer,
    model: torch.nn.Module,
    threshold: float,
) -> tuple[list[EvaluationPrediction], list[EvaluationPrediction], list[EvaluationGroundTruth], list[int]]:
    coco = load_json(annotations_path)
    images, annotations = image_and_annotation_maps(coco)
    records = {int(row["image_id"]): row for row in load_manifest(manifest_path)}
    image_ids = sorted(records)
    baseline, filtered = [], []
    for row in load_json(predictions_path):
        image_id = int(row["image_id"])
        if image_id not in records:
            continue
        prediction = EvaluationPrediction(
            image_id=image_id, box=xywh_to_xyxy(row["bbox"]), confidence=float(row["score"])
        )
        baseline.append(prediction)
        image = records[image_id]
        candidate = {
            "box_xyxy": prediction.box,
            "width": int(image.get("width", images[image_id]["width"])),
            "height": int(image.get("height", images[image_id]["height"])),
        }
        if prediction_probability(candidate, standardizer, model) >= threshold:
            filtered.append(prediction)
    ground_truth = [
        forestpersons_gt(annotation, image_id)
        for image_id in image_ids for annotation in annotations[image_id]
    ]
    return baseline, filtered, ground_truth, image_ids


def detection_metrics(
    ground_truth: list[EvaluationGroundTruth], predictions: list[EvaluationPrediction],
    image_ids: list[int], *, confidence_threshold: float,
) -> dict[str, Any]:
    gt_by: defaultdict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    pred_by: defaultdict[int, list[EvaluationPrediction]] = defaultdict(list)
    for row in ground_truth:
        gt_by[int(row.image_id)].append(row)
    for row in predictions:
        pred_by[int(row.image_id)].append(row)
    coco = evaluate_coco_style(ground_truth, predictions, image_ids)
    operating = evaluate_custom_metrics(
        gt_by, pred_by, image_ids, confidence_threshold=confidence_threshold, iou_threshold=0.5
    )
    return {
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"],
        "confidence_threshold": confidence_threshold,
        "recall": operating["overall"]["recall"],
        "precision": operating["overall"]["precision"],
        "false_negatives": operating["overall"]["false_negatives"],
        "false_positives": operating["overall"]["false_positives"],
        "FP_per_image": operating["false_positives_per_image"],
        "R20": operating["by_visibility"].get("20", {}).get("recall"),
        "R40": operating["by_visibility"].get("40", {}).get("recall"),
        "candidates": len(predictions),
    }


def forestbelongings_metrics(
    annotations_path: Path, manifest_path: Path, predictions_path: Path,
    standardizer: Standardizer, model: torch.nn.Module, retention_threshold: float,
    *, detector_threshold: float,
) -> dict[str, Any]:
    coco = load_coco(annotations_path)
    images, annotations = image_and_annotation_maps(coco)
    categories = {int(row["id"]): str(row["name"]) for row in coco["categories"]}
    records = {
        int(row["image_id"]): row for row in load_manifest(manifest_path)
        if bool(row.get("primary_evaluation_eligible", True))
    }
    predictions = grouped_predictions(predictions_path)
    summaries = {}
    for name, use_filter in (("baseline", False), ("filtered", True)):
        attributed = []
        object_counts: Counter[str] = Counter()
        person_gt = 0
        for image_id, record in records.items():
            people, belongings, ignores = [], [], []
            for annotation in annotations[image_id]:
                box = xywh_to_xyxy(annotation["bbox"])
                category = categories[int(annotation["category_id"])]
                if int(annotation.get("iscrowd", 0)):
                    ignores.append(box)
                elif category == "person":
                    people.append(box); person_gt += 1
                else:
                    belongings.append({
                        "box": box, "annotation_id": int(annotation["id"]),
                        "category": category,
                    }); object_counts[category] += 1
            selected = []
            for candidate in predictions[image_id]:
                if candidate["score"] < detector_threshold:
                    continue
                if use_filter:
                    row = {
                        "box_xyxy": candidate["box_xyxy"],
                        "width": int(record.get("width", images[image_id]["width"])),
                        "height": int(record.get("height", images[image_id]["height"])),
                    }
                    if prediction_probability(row, standardizer, model) < retention_threshold:
                        continue
                selected.append({"box": candidate["box_xyxy"], "score": candidate["score"]})
            attributed.extend(attribute_person_predictions(selected, people, belongings, ignores))
        summaries[name] = summarize_attributions(
            attributed, images=len(records), person_ground_truth=person_gt,
            belonging_object_counts=object_counts,
        )
    before = summaries["baseline"]["outcomes"].get("belonging_overlap_requires_review", 0)
    after = summaries["filtered"]["outcomes"].get("belonging_overlap_requires_review", 0)
    return {
        **summaries,
        "belonging_overlap_suppressed": before - after,
        "belonging_overlap_suppression_fraction": (before - after) / before if before else None,
    }


def reviewed_case_metrics(
    cases_path: Path, reviews_path: Path, standardizer: Standardizer,
    model: torch.nn.Module, threshold: float,
) -> dict[str, Any]:
    cases = load_review_cases(cases_path)
    reviews = load_json(reviews_path)["reviews"]
    rows = []
    for case in cases:
        if case["detection_id"] not in reviews:
            continue
        rows.append({
            "model_id": case["model_id"],
            "retained": prediction_probability(
                {"box_xyxy": case["box_xyxy"], "width": 1920, "height": 1080},
                standardizer, model,
            ) >= threshold,
        })
    by_model = {}
    for model_id in sorted({row["model_id"] for row in rows}):
        selected = [row for row in rows if row["model_id"] == model_id]
        retained = sum(row["retained"] for row in selected)
        by_model[model_id] = {
            "reviewed": len(selected), "suppressed": len(selected) - retained,
            "retained": retained,
        }
    retained = sum(row["retained"] for row in rows)
    return {"reviewed": len(rows), "suppressed": len(rows) - retained,
            "retained": retained, "by_model": by_model}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    config = load_json(args.config)
    paths = {key: Path(os.path.expandvars(value)) for key, value in config["paths"].items()}
    unresolved = [str(path) for path in paths.values() if "$" in str(path)]
    if unresolved:
        raise ValueError("set LOGXY_ARTIFACT_ROOT before running Phase 10E")
    args.output_dir.mkdir(parents=True)

    train_positive = build_positive_rows(
        paths["forestpersons_train_annotations"], paths["forestpersons_train_manifest"],
        paths["forestpersons_train_predictions"],
    )
    calibration_positive = build_positive_rows(
        paths["forestpersons_val_annotations"], paths["forestpersons_calibration_manifest"],
        paths["forestpersons_calibration_predictions"],
    )
    train_negative = build_negative_rows(
        paths["forestbelongings_annotations"], paths["forestbelongings_training_manifest"],
        paths["forestbelongings_development_predictions"],
    )
    calibration_negative = build_negative_rows(
        paths["forestbelongings_annotations"], paths["forestbelongings_calibration_manifest"],
        paths["forestbelongings_development_predictions"],
    )
    training_rows = train_positive + train_negative
    calibration_rows = calibration_positive + calibration_negative
    standardizer = Standardizer.fit(row_features(training_rows))
    x_train = standardizer.transform(row_features(training_rows))
    y_train = [int(row["label"]) for row in training_rows]
    x_calibration = standardizer.transform(row_features(calibration_rows))
    y_calibration = [int(row["label"]) for row in calibration_rows]

    shared = {
        "protocol": config["protocol_id"],
        "feature_names": SILVER_FEATURE_NAMES,
        "score_excluded_due_checkpoint_mismatch": True,
        "training_positive": len(train_positive),
        "training_silver_negative": len(train_negative),
        "calibration_positive": len(calibration_positive),
        "calibration_silver_negative": len(calibration_negative),
        "protected_phase10c_labels_used_for_development": False,
        "uploads_media_or_artifacts": False,
    }
    results: dict[str, Any] = {"protocol": config["protocol_id"], "data": shared, "models": {}}
    for model_name in ("logistic", "mlp"):
        torch.manual_seed(int(config["seed"]))
        model = LogisticFilter(len(SILVER_FEATURE_NAMES)) if model_name == "logistic" else MLPFilter(len(SILVER_FEATURE_NAMES))
        settings = config["models"][model_name]
        tracker = ExperimentTracker.start(
            WandbConfig(
                mode="online", project="logxy", group="phase10e_silver_hard_negative_filtering",
                run_name=f"phase10e_{model_name}_silver_filter",
            ),
            config={**shared, "model": model_name, **settings, "seed": config["seed"]},
            job_type="training-evaluation",
        )
        started = time.perf_counter()
        try:
            losses = fit_binary_filter(
                model, x_train, y_train, epochs=int(settings["epochs"]),
                learning_rate=float(settings["learning_rate"]),
                weight_decay=float(settings["weight_decay"]), seed=int(config["seed"]),
            )
            probabilities = person_probabilities(model, x_calibration)
            selection = select_retention_threshold(
                y_calibration, probabilities,
                minimum_person_recall=float(config["minimum_calibration_person_recall"]),
            )
            threshold = float(selection["threshold"])
            baseline_predictions, filtered_predictions, gt, image_ids = filter_predictions(
                paths["forestpersons_evaluation_predictions"],
                paths["forestpersons_evaluation_manifest"],
                paths["forestpersons_val_annotations"], standardizer, model, threshold,
            )
            baseline_metrics = detection_metrics(
                gt, baseline_predictions, image_ids,
                confidence_threshold=float(config["detector_confidence_threshold"]),
            )
            filtered_metrics = detection_metrics(
                gt, filtered_predictions, image_ids,
                confidence_threshold=float(config["detector_confidence_threshold"]),
            )
            development_fb = forestbelongings_metrics(
                paths["forestbelongings_annotations"],
                paths["forestbelongings_development_evaluation_manifest"],
                paths["forestbelongings_development_predictions"], standardizer, model,
                threshold, detector_threshold=float(config["detector_confidence_threshold"]),
            )
            # Only now, after model and threshold are frozen, access protected artifacts.
            protected_fb = forestbelongings_metrics(
                paths["forestbelongings_protected_annotations"],
                paths["forestbelongings_protected_manifest"],
                paths["forestbelongings_protected_predictions"], standardizer, model,
                threshold, detector_threshold=float(config["detector_confidence_threshold"]),
            )
            reviewed = reviewed_case_metrics(
                paths["phase10c_cases"], paths["phase10c_reviews"], standardizer, model, threshold
            )
            runtime = time.perf_counter() - started
            model_result = {
                "parameters": count_model_parameters(model),
                "training_loss_initial": losses[0], "training_loss_final": losses[-1],
                "retention_threshold": threshold,
                "calibration": selection,
                "forestpersons_scene216": {
                    "baseline": baseline_metrics, "filtered": filtered_metrics,
                },
                "forestbelongings_development_evaluation": development_fb,
                "forestbelongings_protected_1179": protected_fb,
                "phase10c_reviewed_60": reviewed,
                "runtime_seconds": runtime,
                "wandb_url": getattr(tracker._run, "url", None),
            }
            results["models"][model_name] = model_result
            tracker.log({
                "train/loss_initial": losses[0], "train/loss_final": losses[-1],
                "calibration/threshold": threshold,
                "calibration/person_recall": selection["person_recall"],
                "calibration/silver_negative_suppression": selection["negative_suppression"],
                "forestpersons/baseline": baseline_metrics,
                "forestpersons/filtered": filtered_metrics,
                "protected_forestbelongings/belonging_suppression_fraction": protected_fb["belonging_overlap_suppression_fraction"],
                "protected_forestbelongings/person_recall": protected_fb["filtered"]["person_recall"],
                "reviewed60/suppressed": reviewed["suppressed"],
                "runtime_seconds": runtime,
            })
            tracker.update_summary({
                "retention_threshold": threshold,
                "forestpersons_AP": filtered_metrics["AP"],
                "forestpersons_AP75": filtered_metrics["AP75"],
                "forestpersons_recall": filtered_metrics["recall"],
                "forestpersons_R20": filtered_metrics["R20"],
                "forestpersons_R40": filtered_metrics["R40"],
                "forestpersons_FP_per_image": filtered_metrics["FP_per_image"],
                "protected_belonging_suppression_fraction": protected_fb["belonging_overlap_suppression_fraction"],
            })
            torch.save({
                "model": model_name, "state_dict": model.state_dict(),
                "standardizer_mean": standardizer.mean,
                "standardizer_scale": standardizer.scale,
                "retention_threshold": threshold, "feature_names": SILVER_FEATURE_NAMES,
                "config": config,
            }, args.output_dir / f"{model_name}_filter.pt")
        finally:
            tracker.finish()
    (args.output_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
