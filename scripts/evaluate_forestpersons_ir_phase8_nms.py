#!/usr/bin/env python3
"""Evaluate fixed thermal hard/Soft-NMS methods using preserved raw candidates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.mvr_postprocessing import (
    PostprocessConfig,
    candidate_scores,
    postprocess_all_grid_candidate_scores,
)
from forestpersons.thermal_confidence import (
    RawCandidateStore,
    assert_split_isolation,
    baseline_scores,
    pairwise_iou_numpy,
    split_calibration_images,
)
from forestpersons.thermal_generalization import evaluate_per_sequence, macro_operating_summary
from forestpersons.thermal_nms import (
    covered_annotation_ids,
    oracle_hard_nms_indices,
    trace_ground_truth_lifecycle,
)
from scripts.evaluate_forestpersons_ir_confidence_calibration import (
    load_canonical_predictions,
    load_split,
    operating_diagnostics,
)
from scripts.evaluate_forestpersons_ir_zero_shot import THRESHOLDS


FORBIDDEN_SEQUENCES = {"055", "076", "084"}
METHODS = {
    "hard_nms_050": PostprocessConfig("hard_nms_050", nms_kind="hard", nms_iou=0.50),
    "hard_nms_040": PostprocessConfig("hard_nms_040", nms_kind="hard", nms_iou=0.40),
    "hard_nms_060": PostprocessConfig("hard_nms_060", nms_kind="hard", nms_iou=0.60),
    "linear_soft_nms_050": PostprocessConfig(
        "linear_soft_nms_050", nms_kind="linear_soft", nms_iou=0.50,
    ),
    "gaussian_soft_nms_sigma050": PostprocessConfig(
        "gaussian_soft_nms_sigma050", nms_kind="gaussian_soft", soft_sigma=0.50,
    ),
    "local_consensus_hard_nms_050": PostprocessConfig(
        "local_consensus_hard_nms_050", score_formula="local_consensus",
        nms_kind="hard", nms_iou=0.50,
    ),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sequence_name(file_name: str) -> str:
    return Path(file_name).parts[0].split("_", 1)[0]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_predictions(
    store: RawCandidateStore,
    image_ids: list[int],
    config: PostprocessConfig,
) -> tuple[dict[int, list[EvaluationPrediction]], dict[int, dict[str, Any]], dict[str, Any]]:
    predictions: dict[int, list[EvaluationPrediction]] = {}
    stages: dict[int, dict[str, Any]] = {}
    floor_count = topk_count = retained_count = 0
    timings: list[float] = []
    for image_id in image_ids:
        candidate = store.image(image_id)
        if "valid_mask" not in candidate or "nms_boxes" not in candidate:
            raise ValueError("Phase 8 requires an all-grid raw export with valid_mask and nms_boxes")
        started = time.perf_counter()
        if config.score_formula == "local_consensus":
            scores_t = candidate_scores(
                torch.from_numpy(candidate["boxes"]),
                torch.from_numpy(candidate["class_scores"]),
                torch.from_numpy(candidate["centerness_scores"]),
                "local_consensus",
            )
            scores = scores_t.numpy()
        else:
            scores = baseline_scores(candidate["class_scores"], candidate["centerness_scores"])
        output = postprocess_all_grid_candidate_scores(
            candidate["boxes"], scores, candidate["valid_mask"], config,
            selection_boxes_array=candidate["nms_boxes"],
        )
        timings.append(time.perf_counter() - started)
        predictions[image_id] = [
            EvaluationPrediction(image_id, box.tolist(), float(score))
            for box, score in zip(output["boxes"], output["scores"])
        ]
        stages[image_id] = {
            "scores": np.asarray(scores, dtype=np.float32),
            "topk_indices": np.asarray(output["topk_indices"], dtype=np.int64),
            "retained_indices": np.asarray(output["indices"], dtype=np.int64),
        }
        floor_count += int(output["floor_count"])
        topk_count += int(output["topk_count"])
        retained_count += int(output["nms_count"])
    return predictions, stages, {
        "candidate_floor_count": floor_count,
        "topk_count": topk_count,
        "retained_count": retained_count,
        "retention_rate": retained_count / max(topk_count, 1),
        "postprocessing_median_ms": statistics.median(timings) * 1000.0,
        "postprocessing_p95_ms": float(np.quantile(timings, 0.95)) * 1000.0,
    }


def verify_baseline_reproduction(
    raw_predictions: dict[int, list[EvaluationPrediction]],
    canonical: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
) -> dict[str, Any]:
    count_mismatches = 0
    order_mismatches = 0
    max_box_delta = 0.0
    max_score_delta = 0.0
    for image_id in image_ids:
        raw_rows = raw_predictions.get(image_id, [])
        canonical_rows = canonical.get(image_id, [])
        if len(raw_rows) != len(canonical_rows):
            count_mismatches += 1
            continue
        for raw, expected in zip(raw_rows, canonical_rows):
            box_delta = float(np.max(np.abs(np.asarray(raw.box) - np.asarray(expected.box))))
            score_delta = abs(float(raw.confidence) - float(expected.confidence))
            max_box_delta = max(max_box_delta, box_delta)
            max_score_delta = max(max_score_delta, score_delta)
            if box_delta > 1e-5 or score_delta > 1e-6:
                order_mismatches += 1
    result = {
        "images": len(image_ids),
        "count_mismatch_images": count_mismatches,
        "ordered_prediction_mismatches": order_mismatches,
        "max_box_coordinate_delta": max_box_delta,
        "max_score_delta": max_score_delta,
        "exact_with_tolerance": count_mismatches == 0 and order_mismatches == 0,
    }
    if not result["exact_with_tolerance"]:
        raise RuntimeError(f"Raw baseline does not reproduce canonical predictions: {result}")
    return result


def select_threshold(
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    image_ids: list[int],
) -> tuple[float, dict[str, Any]]:
    sweep = evaluate_confidence_sweep(
        ground_truth, predictions, image_ids, THRESHOLDS, 0.50, (0.425,),
    )
    selected = sweep["matched_false_positive_budgets"]["0.425"]
    if selected is None:
        raise RuntimeError("No threshold satisfies tune50 FP/image <=0.425")
    return float(selected["confidence_threshold"]), selected


def coverage_sets(
    store: RawCandidateStore,
    image_ids: list[int],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    stages: dict[int, dict[str, Any]],
) -> dict[str, set[int]]:
    output = {"raw50": set(), "raw75": set(), "top50": set(), "top75": set(),
              "post50": set(), "post75": set()}
    for image_id in image_ids:
        candidate = store.image(image_id)
        gt = [
            {"annotation_id": row.annotation_id, "box": row.box}
            for row in ground_truth[image_id]
        ]
        top = stages[image_id]["topk_indices"]
        retained = stages[image_id]["retained_indices"]
        for label, boxes in (
            ("raw", candidate["boxes"]),
            ("top", candidate["boxes"][top]),
            ("post", candidate["boxes"][retained]),
        ):
            output[f"{label}50"].update(covered_annotation_ids(boxes, gt, 0.50))
            output[f"{label}75"].update(covered_annotation_ids(boxes, gt, 0.75))
    return output


def oracle_coverage(
    store: RawCandidateStore,
    image_ids: list[int],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    baseline_stages: dict[int, dict[str, Any]],
) -> dict[str, int]:
    covered50: set[int] = set()
    covered75: set[int] = set()
    for image_id in image_ids:
        candidate = store.image(image_id)
        gt_rows = ground_truth[image_id]
        gt_boxes = np.asarray([row.box for row in gt_rows], dtype=np.float64)
        retained = oracle_hard_nms_indices(
            candidate["boxes"], baseline_stages[image_id]["scores"], gt_boxes,
            baseline_stages[image_id]["topk_indices"], 0.50,
            selection_boxes=candidate["nms_boxes"],
        )
        gt = [{"annotation_id": row.annotation_id, "box": row.box} for row in gt_rows]
        covered50.update(covered_annotation_ids(candidate["boxes"][retained], gt, 0.50))
        covered75.update(covered_annotation_ids(candidate["boxes"][retained], gt, 0.75))
    return {"post_nms_iou50": len(covered50), "post_nms_iou75": len(covered75)}


def nms_loss_audit(
    store: RawCandidateStore,
    image_ids: list[int],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    stages: dict[int, dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for image_id in image_ids:
        candidate = store.image(image_id)
        gt = [
            {"annotation_id": row.annotation_id, "visibility": row.visibility_level, "box": row.box}
            for row in ground_truth[image_id]
        ]
        traced = trace_ground_truth_lifecycle(
            candidate["boxes"], stages[image_id]["scores"],
            stages[image_id]["topk_indices"], stages[image_id]["retained_indices"], gt,
            nms_iou=0.50, operating_threshold=threshold,
            selection_boxes=candidate["nms_boxes"],
        )
        for row in traced:
            row["image_id"] = image_id
        rows.extend(traced)
    stage_counts = Counter(row["stage"] for row in rows)
    relation_counts = Counter(
        row["localization_relation"] for row in rows if row["localization_relation"]
    )
    by_visibility: dict[str, Counter[str]] = defaultdict(Counter)
    by_size: dict[str, Counter[str]] = defaultdict(Counter)
    score_deltas = []
    localization_deltas = []
    mutual_ious = []
    for row in rows:
        by_visibility[str(row["visibility"])][row["stage"]] += 1
        by_size[row["size"]][row["stage"]] += 1
        if row["stage"] == "hard_nms" and row["suppressor_score"] is not None:
            score_deltas.append(row["suppressor_score"] - row["best_raw_score"])
            localization_deltas.append(row["best_raw_iou"] - row["suppressor_gt_iou"])
            mutual_ious.append(row["mutual_iou"])
    summarize = lambda values: {
        "count": len(values),
        "median": float(np.median(values)) if values else None,
        "q25": float(np.quantile(values, 0.25)) if values else None,
        "q75": float(np.quantile(values, 0.75)) if values else None,
    }
    return {
        "ground_truth": len(rows),
        "stage_counts": dict(stage_counts),
        "nms_localization_relation": dict(relation_counts),
        "by_visibility": {key: dict(value) for key, value in sorted(by_visibility.items())},
        "by_size": {key: dict(value) for key, value in sorted(by_size.items())},
        "suppressor_minus_suppressed_score": summarize(score_deltas),
        "suppressed_minus_suppressor_gt_iou": summarize(localization_deltas),
        "mutual_box_iou": summarize(mutual_ious),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261117)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if set(protocol["data"]["forbidden_sequences"]) != FORBIDDEN_SEQUENCES:
        raise ValueError("Phase 8 forbidden-sequence guard differs from frozen protocol")
    calibration_images, calibration_gt, _ = load_split(args.dataset_root, "calibration")
    val_images, val_gt, _ = load_split(args.dataset_root, "val")
    observed_sequences = {
        sequence_name(str(row["file_name"])) for row in calibration_images + val_images
    }
    if observed_sequences & FORBIDDEN_SEQUENCES:
        raise ValueError(f"Forbidden locked-test sequence requested: {sorted(observed_sequences & FORBIDDEN_SEQUENCES)}")
    fit_ids, tune_ids = split_calibration_images(calibration_images)
    val_ids = [int(row["id"]) for row in val_images]
    assert_split_isolation(fit_ids, tune_ids, val_ids)
    calibration_store = RawCandidateStore(args.raw_dir / "calibration_raw_candidates.npz")
    val_store = RawCandidateStore(args.raw_dir / "val_raw_candidates.npz")
    if set(calibration_store.lookup) != set(fit_ids) | set(tune_ids):
        raise ValueError("Raw calibration IDs do not match calibration100")
    if set(val_store.lookup) != set(val_ids):
        raise ValueError("Raw validation IDs do not match val600")
    canonical_calibration = load_canonical_predictions(args.raw_dir / "calibration_predictions_coco.json")
    canonical_val = load_canonical_predictions(args.raw_dir / "val_predictions_coco.json")
    tracker = ExperimentTracker.start(wandb_config_from_args(args), config={
        "experiment": "phase8_thermal_nms_localization",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": digest(args.protocol),
        "model_label": args.model_label,
        "checkpoint_sha256": digest(args.checkpoint),
        "raw_calibration_sha256": digest(args.raw_dir / "calibration_raw_candidates.npz"),
        "raw_validation_sha256": digest(args.raw_dir / "val_raw_candidates.npz"),
        "fit_split": "sequence056 chronological first50; no fitted method parameters",
        "threshold_split": "sequence056 chronological last50",
        "evaluation_split": "val600 sequences052/073/077; exploratory development only",
        "forbidden_sequences": sorted(FORBIDDEN_SEQUENCES),
        "methods": list(METHODS),
        "seed": args.seed,
        "candidate_floor": 0.001,
        "topk": 300,
        "max_detections": 300,
        "fp_per_image_budget": 0.425,
    }, job_type="evaluation")
    try:
        tune_predictions: dict[str, dict[int, list[EvaluationPrediction]]] = {}
        tune_stages: dict[str, dict[int, dict[str, Any]]] = {}
        val_predictions: dict[str, dict[int, list[EvaluationPrediction]]] = {}
        val_stages: dict[str, dict[int, dict[str, Any]]] = {}
        stage_stats: dict[str, dict[str, Any]] = {}
        for name, config in METHODS.items():
            tune_predictions[name], tune_stages[name], _ = build_predictions(
                calibration_store, tune_ids, config,
            )
            val_predictions[name], val_stages[name], stage_stats[name] = build_predictions(
                val_store, val_ids, config,
            )
        reproduction = {
            "calibration100": verify_baseline_reproduction(
                build_predictions(calibration_store, fit_ids + tune_ids, METHODS["hard_nms_050"])[0],
                canonical_calibration,
                fit_ids + tune_ids,
            ),
            "val600": verify_baseline_reproduction(
                val_predictions["hard_nms_050"], canonical_val, val_ids,
            ),
        }
        thresholds: dict[str, float] = {}
        tune_selection: dict[str, Any] = {}
        for name in METHODS:
            thresholds[name], tune_selection[name] = select_threshold(
                calibration_gt, tune_predictions[name], tune_ids,
            )
        baseline_coverage = coverage_sets(
            val_store, val_ids, val_gt, val_stages["hard_nms_050"],
        )
        results: dict[str, Any] = {}
        rows: list[dict[str, Any]] = []
        for index, name in enumerate(METHODS):
            predictions = val_predictions[name]
            flat_gt = [row for image_id in val_ids for row in val_gt[image_id]]
            flat_predictions = [row for image_id in val_ids for row in predictions[image_id]]
            coco = evaluate_coco_style(flat_gt, flat_predictions, val_ids)
            operating = evaluate_custom_metrics(
                val_gt, predictions, val_ids, thresholds[name], 0.50,
            )
            sweep = evaluate_confidence_sweep(
                val_gt, predictions, val_ids, THRESHOLDS, 0.50, (0.425,),
            )
            coverage = coverage_sets(val_store, val_ids, val_gt, val_stages[name])
            per_sequence = evaluate_per_sequence(
                val_images, val_gt, predictions, thresholds[name], 0.50,
            )
            confidence_audit = operating_diagnostics(
                val_gt, predictions, val_ids, thresholds[name],
            )
            result = {
                "config": {
                    "score_formula": METHODS[name].score_formula,
                    "nms_kind": METHODS[name].nms_kind,
                    "nms_iou": METHODS[name].nms_iou,
                    "soft_sigma": METHODS[name].soft_sigma,
                },
                "threshold": thresholds[name],
                "threshold_source": "sequence056 chronological tune50",
                "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
                "AR100": coco["AR_by_max_dets"]["100"],
                "operating": operating,
                "coverage": {key: len(value) for key, value in coverage.items()},
                "recovered_post_iou75_vs_baseline": len(coverage["post75"] - baseline_coverage["post75"]),
                "lost_post_iou75_vs_baseline": len(baseline_coverage["post75"] - coverage["post75"]),
                "stage_statistics": stage_stats[name],
                "duplicate_like_false_positives": confidence_audit["duplicate_like_false_positives"],
                "per_sequence": per_sequence,
                "macro_sequence_operating": macro_operating_summary(per_sequence),
                "development_only_matched_fp_diagnostic": sweep["matched_false_positive_budgets"]["0.425"],
                "development_only_confidence_curve": sweep["rows"],
            }
            results[name] = result
            overall = operating["overall"]
            row = {
                "model": args.model_label, "method": name, "threshold": thresholds[name],
                "AP": result["AP"], "AP50": result["AP50"], "AP75": result["AP75"],
                "AR100": result["AR100"], "precision": overall["precision"],
                "recall": overall["recall"], "false_positives": overall["false_positives"],
                "false_negatives": overall["false_negatives"],
                "R20": operating["by_visibility"]["20"]["recall"],
                "R40": operating["by_visibility"]["40"]["recall"],
                "fp_per_image": operating["false_positives_per_image"],
                "post_iou50": result["coverage"]["post50"],
                "post_iou75": result["coverage"]["post75"],
                "recovered_iou75": result["recovered_post_iou75_vs_baseline"],
                "lost_iou75": result["lost_post_iou75_vs_baseline"],
                "duplicates": result["duplicate_like_false_positives"],
                "retention_rate": result["stage_statistics"]["retention_rate"],
                "postprocess_median_ms": result["stage_statistics"]["postprocessing_median_ms"],
                "postprocess_p95_ms": result["stage_statistics"]["postprocessing_p95_ms"],
            }
            rows.append(row)
            tracker.log({f"method/{name}": row}, step=index)
        audit = nms_loss_audit(
            val_store, val_ids, val_gt, val_stages["hard_nms_050"],
            thresholds["hard_nms_050"],
        )
        oracle = oracle_coverage(
            val_store, val_ids, val_gt, val_stages["hard_nms_050"],
        )
        raw_summary = json.loads((args.raw_dir / "summary.json").read_text(encoding="utf-8"))
        summary = {
            "status": "completed_exploratory_development",
            "model_label": args.model_label,
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": digest(args.checkpoint),
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": digest(args.protocol),
            "split_protocol": {
                "fit": {"sequence": "056", "images": len(fit_ids), "used_for": "audit only"},
                "threshold": {"sequence": "056", "images": len(tune_ids)},
                "evaluation": {"sequences": ["052", "073", "077"], "images": len(val_ids)},
                "locked_test_accessed": False,
                "claim": "exploratory development analysis; not independent generalization",
            },
            "baseline_reproduction": reproduction,
            "tune_selection": tune_selection,
            "results": results,
            "baseline_nms_loss_audit": audit,
            "oracle_gt_iou_ordered_hard_nms_050": oracle,
            "inherited_detector_runtime": {
                "median_seconds_per_image": raw_summary["results"]["val"]["latency_median_seconds"],
                "p95_seconds_per_image": raw_summary["results"]["val"]["latency_p95_seconds"],
                "observed_mps_driver_bytes": raw_summary["observed_mps_driver_bytes"],
                "source": "corrected Phase 8 raw-candidate export; no detector inference rerun in this analysis",
            },
            "quality_predictor": {
                "executed": False,
                "reason": "fit50 is too small for a distinct learned predictor and prior RGB/thermal quality branches were inconclusive; fixed local consensus provides the bounded deployable comparison",
            },
            "wandb_url": getattr(tracker._run, "url", None),
        }
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8",
        )
        write_csv(args.output_dir / "method_summary.csv", rows)
        tracker.update_summary({
            "baseline_reproduction": reproduction,
            "baseline_nms_loss_audit": audit,
            "oracle": oracle,
            "results": results,
        })
        print(json.dumps({
            "model": args.model_label,
            "rows": rows,
            "nms_loss_audit": audit,
            "oracle": oracle,
            "wandb_url": summary["wandb_url"],
        }, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
