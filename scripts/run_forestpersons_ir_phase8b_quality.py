#!/usr/bin/env python3
"""Train candidate-only quality predictors and evaluate quality-aware NMS."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torch.nn import functional as F
from torchvision.ops import nms

from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_confidence_sweep,
    evaluate_custom_metrics,
)
from forestpersons.detection import box_iou
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.mvr_postprocessing import (
    PostprocessConfig,
    gaussian_soft_nms,
    postprocess_all_grid_candidate_scores,
)
from forestpersons.thermal_confidence import RawCandidateStore, assert_split_isolation, baseline_scores, split_calibration_images
from forestpersons.thermal_generalization import evaluate_per_sequence
from forestpersons.thermal_nms import covered_annotation_ids
from forestpersons.thermal_quality_prediction import (
    FEATURE_NAMES,
    FeatureStandardizer,
    LinearQualityPredictor,
    MLPQualityPredictor,
    binary_auc,
    candidate_features,
    combine_quality_score,
    maximum_iou_targets,
    pairwise_inversion_accuracy,
    select_balanced_rows,
)
from scripts.evaluate_forestpersons_ir_confidence_calibration import load_canonical_predictions, load_split
from scripts.evaluate_forestpersons_ir_zero_shot import THRESHOLDS


FORBIDDEN = {"055", "076", "084"}
BASELINE_CONFIG = PostprocessConfig("baseline", nms_kind="hard", nms_iou=0.50)
HISTORICAL_THRESHOLDS = {"train1000_frozen": 0.61, "train3000_lora": 0.58}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sequence_name(file_name: str) -> str:
    return Path(file_name).parts[0].split("_", 1)[0]


def coco_ground_truth(path: Path) -> tuple[list[dict[str, Any]], dict[int, list[EvaluationGroundTruth]]]:
    coco = json.loads(path.read_text(encoding="utf-8"))
    categories = {int(row["id"]): row["name"] for row in coco["categories"]}
    ground_truth: dict[int, list[EvaluationGroundTruth]] = defaultdict(list)
    for row in coco["annotations"]:
        x, y, width, height = map(float, row["bbox"])
        name = categories[int(row["category_id"])]
        parts = name.rsplit("_", 1)
        visibility = int(row.get("visibility_level", parts[-1] if parts[-1].isdigit() else 0))
        pose = str(row.get("pose", parts[0]))
        ground_truth[int(row["image_id"])].append(EvaluationGroundTruth(
            int(row["image_id"]), int(row["id"]), [x, y, x + width, y + height], visibility, pose,
        ))
    return coco["images"], ground_truth


@dataclass
class CandidateRows:
    features: torch.Tensor
    targets: torch.Tensor
    selected_features: torch.Tensor
    selected_targets: torch.Tensor
    boxes_by_image: list[np.ndarray]
    base_by_image: list[np.ndarray]
    targets_by_image: list[np.ndarray]
    candidate_counts: list[int]
    image_ids: list[int]
    statistics: dict[str, Any]


def top_indices(store: RawCandidateStore, image_id: int) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    raw = store.image(image_id)
    if "valid_mask" not in raw or "nms_boxes" not in raw:
        raise ValueError("Phase 8B requires all-grid raw candidates")
    base = baseline_scores(raw["class_scores"], raw["centerness_scores"])
    replay = postprocess_all_grid_candidate_scores(
        raw["boxes"], base, raw["valid_mask"], BASELINE_CONFIG,
        selection_boxes_array=raw["nms_boxes"],
    )
    return raw, replay["topk_indices"], base


def collect_rows(
    store: RawCandidateStore,
    image_ids: list[int],
    image_lookup: dict[int, dict[str, Any]],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    *,
    balanced: bool,
) -> CandidateRows:
    all_features: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    selected_features: list[np.ndarray] = []
    selected_targets: list[np.ndarray] = []
    boxes_by_image: list[np.ndarray] = []
    base_by_image: list[np.ndarray] = []
    targets_by_image: list[np.ndarray] = []
    started = time.perf_counter()
    for position, image_id in enumerate(image_ids, 1):
        raw, top, base_all = top_indices(store, image_id)
        record = image_lookup[image_id]
        boxes = raw["boxes"][top]
        cls = raw["class_scores"][top]
        center = raw["centerness_scores"][top]
        base = base_all[top]
        gt_boxes = np.asarray([row.box for row in ground_truth[image_id]], dtype=np.float32).reshape(-1, 4)
        target = maximum_iou_targets(boxes, gt_boxes)
        features = candidate_features(
            boxes, cls, center, int(record.get("width", 640)), int(record.get("height", 480)),
        )
        all_features.append(features); all_targets.append(target)
        boxes_by_image.append(boxes); base_by_image.append(base); targets_by_image.append(target)
        if balanced:
            chosen = select_balanced_rows(target, base)
            selected_features.append(features[chosen]); selected_targets.append(target[chosen])
        if position % 100 == 0:
            print(f"candidate features {position}/{len(image_ids)}", flush=True)
    features_tensor = torch.from_numpy(np.concatenate(all_features)).float()
    targets_tensor = torch.from_numpy(np.concatenate(all_targets)).float()
    if balanced:
        selected_feature_tensor = torch.from_numpy(np.concatenate(selected_features)).float()
        selected_target_tensor = torch.from_numpy(np.concatenate(selected_targets)).float()
    else:
        selected_feature_tensor = features_tensor
        selected_target_tensor = targets_tensor
    return CandidateRows(
        features_tensor, targets_tensor, selected_feature_tensor, selected_target_tensor,
        boxes_by_image, base_by_image, targets_by_image,
        [len(row) for row in targets_by_image], image_ids,
        {
            "images": len(image_ids), "all_candidates": len(targets_tensor),
            "selected_candidates": len(selected_target_tensor),
            "selected_iou10": int((selected_target_tensor >= 0.10).sum()),
            "selected_iou50": int((selected_target_tensor >= 0.50).sum()),
            "selected_iou75": int((selected_target_tensor >= 0.75).sum()),
            "seconds": time.perf_counter() - started,
        },
    )


def predictor_diagnostics(
    rows: CandidateRows,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    target = rows.targets.numpy()
    predicted_by_image: list[np.ndarray] = []
    offset = 0
    for count in rows.candidate_counts:
        predicted_by_image.append(probabilities[offset:offset + count])
        offset += count
    if offset != len(probabilities):
        raise ValueError("quality probabilities do not match per-image candidate counts")
    return {
        "candidates": len(target),
        "pearson": float(pearsonr(probabilities, target).statistic),
        "spearman": float(spearmanr(probabilities, target).statistic),
        "mae": float(np.mean(np.abs(probabilities - target))),
        "mse": float(np.mean(np.square(probabilities - target))),
        "iou75_auc": binary_auc(target >= 0.75, probabilities),
        "pairwise_inversion": pairwise_inversion_accuracy(
            rows.boxes_by_image, rows.base_by_image, rows.targets_by_image,
            predicted_by_image,
        ),
    }


def split_candidate_values(rows: CandidateRows, values: np.ndarray) -> list[np.ndarray]:
    output: list[np.ndarray] = []
    offset = 0
    for count in rows.candidate_counts:
        output.append(values[offset:offset + count])
        offset += count
    if offset != len(values):
        raise ValueError("flat candidate values do not match per-image candidate counts")
    return output


def pairwise_method_diagnostics(
    rows: CandidateRows,
    predicted_by_image: list[np.ndarray],
    image_lookup: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    overall = pairwise_inversion_accuracy(
        rows.boxes_by_image, rows.base_by_image, rows.targets_by_image, predicted_by_image,
    )
    sequence_indices: dict[str, list[int]] = defaultdict(list)
    for index, image_id in enumerate(rows.image_ids):
        sequence_indices[sequence_name(str(image_lookup[image_id]["file_name"]))].append(index)
    per_sequence: dict[str, Any] = {}
    for sequence, indices in sorted(sequence_indices.items()):
        per_sequence[sequence] = pairwise_inversion_accuracy(
            [rows.boxes_by_image[index] for index in indices],
            [rows.base_by_image[index] for index in indices],
            [rows.targets_by_image[index] for index in indices],
            [predicted_by_image[index] for index in indices],
        )
    return {"overall": overall, "per_sequence": per_sequence}


def train_predictor(
    kind: str,
    fit: CandidateRows,
    monitor: CandidateRows,
    standardizer: FeatureStandardizer,
    device: torch.device,
    *,
    seed: int,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    tracker: ExperimentTracker,
    step_offset: int,
) -> tuple[torch.nn.Module, list[dict[str, Any]], dict[str, Any]]:
    torch.manual_seed(seed + (0 if kind == "linear" else 1))
    model: torch.nn.Module = LinearQualityPredictor() if kind == "linear" else MLPQualityPredictor(hidden_dim=32)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    peak_memory = 0
    for epoch in range(epochs):
        order = torch.randperm(len(fit.selected_targets), generator=generator)
        total = 0.0
        model.train()
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            x = standardizer.transform(fit.selected_features[index]).to(device)
            y = fit.selected_targets[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite {kind} quality loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"non-finite {kind} gradients")
            optimizer.step()
            total += float(loss.detach().cpu()) * len(index)
            if device.type == "mps":
                peak_memory = max(peak_memory, int(torch.mps.driver_allocated_memory()))
        model.eval()
        with torch.inference_mode():
            monitor_logits = model(standardizer.transform(monitor.features).to(device))
            monitor_probability = torch.sigmoid(monitor_logits).cpu().numpy()
        diagnostics = predictor_diagnostics(monitor, monitor_probability)
        row = {
            "epoch": epoch + 1,
            "fit_bce": total / len(fit.selected_targets),
            "monitor_bce": float(F.binary_cross_entropy(
                torch.from_numpy(monitor_probability), monitor.targets,
            )),
            "monitor_spearman": diagnostics["spearman"],
            "monitor_pairwise_accuracy": diagnostics["pairwise_inversion"]["accuracy"],
        }
        history.append(row)
        tracker.log({f"training/{kind}": row}, step=step_offset + epoch)
        print(f"{kind} epoch {epoch + 1}/{epochs} fit_bce={row['fit_bce']:.5f}", flush=True)
    model.eval()
    with torch.inference_mode():
        probability = torch.sigmoid(model(standardizer.transform(monitor.features).to(device))).cpu().numpy()
    return model, history, {
        **predictor_diagnostics(monitor, probability),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_seconds": time.perf_counter() - started,
        "peak_mps_driver_bytes": peak_memory if device.type == "mps" else None,
    }


def predict_quality(model: torch.nn.Module, standardizer: FeatureStandardizer, features: np.ndarray, device: torch.device) -> np.ndarray:
    with torch.inference_mode():
        tensor = torch.from_numpy(features).float()
        return torch.sigmoid(model(standardizer.transform(tensor).to(device))).cpu().numpy()


def fixed_pool_output(
    raw: dict[str, np.ndarray],
    top: np.ndarray,
    scores: np.ndarray,
    *,
    nms_kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    top_scores = torch.from_numpy(np.asarray(scores, dtype=np.float32))
    boxes = torch.from_numpy(np.asarray(raw["nms_boxes"][top], dtype=np.float32))
    valid = top_scores >= 0.001
    pool = np.flatnonzero(valid.numpy())
    boxes = boxes[valid]; top_scores = top_scores[valid]
    if nms_kind == "hard":
        retained_local = nms(boxes, top_scores, 0.50)[:300]
        retained_scores = top_scores[retained_local]
    elif nms_kind == "gaussian":
        retained_local, retained_scores = gaussian_soft_nms(boxes, top_scores, 0.50, 0.001)
        retained_local = retained_local[:300]; retained_scores = retained_scores[:300]
    else:
        raise ValueError(nms_kind)
    return top[pool[retained_local.numpy()]], retained_scores.numpy()


def build_method_predictions(
    store: RawCandidateStore,
    image_ids: list[int],
    image_lookup: dict[int, dict[str, Any]],
    models: dict[str, torch.nn.Module],
    standardizer: FeatureStandardizer,
    device: torch.device,
    method: str,
    alpha: float | None = None,
) -> tuple[dict[int, list[EvaluationPrediction]], dict[int, dict[str, Any]], dict[str, float]]:
    predictions: dict[int, list[EvaluationPrediction]] = {}
    stages: dict[int, dict[str, Any]] = {}
    timings: list[float] = []
    for image_id in image_ids:
        raw, top, base_all = top_indices(store, image_id)
        record = image_lookup[image_id]
        started = time.perf_counter()
        if method == "historical_hard":
            replay = postprocess_all_grid_candidate_scores(
                raw["boxes"], base_all, raw["valid_mask"], BASELINE_CONFIG,
                selection_boxes_array=raw["nms_boxes"],
            )
            retained = replay["indices"]; scores = replay["scores"]
        else:
            base = base_all[top]
            if method == "gaussian_base":
                method_scores = base; nms_kind = "gaussian"
            else:
                predictor_name, nms_kind = method.split("_quality_")
                features = candidate_features(
                    raw["boxes"][top], raw["class_scores"][top], raw["centerness_scores"][top],
                    int(record.get("width", 640)), int(record.get("height", 480)),
                )
                quality = predict_quality(models[predictor_name], standardizer, features, device)
                method_scores = combine_quality_score(base, quality, float(alpha))
                nms_kind = "gaussian" if nms_kind == "gaussian" else "hard"
            retained, scores = fixed_pool_output(raw, top, method_scores, nms_kind=nms_kind)
        timings.append(time.perf_counter() - started)
        predictions[image_id] = [
            EvaluationPrediction(image_id, raw["boxes"][index].tolist(), float(score))
            for index, score in zip(retained, scores)
        ]
        stages[image_id] = {"top": top, "retained": retained}
    return predictions, stages, {
        "median_ms": statistics.median(timings) * 1000,
        "p95_ms": float(np.quantile(timings, 0.95)) * 1000,
    }


def select_threshold(gt, predictions, ids) -> tuple[float, dict[str, Any]]:
    sweep = evaluate_confidence_sweep(gt, predictions, ids, THRESHOLDS, 0.50, (0.425,))
    selected = sweep["matched_false_positive_budgets"]["0.425"]
    if selected is None:
        raise RuntimeError("No threshold satisfies tune50 budget")
    return float(selected["confidence_threshold"]), selected


def evaluate_method(gt, predictions, ids, threshold) -> dict[str, Any]:
    flat_gt = [row for image_id in ids for row in gt[image_id]]
    flat_predictions = [row for image_id in ids for row in predictions[image_id]]
    coco = evaluate_coco_style(flat_gt, flat_predictions, ids)
    operating = evaluate_custom_metrics(gt, predictions, ids, threshold, 0.50)
    return {
        "AP": coco["AP"], "AP50": coco["AP50"], "AP75": coco["AP75"],
        "AR100": coco["AR_by_max_dets"]["100"], "operating": operating,
    }


def false_positive_attribution(gt, predictions, ids, threshold) -> dict[str, int]:
    duplicate = background = 0
    for image_id in ids:
        image_gt = gt.get(image_id, [])
        matched: set[int] = set()
        for prediction in sorted(
            (row for row in predictions.get(image_id, []) if row.confidence >= threshold),
            key=lambda row: row.confidence,
            reverse=True,
        ):
            available = [
                (index, box_iou(item.box, prediction.box))
                for index, item in enumerate(image_gt) if index not in matched
            ]
            best_index, best_iou = max(available, key=lambda row: row[1], default=(-1, 0.0))
            if best_index >= 0 and best_iou >= 0.50:
                matched.add(best_index)
            elif any(box_iou(item.box, prediction.box) >= 0.50 for item in image_gt):
                duplicate += 1
            else:
                background += 1
    return {"duplicate_false_positives": duplicate, "background_false_positives": background}


def save_predictions(path: Path, methods: dict[str, dict[int, list[EvaluationPrediction]]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for method, predictions in methods.items():
            for image_id, rows in predictions.items():
                for row in rows:
                    handle.write(json.dumps({
                        "method": method, "image_id": image_id,
                        "box_xyxy": row.box, "score": row.confidence,
                    }, separators=(",", ":")) + "\n")


def coverage(store, ids, gt, stages) -> dict[str, int]:
    output = {"raw50": set(), "raw75": set(), "post50": set(), "post75": set()}
    for image_id in ids:
        raw, top, _ = top_indices(store, image_id)
        rows = [{"annotation_id": item.annotation_id, "box": item.box} for item in gt[image_id]]
        for label, boxes in (("raw", raw["boxes"][top]), ("post", raw["boxes"][stages[image_id]["retained"]])):
            output[label + "50"].update(covered_annotation_ids(boxes, rows, 0.50))
            output[label + "75"].update(covered_annotation_ids(boxes, rows, 0.75))
    return {key: len(value) for key, value in output.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-label", choices=tuple(HISTORICAL_THRESHOLDS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--quality-root", type=Path, required=True)
    parser.add_argument("--quality-raw", type=Path, required=True)
    parser.add_argument("--development-root", type=Path, required=True)
    parser.add_argument("--development-raw", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seed", type=int, default=20261117)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    split = json.loads((args.quality_root / "quality_split.json").read_text(encoding="utf-8"))
    if set(split["forbidden_sequences"]) != {"052", "055", "056", "073", "076", "077", "084"}:
        raise ValueError("quality split forbidden-sequence guard changed")
    quality_images, quality_gt = coco_ground_truth(args.quality_root / "annotations" / "calibration.json")
    quality_lookup = {int(row["id"]): row for row in quality_images}
    fit_ids = list(map(int, split["fit"]["image_ids"])); monitor_ids = list(map(int, split["monitor"]["image_ids"]))
    calibration_images, calibration_gt, _ = load_split(args.development_root, "calibration")
    val_images, val_gt, _ = load_split(args.development_root, "val")
    calibration_lookup = {int(row["id"]): row for row in calibration_images}
    val_lookup = {int(row["id"]): row for row in val_images}
    fit50, tune50 = split_calibration_images(calibration_images)
    val_ids = [int(row["id"]) for row in val_images]
    assert_split_isolation(fit_ids, monitor_ids, fit50, tune50, val_ids)
    observed = {sequence_name(row["file_name"]) for row in quality_images + calibration_images + val_images}
    if observed & FORBIDDEN:
        raise ValueError(f"locked sequence accessed: {sorted(observed & FORBIDDEN)}")
    if digest(args.checkpoint) != protocol["models"][args.model_label]["checkpoint_sha256"]:
        raise ValueError("checkpoint hash differs from frozen protocol")

    quality_store = RawCandidateStore(args.quality_raw / "calibration_raw_candidates.npz")
    calibration_store = RawCandidateStore(args.development_raw / "calibration_raw_candidates.npz")
    val_store = RawCandidateStore(args.development_raw / "val_raw_candidates.npz")
    if set(quality_store.lookup) != set(fit_ids) | set(monitor_ids):
        raise ValueError("quality raw IDs differ from fit+monitor split")
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    tracker = ExperimentTracker.start(wandb_config_from_args(args), config={
        "experiment": "phase8b_thermal_quality_prediction",
        "protocol_id": protocol["protocol_id"], "protocol_sha256": digest(args.protocol),
        "model_label": args.model_label, "checkpoint_sha256": digest(args.checkpoint),
        "quality_split_sha256": digest(args.quality_root / "quality_split.json"),
        "quality_raw_sha256": digest(args.quality_raw / "calibration_raw_candidates.npz"),
        "features": list(FEATURE_NAMES), "target": protocol["candidates"]["target"],
        "detector_outputs_in_sample": split["detector_outputs_in_sample"],
        "fit_images": len(fit_ids), "monitor_images": len(monitor_ids),
        "fit_sequences": split["fit"]["sequences"], "monitor_sequences": split["monitor"]["sequences"],
        "forbidden_sequences": sorted(FORBIDDEN), "locked_test_accessed": False,
        "alpha_candidates": protocol["selection"]["alpha_candidates"], "seed": args.seed,
    }, job_type="training_evaluation")
    try:
        fit_rows = collect_rows(quality_store, fit_ids, quality_lookup, quality_gt, balanced=True)
        monitor_rows = collect_rows(quality_store, monitor_ids, quality_lookup, quality_gt, balanced=False)
        val_rows = collect_rows(val_store, val_ids, val_lookup, val_gt, balanced=False)
        standardizer = FeatureStandardizer.fit(fit_rows.selected_features)
        models: dict[str, torch.nn.Module] = {}
        training: dict[str, Any] = {}
        for index, (kind, learning_rate) in enumerate((('linear', 0.003), ('mlp', 0.001))):
            model, history, diagnostics = train_predictor(
                kind, fit_rows, monitor_rows, standardizer, device, seed=args.seed,
                epochs=10, learning_rate=learning_rate, batch_size=2048,
                tracker=tracker, step_offset=index * 10,
            )
            models[kind] = model
            training[kind] = {"history": history, "monitor": diagnostics}

        val_quality_by_predictor: dict[str, list[np.ndarray]] = {}
        for predictor, model in models.items():
            probability = predict_quality(model, standardizer, val_rows.features.numpy(), device)
            val_quality_by_predictor[predictor] = split_candidate_values(val_rows, probability)
            training[predictor]["val600_exploratory"] = predictor_diagnostics(val_rows, probability)

        calibration_methods: dict[str, tuple[dict[int, list[EvaluationPrediction]], dict[int, dict[str, Any]], dict[str, float]]] = {}
        val_methods: dict[str, tuple[dict[int, list[EvaluationPrediction]], dict[int, dict[str, Any]], dict[str, float]]] = {}
        for method in ("historical_hard", "gaussian_base"):
            calibration_methods[method] = build_method_predictions(
                calibration_store, tune50, calibration_lookup, models, standardizer, device, method,
            )
            val_methods[method] = build_method_predictions(
                val_store, val_ids, val_lookup, models, standardizer, device, method,
            )
        choices: dict[str, dict[str, Any]] = {}
        for predictor in ("linear", "mlp"):
            options = []
            for alpha in protocol["selection"]["alpha_candidates"]:
                method = f"{predictor}_quality_hard"
                predictions, stages, runtime = build_method_predictions(
                    calibration_store, tune50, calibration_lookup, models, standardizer, device,
                    method, alpha=float(alpha),
                )
                threshold, operating = select_threshold(calibration_gt, predictions, tune50)
                metrics = evaluate_method(calibration_gt, predictions, tune50, threshold)
                options.append({
                    "alpha": float(alpha), "threshold": threshold, "operating": operating,
                    "AP": metrics["AP"], "AP75": metrics["AP75"], "runtime": runtime,
                })
            selected = max(options, key=lambda row: (row["AP75"], row["AP"], row["operating"]["overall"]["recall"], -row["alpha"]))
            choices[predictor] = {"selected": selected, "options": options}
            method = f"{predictor}_quality_hard"
            calibration_methods[method] = build_method_predictions(
                calibration_store, tune50, calibration_lookup, models, standardizer, device,
                method, alpha=selected["alpha"],
            )
            val_methods[method] = build_method_predictions(
                val_store, val_ids, val_lookup, models, standardizer, device,
                method, alpha=selected["alpha"],
            )
        best_predictor = max(choices, key=lambda key: (
            choices[key]["selected"]["AP75"], choices[key]["selected"]["AP"],
        ))
        best_alpha = choices[best_predictor]["selected"]["alpha"]
        quality_gaussian_name = f"{best_predictor}_quality_gaussian"
        calibration_methods[quality_gaussian_name] = build_method_predictions(
            calibration_store, tune50, calibration_lookup, models, standardizer, device,
            quality_gaussian_name, alpha=best_alpha,
        )
        val_methods[quality_gaussian_name] = build_method_predictions(
            val_store, val_ids, val_lookup, models, standardizer, device,
            quality_gaussian_name, alpha=best_alpha,
        )

        results: dict[str, Any] = {}
        csv_rows: list[dict[str, Any]] = []
        baseline_predictions = val_methods["historical_hard"][0]
        canonical_val = load_canonical_predictions(args.development_raw / "val_predictions_coco.json")
        for image_id in val_ids:
            actual = baseline_predictions[image_id]; expected = canonical_val[image_id]
            if len(actual) != len(expected) or any(
                np.max(np.abs(np.asarray(a.box) - np.asarray(b.box))) > 1e-5
                or abs(a.confidence - b.confidence) > 1e-6 for a, b in zip(actual, expected)
            ):
                raise RuntimeError(f"baseline replay mismatch for image {image_id}")
        for index, (method, (predictions, stages, runtime)) in enumerate(val_methods.items()):
            if method == "historical_hard":
                threshold = HISTORICAL_THRESHOLDS[args.model_label]
                threshold_source = "Phase5 calibration100 historical"
            elif "_quality_hard" in method:
                threshold = choices[method.split("_quality_")[0]]["selected"]["threshold"]
                threshold_source = "sequence056 tune50"
            else:
                threshold, _ = select_threshold(calibration_gt, calibration_methods[method][0], tune50)
                threshold_source = "sequence056 tune50"
            metrics = evaluate_method(val_gt, predictions, val_ids, threshold)
            cov = coverage(val_store, val_ids, val_gt, stages)
            per_sequence = evaluate_per_sequence(val_images, val_gt, predictions, threshold, 0.50)
            result = {
                **metrics, "threshold": threshold, "threshold_source": threshold_source,
                "coverage": cov, "runtime": runtime, "per_sequence": per_sequence,
                "false_positive_attribution": false_positive_attribution(
                    val_gt, predictions, val_ids, threshold,
                ),
            }
            if "_quality_" in method:
                predictor_name = method.split("_quality_")[0]
                alpha = choices[predictor_name]["selected"]["alpha"]
                method_scores = [
                    combine_quality_score(base, quality, alpha)
                    for base, quality in zip(val_rows.base_by_image, val_quality_by_predictor[predictor_name])
                ]
            else:
                method_scores = val_rows.base_by_image
            result["pairwise_inversion_correction"] = pairwise_method_diagnostics(
                val_rows, method_scores, val_lookup,
            )
            results[method] = result
            op = metrics["operating"]; overall = op["overall"]
            row = {
                "model": args.model_label, "method": method, "threshold": threshold,
                "AP": metrics["AP"], "AP50": metrics["AP50"], "AP75": metrics["AP75"],
                "AR100": metrics["AR100"], "precision": overall["precision"],
                "recall": overall["recall"], "false_positives": overall["false_positives"],
                "false_negatives": overall["false_negatives"],
                "R20": op["by_visibility"]["20"]["recall"],
                "R40": op["by_visibility"]["40"]["recall"],
                "fp_per_image": op["false_positives_per_image"],
                "post_iou75": cov["post75"], "postprocess_median_ms": runtime["median_ms"],
                "pairwise_accuracy": result["pairwise_inversion_correction"]["overall"]["accuracy"],
            }
            csv_rows.append(row); tracker.log({f"evaluation/{method}": row}, step=30 + index)

        args.output_dir.mkdir(parents=True)
        save_predictions(
            args.output_dir / "val600_predictions.jsonl.gz",
            {method: rows[0] for method, rows in val_methods.items()},
        )
        checkpoint_payload = {
            "protocol_id": protocol["protocol_id"], "model_label": args.model_label,
            "feature_names": FEATURE_NAMES, "standardizer_mean": standardizer.mean,
            "standardizer_std": standardizer.std,
            "linear_state": models["linear"].state_dict(), "mlp_state": models["mlp"].state_dict(),
            "choices": choices, "best_predictor": best_predictor, "best_alpha": best_alpha,
        }
        torch.save(checkpoint_payload, args.output_dir / "quality_predictors.pt")
        summary = {
            "status": "completed_exploratory_development",
            "model_label": args.model_label, "detector_checkpoint": str(args.checkpoint.resolve()),
            "detector_checkpoint_sha256": digest(args.checkpoint),
            "protocol_sha256": digest(args.protocol), "quality_split": split,
            "fit_statistics": fit_rows.statistics, "monitor_statistics": monitor_rows.statistics,
            "training": training, "selection": choices,
            "best_predictor_for_gaussian": best_predictor, "best_alpha": best_alpha,
            "results": results, "locked_test_accessed": False,
            "quality_checkpoint_sha256": None,
            "wandb_url": getattr(tracker._run, "url", None),
        }
        summary["quality_checkpoint_sha256"] = digest(args.output_dir / "quality_predictors.pt")
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with (args.output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0])); writer.writeheader(); writer.writerows(csv_rows)
        tracker.update_summary({"training": training, "selection": choices, "results": results})
        print(json.dumps({"model": args.model_label, "rows": csv_rows, "wandb": summary["wandb_url"]}, indent=2))
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
