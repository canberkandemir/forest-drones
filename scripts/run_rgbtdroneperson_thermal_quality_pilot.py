#!/usr/bin/env python3
"""Train and evaluate a frozen-detector thermal proposal-quality reranker."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F
from transformers import AutoImageProcessor

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from forestpersons.detection import box_iou  # noqa: E402
from forestpersons.dinov3_detector import MODEL_ID  # noqa: E402
from forestpersons.evaluation import EvaluationPrediction, evaluate_confidence_sweep  # noqa: E402
from forestpersons.mvr_postprocessing import (  # noqa: E402
    PostprocessConfig,
    candidate_scores,
    decode_raw_candidate_arrays,
    postprocess_candidates,
)
from forestpersons.thermal_highres import ThermalHighResolutionFCOS  # noqa: E402
from forestpersons.thermal_quality import (  # noqa: E402
    ThermalProposalQualityPredictor,
    combine_quality_score,
    quality_features,
    quality_nms,
)
from scripts.run_rgbtdroneperson_fusion_pilot import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    _filter_ignore,
    _ground_truth,
    _group,
    _records_for_role,
)
from scripts.run_rgbtdroneperson_thermal_highres_pilot import (  # noqa: E402
    _load_inputs,
    _post_nms_coverage,
)
from scripts.run_rgbtdroneperson_thermal_tiling_pilot import _greedy_matches, _metrics  # noqa: E402


BASE = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "thermal_highres_stride8_full_train_20261105"
)
DEFAULT_OUTPUT = Path(
    "/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/"
    "thermal_quality_ranking_pilot_20261105"
)
ARMS = ("original", "quality_rerank", "quality_nms")
POSTPROCESS = PostprocessConfig(
    "canonical", topk=300, nms_iou=0.5, max_detections=300,
    candidate_floor=0.001,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _numeric_group(record: dict[str, Any]) -> int:
    """A conservative local-sequence group: each ten consecutive frame IDs."""
    return int(Path(record["filename"]).stem) // 10


def _split_fit_monitor(
    train: list[dict[str, Any]], calibration: list[dict[str, Any]],
    *, seed: int, fit_images: int, monitor_images: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    calibration_groups = {_numeric_group(row) for row in calibration}
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in train:
        if _numeric_group(record) not in calibration_groups:
            grouped[_numeric_group(record)].append(record)
    keys = sorted(grouped)
    random.Random(seed).shuffle(keys)
    fit: list[dict[str, Any]] = []
    monitor: list[dict[str, Any]] = []
    fit_groups: list[int] = []
    monitor_groups: list[int] = []
    for key in keys:
        if len(fit) < fit_images:
            fit.extend(grouped[key]); fit_groups.append(key)
        elif len(monitor) < monitor_images:
            monitor.extend(grouped[key]); monitor_groups.append(key)
        if len(fit) >= fit_images and len(monitor) >= monitor_images:
            break
    if not fit or not monitor:
        raise RuntimeError("Could not construct disjoint quality fit/monitor splits")
    return fit[:fit_images], monitor[:monitor_images], {
        "group_definition": "integer filename stem // 10",
        "calibration_groups_excluded": len(calibration_groups),
        "fit_groups": fit_groups,
        "monitor_groups": monitor_groups,
        "fit_calibration_group_overlap": sorted(set(fit_groups) & calibration_groups),
        "monitor_calibration_group_overlap": sorted(set(monitor_groups) & calibration_groups),
        "fit_monitor_group_overlap": sorted(set(fit_groups) & set(monitor_groups)),
    }


def _load_detector(base: Path, device: torch.device) -> ThermalHighResolutionFCOS:
    payload = torch.load(base / "training" / "head.pt", map_location="cpu", weights_only=False)
    model = ThermalHighResolutionFCOS(use_mvr_context=True).to(device).eval()
    model.load_state_dict(payload["model_state"], strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _forward_fused(
    model: ThermalHighResolutionFCOS, image: torch.Tensor, context: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    detail = model.detail(image)
    projected = model.context_projection(context.permute(2, 0, 1).unsqueeze(0))
    projected = F.interpolate(projected, size=detail.shape[-2:], mode="bilinear", align_corners=False)
    fused = model.fusion(torch.cat((detail, projected), dim=1))
    outputs = model.fcos(fused.squeeze(0).permute(1, 2, 0))
    return fused, outputs


def _iou_matrix(boxes: np.ndarray, targets: list[list[float]]) -> np.ndarray:
    if len(boxes) == 0 or not targets:
        return np.zeros((len(boxes), len(targets)), dtype=np.float32)
    left_top = np.maximum(boxes[:, None, :2], np.asarray(targets)[None, :, :2])
    right_bottom = np.minimum(boxes[:, None, 2:], np.asarray(targets)[None, :, 2:])
    wh = np.maximum(0.0, right_bottom - left_top)
    intersection = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    target = np.asarray(targets, dtype=np.float32)
    area_b = np.maximum(0.0, target[:, 2] - target[:, 0]) * np.maximum(0.0, target[:, 3] - target[:, 1])
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-12)


def _proposal_features(
    record: dict[str, Any], model: ThermalHighResolutionFCOS, processor: Any,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray, dict[str, np.ndarray], np.ndarray, Any]:
    image, context, info = _load_inputs(record, processor, device)
    with torch.inference_mode():
        fused, outputs = _forward_fused(model, image, context)
        raw = decode_raw_candidate_arrays(*outputs, info, stride=8)
        post = postprocess_candidates(
            raw["boxes"], raw["class_scores"], raw["centerness_scores"], POSTPROCESS,
        )
        top = np.asarray(post["topk_indices"], dtype=np.int64)
        features = quality_features(
            fused, raw, top, info.original_width, info.original_height,
        ).cpu()
    targets = [item["box"] for item in record["human_boxes"]]
    matrix = _iou_matrix(raw["boxes"][top], targets)
    quality = matrix.max(axis=1) if matrix.shape[1] else np.zeros(len(top), dtype=np.float32)
    ignores = [item["box"] for item in record["ignore_boxes"]]
    ignored = (_iou_matrix(raw["boxes"][top], ignores).max(axis=1) >= 0.5) if ignores else np.zeros(len(top), dtype=bool)
    return features, quality.astype(np.float32), raw, top, (post, ignored)


def _select_training_rows(
    features: torch.Tensor, targets: np.ndarray, ignored: np.ndarray, *, seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = np.flatnonzero(~ignored)
    informative = valid[targets[valid] >= 0.10]
    background = valid[targets[valid] < 0.10]
    count = min(len(background), max(30, 3 * len(informative)))
    if count:
        background = np.asarray(random.Random(seed).sample(background.tolist(), count))
    selected = np.concatenate((informative, background))
    if len(selected) == 0:
        return features[:0], torch.empty(0)
    return features[selected], torch.from_numpy(targets[selected]).float()


def _collect_training_data(
    records: list[dict[str, Any]], model: ThermalHighResolutionFCOS, processor: Any,
    device: torch.device, seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    feature_rows: list[torch.Tensor] = []
    target_rows: list[torch.Tensor] = []
    candidate_count = 0
    ignored_count = 0
    started = time.perf_counter()
    for index, record in enumerate(records):
        features, targets, _, _, extra = _proposal_features(record, model, processor, device)
        ignored = extra[1]
        selected_features, selected_targets = _select_training_rows(
            features, targets, ignored, seed=seed + index,
        )
        feature_rows.append(selected_features); target_rows.append(selected_targets)
        candidate_count += len(targets); ignored_count += int(ignored.sum())
        if (index + 1) % 100 == 0:
            print(f"proposal data {index + 1}/{len(records)}", flush=True)
    return torch.cat(feature_rows), torch.cat(target_rows), {
        "images": len(records), "top300_candidates": candidate_count,
        "ignored_candidates": ignored_count,
        "selected_proposals": sum(len(row) for row in target_rows),
        "positive_iou10": sum(int((row >= 0.10).sum()) for row in target_rows),
        "seconds": time.perf_counter() - started,
    }


def _train_predictor(
    fit_features: torch.Tensor, fit_targets: torch.Tensor,
    monitor_features: torch.Tensor, monitor_targets: torch.Tensor,
    *, device: torch.device, seed: int, epochs: int,
) -> tuple[ThermalProposalQualityPredictor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    mean = fit_features.mean(dim=0)
    std = fit_features.std(dim=0).clamp(min=1e-5)
    model = ThermalProposalQualityPredictor(input_dim=fit_features.shape[1]).to(device)
    torch.manual_seed(seed)
    # Reset after setting the seed so initialization is reproducible.
    model.apply(lambda module: module.reset_parameters() if hasattr(module, "reset_parameters") else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        order = torch.randperm(len(fit_targets), generator=generator)
        model.train(); total = 0.0
        for start in range(0, len(order), 1024):
            batch = order[start:start + 1024]
            x = ((fit_features[batch] - mean) / std).to(device)
            y = fit_targets[batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite quality loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite quality gradients")
            optimizer.step(); total += float(loss.detach().cpu()) * len(batch)
        model.eval()
        with torch.inference_mode():
            monitor_probability = torch.sigmoid(
                model(((monitor_features - mean) / std).to(device))
            ).cpu().numpy()
        correlation = spearmanr(monitor_probability, monitor_targets.numpy()).statistic
        history.append({
            "epoch": epoch + 1, "fit_bce": total / len(fit_targets),
            "monitor_bce": float(F.binary_cross_entropy(
                torch.from_numpy(monitor_probability), monitor_targets,
            )),
            "monitor_spearman": float(correlation) if np.isfinite(correlation) else None,
        })
        print(f"quality epoch {epoch + 1}/{epochs} bce={history[-1]['fit_bce']:.5f}", flush=True)
    return model, mean, std, history


def _arm_indices_scores(
    arm: str, raw: dict[str, np.ndarray], top: np.ndarray,
    original_retained: np.ndarray, quality_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    base_all = candidate_scores(
        torch.from_numpy(raw["boxes"]), torch.from_numpy(raw["class_scores"]),
        torch.from_numpy(raw["centerness_scores"]), "sqrt_cls_center",
    ).numpy()
    quality_by_raw = {int(index): float(score) for index, score in zip(top, quality_scores)}
    if arm == "original":
        indices = original_retained[:100]
        return indices, base_all[indices]
    if arm == "quality_rerank":
        retained = np.asarray(original_retained, dtype=np.int64)
        scores = np.asarray([quality_by_raw[int(index)] for index in retained], dtype=np.float32)
        order = np.argsort(-scores, kind="stable")[:100]
        return retained[order], scores[order]
    if arm == "quality_nms":
        keep = quality_nms(
            torch.from_numpy(raw["boxes"][top]), torch.from_numpy(quality_scores),
            nms_iou=0.5, max_detections=100,
        ).numpy()
        return top[keep], quality_scores[keep]
    raise ValueError(arm)


def _predict_arms(
    records: list[dict[str, Any]], detector: ThermalHighResolutionFCOS,
    predictor: ThermalProposalQualityPredictor, mean: torch.Tensor, std: torch.Tensor,
    processor: Any, device: torch.device,
) -> tuple[dict[str, list[EvaluationPrediction]], dict[str, Any]]:
    predictions: dict[str, list[EvaluationPrediction]] = {arm: [] for arm in ARMS}
    score_iou: dict[str, list[tuple[float, float]]] = {arm: [] for arm in ARMS}
    pre_coverage = {"iou50": 0, "iou75": 0}; gt_total = 0
    post_coverage = {arm: {"iou50": 0, "iou75": 0} for arm in ARMS}
    detector_seconds = 0.0; quality_seconds = 0.0
    predictor.eval()
    for position, record in enumerate(records, start=1):
        started = time.perf_counter()
        features, _, raw, top, extra = _proposal_features(record, detector, processor, device)
        post = extra[0]
        if device.type == "mps": torch.mps.synchronize()
        detector_seconds += time.perf_counter() - started
        started = time.perf_counter()
        with torch.inference_mode():
            base = features[:, -5].to(device)
            quality = torch.sigmoid(predictor(((features - mean) / std).to(device)))
            combined = combine_quality_score(base, quality).cpu().numpy().astype(np.float32)
        original_retained = np.asarray(post["indices"], dtype=np.int64)
        gt_boxes = [item["box"] for item in record["human_boxes"]]
        pre_matrix = _iou_matrix(raw["boxes"][top], gt_boxes)
        gt_total += len(gt_boxes)
        if len(gt_boxes):
            pre_best = pre_matrix.max(axis=0) if pre_matrix.shape[0] else np.zeros(len(gt_boxes))
            pre_coverage["iou50"] += int((pre_best >= 0.5).sum())
            pre_coverage["iou75"] += int((pre_best >= 0.75).sum())
        for arm in ARMS:
            indices, scores = _arm_indices_scores(arm, raw, top, original_retained, combined)
            matrix = _iou_matrix(raw["boxes"][indices], gt_boxes)
            best_by_prediction = matrix.max(axis=1) if matrix.shape[1] else np.zeros(len(indices))
            if len(gt_boxes):
                best_by_gt = matrix.max(axis=0) if matrix.shape[0] else np.zeros(len(gt_boxes))
                post_coverage[arm]["iou50"] += int((best_by_gt >= 0.5).sum())
                post_coverage[arm]["iou75"] += int((best_by_gt >= 0.75).sum())
            for index, score, overlap in zip(indices, scores, best_by_prediction):
                predictions[arm].append(EvaluationPrediction(
                    image_id=record["image_id"],
                    box=[float(value) for value in raw["boxes"][index]],
                    confidence=float(score),
                ))
                score_iou[arm].append((float(score), float(overlap)))
        if device.type == "mps": torch.mps.synchronize()
        quality_seconds += time.perf_counter() - started
        if position % 100 == 0:
            print(f"predict {position}/{len(records)}", flush=True)
    filtered = {arm: _filter_ignore(rows, records) for arm, rows in predictions.items()}
    diagnostics = {
        "images": len(records), "gt": gt_total,
        "pre_nms_coverage": {key: value / gt_total for key, value in pre_coverage.items()},
        "post_nms_coverage": {
            arm: {key: value / gt_total for key, value in values.items()}
            for arm, values in post_coverage.items()
        },
        "score_iou_spearman": {
            arm: float(spearmanr(*zip(*values)).statistic) if values else None
            for arm, values in score_iou.items()
        },
        "detector_seconds": detector_seconds,
        "quality_and_three_arm_postprocess_seconds": quality_seconds,
        "detector_seconds_per_image": detector_seconds / len(records),
        "quality_and_three_arm_overhead_seconds_per_image": quality_seconds / len(records),
    }
    return filtered, diagnostics


def _choose_thresholds(
    records: list[dict[str, Any]], predictions: dict[str, list[EvaluationPrediction]],
    budget: float,
) -> tuple[dict[str, float], dict[str, Any]]:
    ground_truth = _group(_ground_truth(records)); ids = [row["image_id"] for row in records]
    thresholds = {}; sweeps = {}
    for arm in ARMS:
        sweep = evaluate_confidence_sweep(
            ground_truth, _group(predictions[arm]), ids, DEFAULT_THRESHOLDS,
            iou_threshold=0.5, fp_budgets=(budget,),
        )
        chosen = sweep["matched_false_positive_budgets"][str(budget)]
        if chosen is None:
            raise RuntimeError(f"No calibration operating point for {arm}")
        thresholds[arm] = float(chosen["confidence_threshold"]); sweeps[arm] = sweep
    return thresholds, sweeps


def _evaluate(
    records: list[dict[str, Any]], predictions: dict[str, list[EvaluationPrediction]],
    thresholds: dict[str, float], diagnostics: dict[str, Any], budget: float,
) -> dict[str, Any]:
    result = {}
    matched = {}
    for arm in ARMS:
        metrics = _metrics(records, predictions[arm], thresholds[arm])
        metrics.update({
            "pre_nms_coverage": diagnostics["pre_nms_coverage"],
            "post_nms_coverage": diagnostics["post_nms_coverage"][arm],
            "nms_lost_iou50_coverage": diagnostics["pre_nms_coverage"]["iou50"] - diagnostics["post_nms_coverage"][arm]["iou50"],
            "nms_lost_iou75_coverage": diagnostics["pre_nms_coverage"]["iou75"] - diagnostics["post_nms_coverage"][arm]["iou75"],
            "score_iou_spearman": diagnostics["score_iou_spearman"][arm],
            "fp_budget_satisfied": metrics["fp_per_image"] <= budget,
        })
        matched[arm] = set(metrics.pop("matched_annotation_ids"))
        result[arm] = metrics
    control = matched["original"]
    for arm in ARMS[1:]:
        result[arm]["recovered_vs_original"] = len(matched[arm] - control)
        result[arm]["lost_vs_original"] = len(control - matched[arm])
        result[arm]["net_tp_vs_original"] = len(matched[arm]) - len(control)
    return result


def smoke(args: argparse.Namespace) -> None:
    manifest = json.loads((args.base / "prepared" / "manifest.json").read_text())
    train = _records_for_role(manifest, "full_train")
    calibration = _records_for_role(manifest, "calibration")
    fit, _, split = _split_fit_monitor(
        train, calibration, seed=args.seed, fit_images=2, monitor_images=10,
    )
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    detector = _load_detector(args.base, device)
    features, targets, stats = _collect_training_data(fit, detector, processor, device, args.seed)
    predictor = ThermalProposalQualityPredictor(input_dim=features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    loss = F.binary_cross_entropy_with_logits(predictor(features.to(device)), targets.to(device))
    loss.backward(); norm = torch.nn.utils.clip_grad_norm_(predictor.parameters(), 5.0); optimizer.step()
    payload = {
        "device": str(device), "finite_loss": bool(torch.isfinite(loss)),
        "loss": float(loss.detach().cpu()), "finite_gradient_norm": bool(torch.isfinite(norm)),
        "gradient_norm": float(norm.detach().cpu()), "feature_shape": list(features.shape),
        "target_min_max": [float(targets.min()), float(targets.max())],
        "detector_trainable_parameters": sum(p.numel() for p in detector.parameters() if p.requires_grad),
        "predictor_trainable_parameters": sum(p.numel() for p in predictor.parameters()),
        "proposal_stats": stats, "split_checks": split,
        "peak_mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "smoke.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def run(args: argparse.Namespace) -> None:
    checkpoint = args.output_dir / "quality_predictor.pt"
    resume = args.output_dir.exists() and checkpoint.exists() and not (args.output_dir / "results.json").exists()
    if args.output_dir.exists() and not resume:
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=resume)
    manifest_path = args.base / "prepared" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    train = _records_for_role(manifest, "full_train")
    calibration = _records_for_role(manifest, "calibration")
    evaluation = _records_for_role(manifest, "evaluation_filtered")
    fit, monitor, split = _split_fit_monitor(
        train, calibration, seed=args.seed,
        fit_images=args.fit_images, monitor_images=args.monitor_images,
    )
    if split["fit_calibration_group_overlap"] or split["monitor_calibration_group_overlap"] or split["fit_monitor_group_overlap"]:
        raise RuntimeError("Quality-data split leakage")
    device = torch.device("mps" if args.device == "mps" and torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    detector = _load_detector(args.base, device)
    if resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["fit_uids"] != [row["uid"] for row in fit] or saved["monitor_uids"] != [row["uid"] for row in monitor]:
            raise RuntimeError("Saved quality checkpoint does not match deterministic fit/monitor split")
        mean, std, history = saved["mean"], saved["std"], saved["history"]
        predictor = ThermalProposalQualityPredictor(input_dim=len(mean)).to(device)
        predictor.load_state_dict(saved["model_state"], strict=True)
        fit_stats = {"reused_from_checkpoint": True, "images": len(fit)}
        monitor_stats = {"reused_from_checkpoint": True, "images": len(monitor)}
    else:
        fit_x, fit_y, fit_stats = _collect_training_data(fit, detector, processor, device, args.seed)
        monitor_x, monitor_y, monitor_stats = _collect_training_data(monitor, detector, processor, device, args.seed + 100000)
        predictor, mean, std, history = _train_predictor(
            fit_x, fit_y, monitor_x, monitor_y, device=device, seed=args.seed, epochs=args.epochs,
        )
        torch.save({
            "model_state": predictor.state_dict(), "mean": mean, "std": std,
            "seed": args.seed, "epochs": args.epochs, "fit_uids": [row["uid"] for row in fit],
            "monitor_uids": [row["uid"] for row in monitor], "history": history,
            "score_formula": "sqrt(original_score * predicted_iou)",
            "target": "maximum IoU to training GT; ignore-overlapping proposals excluded",
        }, checkpoint)
    calibration_predictions, calibration_diagnostics = _predict_arms(
        calibration, detector, predictor, mean, std, processor, device,
    )
    thresholds, sweeps = _choose_thresholds(calibration, calibration_predictions, args.fp_budget)
    evaluation_predictions, evaluation_diagnostics = _predict_arms(
        evaluation, detector, predictor, mean, std, processor, device,
    )
    results = _evaluate(
        evaluation, evaluation_predictions, thresholds, evaluation_diagnostics, args.fp_budget,
    )
    # Fixed-control equivalence is a hard validity check against the completed run.
    historical = json.loads((args.base / "evaluation_epoch2" / "metrics.json").read_text())
    expected_ap = float(historical["metrics"]["evaluation_filtered"]["ap"])
    if abs(results["original"]["ap"] - expected_ap) > 1e-6:
        raise RuntimeError(
            f"Original control mismatch: {results['original']['ap']} vs {expected_ap}"
        )
    for arm, rows in evaluation_predictions.items():
        (args.output_dir / f"{arm}_predictions.json").write_text(json.dumps([
            {"image_id": row.image_id, "bbox_xyxy": row.box, "score": row.confidence}
            for row in rows
        ]) + "\n")
    for arm, sweep in sweeps.items():
        (args.output_dir / f"calibration_{arm}_sweep.json").write_text(json.dumps(sweep, indent=2) + "\n")
    payload = {
        "status": "COMPLETED", "label": "thermal quality-aware ranking pilot",
        "protocol": {
            "detector_checkpoint": str((args.base / "training" / "head.pt").resolve()),
            "detector_checkpoint_sha256": _sha256(args.base / "training" / "head.pt"),
            "prepared_manifest": str(manifest_path.resolve()),
            "fit_images": len(fit), "monitor_images": len(monitor),
            "calibration_images": len(calibration), "evaluation_images": len(evaluation),
            "epochs": args.epochs, "seed": args.seed, "fp_budget": args.fp_budget,
            "boxes_fixed": True, "candidate_topk": 300, "max_detections": 100,
            "nms_iou": 0.5, "candidate_floor": 0.001,
            "score_formula": "sqrt(original_score * sigmoid(predicted_iou_logit))",
            "loss": "soft-target binary cross entropy",
            "negative_sampling": "all IoU>=0.10 plus deterministic up-to-3x IoU<0.10 proposals (minimum 30/image)",
            "split_checks": split,
        },
        "fit_proposals": fit_stats, "monitor_proposals": monitor_stats,
        "history": history, "thresholds": thresholds,
        "calibration_diagnostics": calibration_diagnostics,
        "evaluation_diagnostics": evaluation_diagnostics,
        "results": results,
        "quality_checkpoint": str(checkpoint.resolve()),
        "quality_checkpoint_sha256": _sha256(checkpoint),
        "peak_mps_driver_bytes": int(torch.mps.driver_allocated_memory()) if device.type == "mps" else None,
    }
    (args.output_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    rows = []
    for arm in ARMS:
        metric = results[arm]
        rows.append({
            "arm": arm, "threshold": thresholds[arm], "ap": metric["ap"],
            "ap50": metric["ap50"], "ap75": metric["ap75"], "ar100": metric["ar100"],
            "recall": metric["recall"], "precision": metric["precision"],
            "fp_per_image": metric["fp_per_image"],
            "tiny_recall": metric["size_recall"]["tiny_lt16"]["recall"],
            "small_16_32_recall": metric["size_recall"]["small_16_32"]["recall"],
            "post_nms_iou50": metric["post_nms_coverage"]["iou50"],
            "post_nms_iou75": metric["post_nms_coverage"]["iou75"],
            "score_iou_spearman": metric["score_iou_spearman"],
            "recovered": metric.get("recovered_vs_original", 0),
            "lost": metric.get("lost_vs_original", 0),
        })
    with (args.output_dir / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"thresholds": thresholds, "results": results}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("smoke", "run"):
        child = sub.add_parser(command)
        child.add_argument("--base", type=Path, default=BASE)
        child.add_argument("--output-dir", type=Path, required=True)
        child.add_argument("--device", choices=("mps", "cpu"), default="mps")
        child.add_argument("--seed", type=int, default=20261105)
        child.add_argument("--fp-budget", type=float, default=0.425)
        child.add_argument("--fit-images", type=int, default=1000)
        child.add_argument("--monitor-images", type=int, default=200)
        child.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    (smoke if args.command == "smoke" else run)(args)


if __name__ == "__main__":
    main()
