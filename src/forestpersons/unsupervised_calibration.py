"""Label-free (unsupervised) per-sequence and deployment-batch threshold adaptation.

All calibration statistics are estimated strictly from unlabeled source-calibration
predictions and the locked source threshold. Target ground-truth labels are never
accessed when selecting adapted thresholds.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_custom_metrics,
)


METHODS = (
    "fixed_source",
    "rate_match",
    "bg_quantile_shift",
    "bg_logit_shift",
    "bg_quantile_plus_rate_cap",
)


def _clip_prob(value: float, eps: float = 1e-4) -> float:
    return min(max(float(value), eps), 1.0 - eps)


def _logit(prob: float) -> float:
    p = _clip_prob(prob)
    return math.log(p / (1.0 - p))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


@dataclass(frozen=True)
class SourceCalibrationStats:
    """Unlabeled score-distribution summary anchored at the locked source threshold."""

    source_threshold: float
    calibration_images: int
    source_alert_rate: float
    bg_score_count: int
    bg_q90: float
    bg_median: float
    bg_iqr_sigma: float
    quantile_margin: float
    logit_q90_margin: float
    z_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_background_scores(
    preds_by_image: Mapping[int, Sequence[EvaluationPrediction]],
    image_ids: Sequence[int],
    rank_start: int = 1,
    rank_end: int = 10,
) -> np.ndarray:
    """Extract unlabeled non-top-1 candidate scores (ranks 2..10 per image).

    Excluding the rank-1 candidate avoids shifting the reference toward the
    foreground person peak while capturing per-sequence background clutter drift.
    If no image has >=2 candidates, falls back to rank-1..rank_end.
    """
    scores: list[float] = []
    fallback: list[float] = []
    for image_id in image_ids:
        sorted_scores = sorted(
            (float(pred.confidence) for pred in preds_by_image.get(int(image_id), ())),
            reverse=True,
        )
        if sorted_scores:
            fallback.extend(sorted_scores[:rank_end])
        if len(sorted_scores) > rank_start:
            scores.extend(sorted_scores[rank_start:rank_end])
    chosen = scores if scores else fallback
    if not chosen:
        return np.asarray([0.001], dtype=np.float64)
    return np.asarray(chosen, dtype=np.float64)


def fit_source_calibration_stats(
    cal_preds_by_image: Mapping[int, Sequence[EvaluationPrediction]],
    cal_image_ids: Sequence[int],
    source_threshold: float,
) -> SourceCalibrationStats:
    """Compute strictly label-free statistics on source calibration predictions."""
    if not cal_image_ids:
        raise ValueError("cal_image_ids must be non-empty")
    alerts = 0
    for image_id in cal_image_ids:
        alerts += sum(
            1
            for pred in cal_preds_by_image.get(int(image_id), ())
            if float(pred.confidence) >= source_threshold
        )
    alert_rate = alerts / len(cal_image_ids)
    bg = extract_background_scores(cal_preds_by_image, cal_image_ids)
    bg_q90 = float(np.quantile(bg, 0.90))
    bg_median = float(np.median(bg))
    q75, q25 = np.quantile(bg, [0.75, 0.25])
    bg_iqr_sigma = max(float((q75 - q25) / 1.349), 1e-4)
    return SourceCalibrationStats(
        source_threshold=float(source_threshold),
        calibration_images=len(cal_image_ids),
        source_alert_rate=float(alert_rate),
        bg_score_count=int(bg.size),
        bg_q90=bg_q90,
        bg_median=bg_median,
        bg_iqr_sigma=bg_iqr_sigma,
        quantile_margin=float(source_threshold - bg_q90),
        logit_q90_margin=float(_logit(source_threshold) - _logit(bg_q90)),
        z_threshold=float((source_threshold - bg_median) / bg_iqr_sigma),
    )


def _rate_match_threshold(
    target_preds_by_image: Mapping[int, Sequence[EvaluationPrediction]],
    target_image_ids: Sequence[int],
    target_alert_rate: float,
) -> float:
    """Return tie-safe threshold keeping at most floor(rate * N) target detections."""
    all_scores = sorted(
        (
            float(pred.confidence)
            for image_id in target_image_ids
            for pred in target_preds_by_image.get(int(image_id), ())
        ),
        reverse=True,
    )
    budget = int(math.floor(max(0.0, target_alert_rate) * len(target_image_ids) + 1e-12))
    if not all_scores or budget <= 0:
        return 1.0 + 1e-6
    if budget >= len(all_scores):
        return max(0.001, all_scores[-1])
    # If all_scores[budget - 1] ties with all_scores[budget], step strictly above the tie
    # so we never silently overshoot the target alert rate.
    cutoff = all_scores[budget - 1]
    if all_scores[budget] == cutoff:
        higher = [s for s in all_scores[:budget] if s > cutoff]
        return higher[-1] if higher else 1.0 + 1e-6
    return max(0.001, cutoff)


def select_unsupervised_threshold(
    target_preds_by_image: Mapping[int, Sequence[EvaluationPrediction]],
    target_image_ids: Sequence[int],
    source_stats: SourceCalibrationStats,
    method: str,
) -> float:
    """Compute an adapted threshold for an unlabeled target sequence or batch."""
    if method not in METHODS:
        raise ValueError(f"Unsupported unsupervised calibration method: {method!r}")
    if method == "fixed_source":
        return float(source_stats.source_threshold)
    if method == "rate_match":
        return _rate_match_threshold(
            target_preds_by_image, target_image_ids, source_stats.source_alert_rate
        )
    bg = extract_background_scores(target_preds_by_image, target_image_ids)
    target_q90 = float(np.quantile(bg, 0.90))
    if method == "bg_quantile_shift":
        return float(min(max(target_q90 + source_stats.quantile_margin, 0.001), 0.999))
    if method == "bg_logit_shift":
        shifted = _sigmoid(_logit(target_q90) + source_stats.logit_q90_margin)
        return float(min(max(shifted, 0.001), 0.999))
    if method == "bg_quantile_plus_rate_cap":
        q_thr = min(max(target_q90 + source_stats.quantile_margin, 0.001), 0.999)
        r_thr = _rate_match_threshold(
            target_preds_by_image, target_image_ids, source_stats.source_alert_rate
        )
        return float(max(q_thr, r_thr))
    raise AssertionError(f"Unhandled method: {method}")


def evaluate_grouped_unsupervised_calibration(
    gt_by_image: Mapping[int, list[EvaluationGroundTruth]],
    preds_by_image: Mapping[int, list[EvaluationPrediction]],
    groups: Mapping[str, list[int]],
    source_stats: SourceCalibrationStats,
    method: str,
    iou_threshold: float = 0.50,
    fp_budget: float = 0.425,
) -> dict[str, Any]:
    """Apply an unsupervised rule independently per group and aggregate exact metrics."""
    if not groups:
        raise ValueError("groups must be non-empty")

    filtered_preds: dict[int, list[EvaluationPrediction]] = {}
    all_image_ids: list[int] = []
    per_group_rows: list[dict[str, Any]] = []

    for group_name in sorted(groups):
        group_ids = [int(i) for i in groups[group_name]]
        all_image_ids.extend(group_ids)
        threshold = select_unsupervised_threshold(
            preds_by_image, group_ids, source_stats, method
        )
        for image_id in group_ids:
            filtered_preds[image_id] = [
                pred
                for pred in preds_by_image.get(image_id, ())
                if float(pred.confidence) >= threshold
            ]
        group_metrics = evaluate_custom_metrics(
            gt_by_image, filtered_preds, group_ids, 0.0, iou_threshold
        )
        per_group_rows.append(
            {
                "group": group_name,
                "images": len(group_ids),
                "ground_truth": int(group_metrics["overall"]["ground_truth"]),
                "threshold": float(threshold),
                "true_positives": int(group_metrics["overall"]["true_positives"]),
                "false_positives": int(group_metrics["overall"]["false_positives"]),
                "false_negatives": int(group_metrics["overall"]["false_negatives"]),
                "recall": float(group_metrics["overall"]["recall"]),
                "precision": float(group_metrics["overall"]["precision"]),
                "fp_per_image": float(group_metrics["false_positives_per_image"]),
                "within_budget": bool(
                    group_metrics["false_positives_per_image"] <= fp_budget + 1e-12
                ),
            }
        )

    overall_metrics = evaluate_custom_metrics(
        gt_by_image, filtered_preds, all_image_ids, 0.0, iou_threshold
    )
    precision = float(overall_metrics["overall"]["precision"])
    recall = float(overall_metrics["overall"]["recall"])
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fp_img = float(overall_metrics["false_positives_per_image"])
    by_vis = overall_metrics.get("by_visibility", {})
    max_group_fp = max(row["fp_per_image"] for row in per_group_rows)
    return {
        "method": method,
        "images": len(all_image_ids),
        "ground_truth": int(overall_metrics["overall"]["ground_truth"]),
        "true_positives": int(overall_metrics["overall"]["true_positives"]),
        "false_positives": int(overall_metrics["overall"]["false_positives"]),
        "false_negatives": int(overall_metrics["overall"]["false_negatives"]),
        "recall": recall,
        "precision": precision,
        "F1": f1,
        "fp_per_image": fp_img,
        "within_budget": bool(fp_img <= fp_budget + 1e-12),
        "max_group_fp_per_image": float(max_group_fp),
        "all_groups_within_budget": all(row["within_budget"] for row in per_group_rows),
        "R20": float(by_vis["20"]["recall"]) if "20" in by_vis else None,
        "R40": float(by_vis["40"]["recall"]) if "40" in by_vis else None,
        "per_group": per_group_rows,
    }
