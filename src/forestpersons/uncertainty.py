"""Post-hoc uncertainty utilities for fixed object-detector predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .detection import box_iou, greedy_match


@dataclass(frozen=True)
class CandidateLabel:
    true_positive: bool
    duplicate: bool
    best_iou: float
    localization_error: bool | None


def best_overlap(box: list[float], rows: Iterable[dict[str, Any]]) -> tuple[float, dict[str, Any] | None]:
    best_iou = 0.0
    best = None
    for row in rows:
        value = box_iou(box, row["box"])
        if value > best_iou:
            best_iou, best = value, row
    return best_iou, best


def disagreement_features(
    canonical: dict[str, Any],
    views: Iterable[list[dict[str, Any]]],
    *,
    match_iou: float = 0.50,
) -> dict[str, float]:
    """Measure score and geometry disagreement against independently decoded views.

    Missing correspondences are explicit evidence: score zero and IoU zero. This
    avoids silently computing stability only for easy, repeatedly detected boxes.
    """

    scores = [float(canonical["score"])]
    ious: list[float] = []
    support = 0
    view_list = list(views)
    for rows in view_list:
        iou, match = best_overlap(canonical["box"], rows)
        if match is not None and iou >= match_iou:
            support += 1
            scores.append(float(match["score"]))
            ious.append(float(iou))
        else:
            scores.append(0.0)
            ious.append(0.0)
    return {
        "confidence_uncertainty": 1.0 - float(canonical["score"]),
        "score_disagreement": float(np.std(np.asarray(scores, dtype=np.float64))),
        "box_disagreement": 1.0 - float(np.mean(ious)) if ious else 0.0,
        "view_support": float(support / len(view_list)) if view_list else 1.0,
    }


def model_disagreement(
    canonical: dict[str, Any], other_rows: list[dict[str, Any]], *, match_iou: float = 0.50
) -> float:
    iou, _ = best_overlap(canonical["box"], other_rows)
    return 1.0 - iou if iou >= match_iou else 1.0


def label_candidates(
    ground_truth: list[dict[str, Any]], predictions: list[dict[str, Any]], *, iou_threshold: float = 0.50
) -> list[CandidateLabel]:
    """Label one-to-one TPs, duplicate overlaps, and localization errors."""

    ordered = sorted(enumerate(predictions), key=lambda item: float(item[1]["score"]), reverse=True)
    sorted_predictions = [row for _, row in ordered]
    matches, _, matched_pred = greedy_match(ground_truth, sorted_predictions, iou_threshold)
    match_iou = {int(row["prediction_index"]): float(row["iou"]) for row in matches}
    sorted_labels: list[CandidateLabel] = []
    for index, prediction in enumerate(sorted_predictions):
        best_iou = max((box_iou(prediction["box"], gt["box"]) for gt in ground_truth), default=0.0)
        is_tp = index in matched_pred
        iou = match_iou.get(index, best_iou)
        duplicate = not is_tp and best_iou >= iou_threshold
        sorted_labels.append(CandidateLabel(is_tp, duplicate, iou, (iou < 0.75) if is_tp else None))
    labels: list[CandidateLabel | None] = [None] * len(predictions)
    for (original_index, _), label in zip(ordered, sorted_labels, strict=True):
        labels[original_index] = label
    return [label for label in labels if label is not None]


def binary_ranking_metrics(labels: Iterable[int | bool], scores: Iterable[float]) -> dict[str, float | int | None]:
    y = np.asarray(list(labels), dtype=np.int64)
    s = np.asarray(list(scores), dtype=np.float64)
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if len(y) == 0 or positives == 0 or negatives == 0:
        return {"count": int(len(y)), "positives": positives, "AUROC": None, "AUPRC": None}
    order = np.argsort(-s, kind="stable")
    y = y[order]
    sorted_scores = s[order]
    # Evaluate only at score boundaries so tied uncertainty values are not
    # ordered arbitrarily by candidate or image order.
    boundaries = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(y) - 1]
    tp = np.cumsum(y)[boundaries]
    fp = np.cumsum(1 - y)[boundaries]
    recall = tp / positives
    precision = tp / np.maximum(tp + fp, 1)
    # Trapezoidal ROC and step-wise average precision, with explicit origins.
    tpr = np.concatenate(([0.0], recall))
    fpr = np.concatenate(([0.0], fp / negatives))
    auroc = float(np.trapezoid(tpr, fpr))
    previous_recall = np.concatenate(([0.0], recall[:-1]))
    auprc = float(np.sum((recall - previous_recall) * precision))
    return {"count": int(len(y)), "positives": positives, "AUROC": auroc, "AUPRC": auprc}


def risk_coverage(labels: Iterable[int | bool], uncertainty: Iterable[float]) -> dict[str, Any]:
    """FP risk among retained low-uncertainty detections as coverage increases."""

    errors = np.asarray(list(labels), dtype=np.float64)
    values = np.asarray(list(uncertainty), dtype=np.float64)
    if len(errors) == 0:
        return {"AURC": None, "points": []}
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    boundaries = np.r_[np.flatnonzero(np.diff(sorted_values)), len(errors) - 1]
    retained = boundaries + 1
    cumulative = np.cumsum(errors[order])[boundaries] / retained
    coverages = retained / len(errors)
    aurc = float(np.trapezoid(cumulative, coverages))
    points = []
    for target in (0.25, 0.50, 0.75, 1.0):
        eligible = np.flatnonzero(coverages >= target)
        index = int(eligible[0]) if len(eligible) else len(coverages) - 1
        points.append({"coverage": float(coverages[index]), "risk": float(cumulative[index])})
    return {"AURC": aurc, "points": points}


def choose_uncertainty_cutoff(rows: list[dict[str, Any]], *, image_count: int, fp_budget: float) -> dict[str, Any]:
    """Calibration-only cutoff: maximize TP under budget, then minimize FP."""

    if not rows:
        raise ValueError("Cannot calibrate uncertainty cutoff without candidates")
    values = sorted({float(row["uncertainty"]) for row in rows})
    candidates = []
    for cutoff in values:
        kept = [row for row in rows if float(row["uncertainty"]) <= cutoff]
        tp = sum(bool(row["true_positive"]) for row in kept)
        fp = len(kept) - tp
        rate = fp / image_count
        if rate <= fp_budget + 1e-12:
            candidates.append((tp, -fp, cutoff, rate, len(kept)))
    if not candidates:
        return {"cutoff": min(values) - 1e-12, "true_positives": 0, "false_positives": 0, "fp_per_image": 0.0, "kept": 0}
    tp, neg_fp, cutoff, rate, kept = max(candidates)
    return {"cutoff": cutoff, "true_positives": tp, "false_positives": -neg_fp, "fp_per_image": rate, "kept": kept}
