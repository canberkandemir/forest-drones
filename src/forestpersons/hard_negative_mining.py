"""Safety gates for training-time hard-negative mining."""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any, Iterable


CONFIRMED_NEGATIVE_LABELS = {
    "confirmed_belonging_false_positive",
    "other_confirmed_false_positive",
}
EXCLUDED_LABELS = {"confirmed_person", "ambiguous", "ignore_crowd"}


def reviewed_training_negatives(
    cases: Iterable[dict[str, Any]], reviews: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return only independently reviewed negatives from an eligible partition."""

    selected = []
    for case in cases:
        review = reviews.get(str(case["detection_id"]))
        if review is None:
            continue
        label = str(review.get("label"))
        if label in EXCLUDED_LABELS:
            continue
        if label not in CONFIRMED_NEGATIVE_LABELS:
            raise ValueError(f"Unsupported review label {label!r}")
        if case.get("phase10d_partition") != "training":
            raise ValueError("Verified negative is not in the training partition")
        if case.get("eligible_for_filter_training_or_calibration") is False:
            raise ValueError("Protected evaluation case cannot become a training negative")
        selected.append({**case, "review": review})
    return selected


def assert_partition_isolation(
    training_rows: Iterable[dict[str, Any]], protected_rows: Iterable[dict[str, Any]],
) -> None:
    training = list(training_rows); protected = list(protected_rows)
    train_keys = {str(row["sample_key"]) for row in training}
    protected_keys = {str(row.get("sample_key", f"validation:{row['image_id']}")) for row in protected}
    if train_keys & protected_keys:
        raise ValueError("Sample leakage between training and protected evaluation")
    train_groups = {str(row["acquisition_group"]) for row in training}
    protected_groups = {str(row["acquisition_group"]) for row in protected}
    if train_groups & protected_groups:
        raise ValueError("Acquisition leakage between training and protected evaluation")


def summarize_automatic_candidates(rows: Iterable[dict[str, str]]) -> dict[str, Any]:
    rows = list(rows)
    outcomes = Counter(row["outcome"] for row in rows)
    categories = Counter(
        row["belonging_category"] for row in rows
        if row["outcome"] == "belonging_overlap_requires_review"
    )
    scores = [float(row["score"]) for row in rows if row["outcome"] != "person_tp"]
    return {
        "candidates": len(rows),
        "candidate_images": len({row["image_id"] for row in rows}),
        "outcomes": dict(sorted(outcomes.items())),
        "belonging_categories": dict(sorted(categories.items())),
        "uncertain_negative_candidates": outcomes["belonging_overlap_requires_review"] + outcomes["ambiguous_or_other"],
        "score_min": min(scores) if scores else None,
        "score_median": statistics.median(scores) if scores else None,
        "score_max": max(scores) if scores else None,
        "automatic_candidates_are_verified_negatives": False,
    }


def training_gate(verified_negative_count: int, required_minimum: int = 100) -> dict[str, Any]:
    return {
        "verified_negative_count": int(verified_negative_count),
        "required_minimum": int(required_minimum),
        "training_authorized_by_evidence": verified_negative_count >= required_minimum,
        "reason": (
            "sufficient independently reviewed training negatives"
            if verified_negative_count >= required_minimum
            else "insufficient independently reviewed training negatives"
        ),
    }
