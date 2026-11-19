"""Leakage-safe human review primitives for ForestBelongings candidates."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import uuid
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any


REVIEW_LABELS = frozenset({
    "confirmed_person",
    "confirmed_belonging_false_positive",
    "other_confirmed_false_positive",
    "ambiguous",
    "ignore_crowd",
})
TRAINABLE_LABELS = frozenset({
    "confirmed_person",
    "confirmed_belonging_false_positive",
    "other_confirmed_false_positive",
})
BULK_REVIEW_LABELS = frozenset({
    "confirmed_belonging_false_positive",
    "other_confirmed_false_positive",
    "ambiguous",
})
REVIEW_METHODS = frozenset({
    "individual",
    "individual_correction",
    "individual_legacy",
    "bulk_select_all",
})


def stable_detection_id(
    model_id: str, image_id: int, box: Sequence[float], score: float
) -> str:
    values = [float(value) for value in box]
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError("box must contain four finite coordinates")
    if values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError("box must have positive area")
    payload = {
        "model_id": str(model_id), "image_id": int(image_id),
        "box_xyxy": [round(value, 6) for value in values],
        "score": round(float(score), 8),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    return f"fbdet_{digest}"


def validate_review(review: Mapping[str, Any], case_ids: set[str]) -> dict[str, Any]:
    detection_id = str(review.get("detection_id", ""))
    if detection_id not in case_ids:
        raise ValueError(f"unknown detection_id: {detection_id}")
    label = str(review.get("label", ""))
    if label not in REVIEW_LABELS:
        raise ValueError(f"invalid review label: {label}")
    reviewer = str(review.get("reviewer", "")).strip()
    timestamp = str(review.get("timestamp", "")).strip()
    if not reviewer or not timestamp:
        raise ValueError("reviewer and timestamp are required")
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("timestamp must use ISO 8601") from error
    method = str(review.get("method", "individual_legacy"))
    if method not in REVIEW_METHODS:
        raise ValueError(f"invalid review method: {method}")
    validated = {
        "detection_id": detection_id,
        "label": label,
        "reviewer": reviewer,
        "timestamp": timestamp,
        "notes": str(review.get("notes", "")).strip(),
        "method": method,
    }
    if method == "bulk_select_all":
        operation_id = str(review.get("bulk_operation_id", "")).strip()
        scope_size = int(review.get("bulk_scope_size", 0))
        if not operation_id or scope_size < 1:
            raise ValueError("bulk reviews require operation ID and positive scope size")
        validated.update({
            "bulk_operation_id": operation_id,
            "bulk_scope_size": scope_size,
            "bulk_labeling_method": "select_all_single_confirmation",
        })
    return validated


def build_bulk_reviews(
    detection_ids: Iterable[str], *, label: str, reviewer: str, timestamp: str,
    notes: str = "",
) -> list[dict[str, Any]]:
    """Build one auditable bulk operation without implying per-case inspection."""

    if label not in BULK_REVIEW_LABELS:
        raise ValueError(f"label is not allowed for bulk review: {label}")
    identifiers = list(dict.fromkeys(str(value) for value in detection_ids))
    if not identifiers:
        raise ValueError("bulk review selection is empty")
    operation_id = f"bulk_{uuid.uuid4().hex}"
    return [{
        "detection_id": detection_id,
        "label": label,
        "reviewer": reviewer,
        "timestamp": timestamp,
        "notes": notes,
        "method": "bulk_select_all",
        "bulk_operation_id": operation_id,
        "bulk_scope_size": len(identifiers),
        "bulk_labeling_method": "select_all_single_confirmation",
    } for detection_id in identifiers]


def load_review_cases(path: Path) -> list[dict[str, Any]]:
    """Load a review package and reject incomplete or ambiguous case identity."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("cases"), list):
        raise ValueError("unsupported review-package schema")
    required = {
        "detection_id", "image_id", "model_id", "acquisition_group",
        "box_xyxy", "score", "review_image",
    }
    seen: set[str] = set()
    cases: list[dict[str, Any]] = []
    for raw_case in payload["cases"]:
        missing = required.difference(raw_case)
        if missing:
            raise ValueError(f"review case is missing fields: {sorted(missing)}")
        detection_id = str(raw_case["detection_id"])
        if detection_id in seen:
            raise ValueError(f"duplicate detection_id: {detection_id}")
        seen.add(detection_id)
        expected = stable_detection_id(
            str(raw_case["model_id"]), int(raw_case["image_id"]),
            raw_case["box_xyxy"], float(raw_case["score"]),
        )
        if detection_id != expected:
            raise ValueError(f"unstable detection identity: {detection_id}")
        cases.append(dict(raw_case))
    return cases


class ReviewStore:
    """Atomic JSON review store keyed by stable detection ID."""

    def __init__(self, path: Path, case_ids: Iterable[str]) -> None:
        self.path = path
        self.case_ids = set(case_ids)

    def load(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or not isinstance(payload.get("reviews"), dict):
            raise ValueError("unsupported review-store schema")
        reviews = {}
        for detection_id, review in payload["reviews"].items():
            validated = validate_review(review, self.case_ids)
            if detection_id != validated["detection_id"]:
                raise ValueError("review key does not match detection_id")
            reviews[detection_id] = validated
        return reviews

    def _write(self, reviews: Mapping[str, Mapping[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "reviews": reviews}
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self.path.parent, prefix=f".{self.path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
            Path(temporary_name).replace(self.path)
        except Exception:
            Path(temporary_name).unlink(missing_ok=True)
            raise

    def save_one(
        self, review: Mapping[str, Any], *, allow_overwrite: bool = False
    ) -> dict[str, Any]:
        validated = validate_review(review, self.case_ids)
        reviews = self.load()
        if validated["detection_id"] in reviews and not allow_overwrite:
            raise ValueError("review already exists; explicit overwrite confirmation required")
        reviews[validated["detection_id"]] = validated
        self._write(reviews)
        return validated

    def save_many(
        self, incoming: Iterable[Mapping[str, Any]], *, allow_overwrite: bool = False,
        preserve_identical: bool = False,
    ) -> list[dict[str, Any]]:
        validated = [validate_review(review, self.case_ids) for review in incoming]
        identifiers = [review["detection_id"] for review in validated]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("bulk review contains duplicate detection IDs")
        reviews = self.load()
        collisions = sorted(set(identifiers).intersection(reviews))
        if collisions and not allow_overwrite:
            incoming_by_id = {review["detection_id"]: review for review in validated}
            incompatible = [
                detection_id for detection_id in collisions
                if reviews[detection_id]["label"] != incoming_by_id[detection_id]["label"]
            ]
            if incompatible or not preserve_identical:
                raise ValueError(
                    f"bulk review would overwrite {len(collisions)} existing review(s); "
                    "correct them individually"
                )
            validated = [
                review for review in validated if review["detection_id"] not in collisions
            ]
        reviews.update({review["detection_id"]: review for review in validated})
        self._write(reviews)
        return validated


def validate_group_isolation(assignments: Mapping[str, Iterable[str]]) -> None:
    owners: dict[str, str] = {}
    for split, groups in assignments.items():
        for group in groups:
            previous = owners.setdefault(str(group), str(split))
            if previous != split:
                raise ValueError(f"acquisition group {group!r} appears in {previous} and {split}")


def build_verified_candidate_dataset(
    cases: Iterable[Mapping[str, Any]],
    reviews: Mapping[str, Mapping[str, Any]],
    *,
    protected_evaluation_image_ids: set[int],
    purpose: str,
) -> dict[str, Any]:
    """Build confirmed candidate records while enforcing the Phase 10B holdout."""

    if purpose not in {"qualitative_evaluation", "training", "calibration"}:
        raise ValueError(f"unsupported dataset purpose: {purpose}")
    unique_cases: dict[str, Mapping[str, Any]] = {}
    for case in cases:
        detection_id = str(case["detection_id"])
        if detection_id in unique_cases and dict(unique_cases[detection_id]) != dict(case):
            raise ValueError(f"conflicting duplicate detection: {detection_id}")
        unique_cases[detection_id] = case
    records = []
    excluded = Counter()
    for detection_id, case in unique_cases.items():
        review = reviews.get(detection_id)
        if review is None:
            excluded["unreviewed"] += 1
            continue
        label = str(review["label"])
        if label not in TRAINABLE_LABELS:
            excluded[label] += 1
            continue
        image_id = int(case["image_id"])
        # COCO image IDs are scoped to an official split and may collide across
        # train/val JSON files.  Legacy Phase 10C cases did not record a split,
        # so they deliberately default to protected validation provenance.
        official_split = str(case.get("official_split", "val"))
        if (
            purpose in {"training", "calibration"}
            and official_split == "val"
            and image_id in protected_evaluation_image_ids
        ):
            raise ValueError(
                f"held-out Phase 10B image {image_id} cannot be used for {purpose}"
            )
        records.append({
            "detection_id": detection_id,
            "image_id": image_id,
            "official_split": official_split,
            "model_id": str(case["model_id"]),
            "acquisition_group": str(case["acquisition_group"]),
            "box_xyxy": [float(value) for value in case["box_xyxy"]],
            "score": float(case["score"]),
            "review_label": label,
            "binary_person_label": int(label == "confirmed_person"),
        })
    return {
        "purpose": purpose,
        "records": records,
        "label_counts": dict(Counter(row["review_label"] for row in records)),
        "excluded_counts": dict(excluded),
    }


class LogisticCandidateFilter:
    """Tiny serializable inference-only logistic filter used by future pilots."""

    def __init__(self, weights: Sequence[float], bias: float) -> None:
        self.weights = tuple(float(value) for value in weights)
        self.bias = float(bias)

    def predict_person_probability(self, features: Sequence[float]) -> float:
        values = tuple(float(value) for value in features)
        if len(values) != len(self.weights):
            raise ValueError("feature dimension does not match filter weights")
        logit = self.bias + sum(weight * value for weight, value in zip(self.weights, values))
        if logit >= 0:
            return 1.0 / (1.0 + math.exp(-logit))
        exponential = math.exp(logit)
        return exponential / (1.0 + exponential)


def review_summary(reviews: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(review["label"]) for review in reviews.values())
    return {"reviewed": len(reviews), "label_counts": dict(counts)}
