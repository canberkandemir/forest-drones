"""Deterministic training-only sampling for ForestPersons cached-feature runs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch


VALID_VISIBILITIES = (20, 40, 70, 100)


def annotation_visibility(annotation: dict[str, Any]) -> int | None:
    metadata = annotation.get("metadata", {})
    value = metadata.get("visibility_level")
    if value is None:
        attributes = annotation.get("attributes", {})
        value = attributes.get("visibility_level") if isinstance(attributes, dict) else None
    if value is None:
        value = annotation.get("visibility_level")
    if value is None:
        return None
    visibility = int(value)
    return visibility if visibility in VALID_VISIBILITIES else None


def image_visibility_counts(annotations: Sequence[dict[str, Any]]) -> dict[int, int]:
    counts = Counter(
        visibility
        for annotation in annotations
        if (visibility := annotation_visibility(annotation)) is not None
    )
    return {level: int(counts[level]) for level in VALID_VISIBILITIES if counts[level]}


def visibility_sampling_weight(
    annotations: Sequence[dict[str, Any]],
    weights: dict[int, float],
    missing_weight: float = 1.0,
) -> float:
    """Return the maximum person-level weight for a mixed-visibility image.

    ``max`` deliberately avoids multiplying an image's probability merely
    because it contains several annotated people. Every configured weight must
    be finite and positive.
    """

    if missing_weight <= 0:
        raise ValueError("missing_weight must be positive")
    normalized = {int(level): float(value) for level, value in weights.items()}
    if any(level not in VALID_VISIBILITIES for level in normalized):
        raise ValueError("visibility weights may only target 20/40/70/100")
    if any(not torch.isfinite(torch.tensor(value)) or value <= 0 for value in normalized.values()):
        raise ValueError("visibility weights must be finite and positive")
    levels = image_visibility_counts(annotations)
    return max((normalized.get(level, missing_weight) for level in levels), default=missing_weight)


@dataclass(frozen=True)
class SamplingPlan:
    strategy: str
    weights: torch.Tensor | None
    draws_per_epoch: int
    replacement: bool
    source: dict[str, Any]


def _validate_weights(weights: torch.Tensor, expected: int) -> torch.Tensor:
    values = weights.detach().float().cpu()
    if values.ndim != 1 or values.numel() != expected:
        raise ValueError(f"Expected {expected} sampling weights, found {tuple(values.shape)}")
    if not torch.isfinite(values).all() or bool((values <= 0).any()):
        raise ValueError("Sampling weights must be finite and positive")
    return values


def load_sampling_plan(
    config_path: Path | None,
    samples: Sequence[Any],
    artifact_root: Path,
) -> SamplingPlan:
    if config_path is None:
        return SamplingPlan("uniform", None, len(samples), False, {"strategy": "uniform"})
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    strategy = str(payload.get("strategy", "uniform"))
    draws = int(payload.get("draws_per_epoch", len(samples)))
    if draws <= 0:
        raise ValueError("draws_per_epoch must be positive")
    if strategy == "uniform":
        if draws != len(samples):
            raise ValueError("Uniform baseline must retain one draw per training image")
        return SamplingPlan(strategy, None, draws, False, payload)
    if strategy == "visibility":
        configured = {
            int(level): float(value)
            for level, value in payload["visibility_weights"].items()
        }
        missing = float(payload.get("missing_visibility_weight", 1.0))
        weights = torch.tensor(
            [visibility_sampling_weight(sample.annotations, configured, missing) for sample in samples],
            dtype=torch.float64,
        )
        return SamplingPlan(strategy, _validate_weights(weights, len(samples)), draws, True, payload)
    if strategy == "hard":
        relative = Path(payload["hard_scores"])
        score_path = relative if relative.is_absolute() else artifact_root / relative
        hard = json.loads(score_path.read_text(encoding="utf-8"))
        rows = hard.get("images", hard)
        if not isinstance(rows, list):
            raise ValueError("Hard-score file must contain an images list")
        by_id = {int(row["image_id"]): row for row in rows}
        expected_ids = {int(sample.image_id) for sample in samples}
        if set(by_id) != expected_ids:
            missing = expected_ids.difference(by_id)
            extra = set(by_id).difference(expected_ids)
            raise ValueError(
                f"Hard scores do not exactly match training manifest: missing={len(missing)}, extra={len(extra)}"
            )
        values = []
        for sample in samples:
            row = by_id[int(sample.image_id)]
            if row.get("file_name") != sample.file_name:
                raise ValueError(f"Hard-score filename mismatch for image_id={sample.image_id}")
            values.append(float(row["sampling_weight"]))
        return SamplingPlan(
            strategy,
            _validate_weights(torch.tensor(values, dtype=torch.float64), len(samples)),
            draws,
            True,
            {
                **payload,
                "resolved_hard_scores": str(score_path.resolve()),
                "hard_scores_sha256": hashlib.sha256(score_path.read_bytes()).hexdigest(),
            },
        )
    raise ValueError(f"Unsupported sampling strategy: {strategy}")


def deterministic_epoch_indices(
    length: int,
    seed: int,
    epoch: int,
    plan: SamplingPlan,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed + epoch)
    if plan.strategy == "uniform":
        return torch.randperm(length, generator=generator)
    assert plan.weights is not None
    return torch.multinomial(
        plan.weights,
        plan.draws_per_epoch,
        replacement=plan.replacement,
        generator=generator,
    )


def exposure_statistics(samples: Sequence[Any], indices: Iterable[int]) -> dict[str, Any]:
    image_counts: Counter[int] = Counter()
    annotation_counts: Counter[int] = Counter()
    missing_annotations = 0
    indices_list = [int(index) for index in indices]
    for index in indices_list:
        sample = samples[index]
        levels = image_visibility_counts(sample.annotations)
        for level in levels:
            image_counts[level] += 1
        for level, count in levels.items():
            annotation_counts[level] += count
        missing_annotations += sum(
            annotation_visibility(annotation) is None for annotation in sample.annotations
        )
    return {
        "draws": len(indices_list),
        "unique_images": len(set(indices_list)),
        "image_exposures_by_visibility": {
            str(level): image_counts[level] for level in VALID_VISIBILITIES
        },
        "annotation_exposures_by_visibility": {
            str(level): annotation_counts[level] for level in VALID_VISIBILITIES
        },
        "annotations_with_missing_visibility": missing_annotations,
    }
