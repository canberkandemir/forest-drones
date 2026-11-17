"""Immutable-protocol helpers for ForestPersonsIR generalization evaluation."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    evaluate_coco_style,
    evaluate_custom_metrics,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_id(file_name: str) -> str:
    """Return the official numeric sequence prefix from a relative image path."""

    folder = Path(file_name).parts[0]
    return folder.split("_", 1)[0]


def sequence_eligibility(
    available: Iterable[str],
    training: Iterable[str],
    calibration: Iterable[str],
    validation: Iterable[str],
    previously_evaluated: Iterable[str],
) -> dict[str, Any]:
    groups = {
        "training": set(training),
        "calibration": set(calibration),
        "validation": set(validation),
        "previously_evaluated": set(previously_evaluated),
    }
    assigned = set().union(*groups.values())
    available_set = set(available)
    return {
        **{name: sorted(values) for name, values in groups.items()},
        "available": sorted(available_set),
        "genuinely_untouched": sorted(available_set - assigned),
        "overlap_between_roles": sorted(
            sequence for sequence in assigned
            if sum(sequence in values for values in groups.values()) > 1
        ),
    }


def verify_immutable_file(path: Path, expected_sha256: str) -> None:
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: {observed} != {expected_sha256}")


def protocol_metadata(protocol_id: str | None, protocol_sha256: str | None) -> dict[str, str | None]:
    """Validate and normalize protocol metadata shared by summaries and W&B."""

    if bool(protocol_id) != bool(protocol_sha256):
        raise ValueError("protocol_id and protocol_sha256 must be provided together")
    if protocol_sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", protocol_sha256) is None:
        raise ValueError("protocol_sha256 must be a lowercase SHA-256 digest")
    return {"protocol_id": protocol_id, "protocol_sha256": protocol_sha256}


def evaluate_per_sequence(
    images: list[dict[str, Any]],
    ground_truth: dict[int, list[EvaluationGroundTruth]],
    predictions: dict[int, list[EvaluationPrediction]],
    threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, dict[str, Any]]:
    image_ids_by_sequence: dict[str, list[int]] = defaultdict(list)
    for image in images:
        image_ids_by_sequence[sequence_id(str(image["file_name"]))].append(int(image["id"]))
    output: dict[str, dict[str, Any]] = {}
    for name, image_ids in sorted(image_ids_by_sequence.items()):
        flat_gt = [item for image_id in image_ids for item in ground_truth.get(image_id, [])]
        flat_predictions = [item for image_id in image_ids for item in predictions.get(image_id, [])]
        coco = evaluate_coco_style(flat_gt, flat_predictions, image_ids)
        operating = evaluate_custom_metrics(
            ground_truth, predictions, image_ids, threshold, iou_threshold,
        )
        output[name] = {
            "images": len(image_ids),
            "ground_truth": len(flat_gt),
            "AP": coco["AP"],
            "AP50": coco["AP50"],
            "AP75": coco["AP75"],
            "AR100": coco["AR_by_max_dets"]["100"],
            "operating_point": operating,
        }
    return output


def macro_operating_summary(per_sequence: dict[str, dict[str, Any]]) -> dict[str, float]:
    if not per_sequence:
        raise ValueError("per_sequence must not be empty")
    operating = [row["operating_point"] for row in per_sequence.values()]
    return {
        "sequence_count": float(len(operating)),
        "mean_recall": sum(row["overall"]["recall"] for row in operating) / len(operating),
        "mean_precision": sum(row["overall"]["precision"] for row in operating) / len(operating),
        "mean_fp_per_image": sum(row["false_positives_per_image"] for row in operating) / len(operating),
    }
