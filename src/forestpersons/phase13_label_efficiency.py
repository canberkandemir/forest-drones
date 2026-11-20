"""Integrity helpers for the Phase 13 nested label-efficiency study."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


PHASE13_BUDGETS = (100, 400, 1000, 3000, 5000)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
        raise ValueError(f"Manifest does not contain an images list: {path}")
    return payload


def image_keys(payload: dict[str, Any]) -> list[str]:
    keys = [str(item["file_name"]) for item in payload["images"]]
    if len(keys) != len(set(keys)):
        raise ValueError("Manifest contains duplicate filenames")
    return keys


def summarize_images(images: list[dict[str, Any]]) -> dict[str, Any]:
    annotation_visibility: Counter[int] = Counter()
    pose_counts: Counter[str] = Counter()
    for item in images:
        annotation_visibility.update(
            {int(key): int(value) for key, value in item["visibility_counts"].items()}
        )
        pose_counts.update(str(value) for value in item.get("poses", []))
    return {
        "images": len(images),
        "persons": sum(int(item["annotation_count"]) for item in images),
        "target_visibility_images": dict(
            sorted(Counter(int(item["target_visibility"]) for item in images).items())
        ),
        "person_visibility": dict(sorted(annotation_visibility.items())),
        "person_pose": dict(sorted(pose_counts.items())),
        "sequence_folders": len({str(item["folder"]) for item in images}),
        "seasons": dict(sorted(Counter(str(item["season"]) for item in images).items())),
    }


def validate_nested_family(manifests: dict[int, dict[str, Any]]) -> None:
    if tuple(sorted(manifests)) != PHASE13_BUDGETS:
        raise ValueError(f"Expected Phase 13 budgets {PHASE13_BUDGETS}")
    previous: list[str] = []
    for budget in PHASE13_BUDGETS:
        keys = image_keys(manifests[budget])
        if len(keys) != budget:
            raise ValueError(f"Budget {budget} contains {len(keys)} images")
        if previous and keys[: len(previous)] != previous:
            raise ValueError(f"Budget {budget} is not an exact nested prefix")
        previous = keys


def validate_isolation(
    train_payload: dict[str, Any],
    calibration_payload: dict[str, Any],
    evaluation_payload: dict[str, Any],
) -> dict[str, int]:
    train = set(image_keys(train_payload))
    calibration = set(image_keys(calibration_payload))
    evaluation = set(image_keys(evaluation_payload))
    overlaps = {
        "train_calibration_images": len(train & calibration),
        "train_evaluation_images": len(train & evaluation),
        "calibration_evaluation_images": len(calibration & evaluation),
    }
    if any(overlaps.values()):
        raise ValueError(f"Image leakage in Phase 13 partitions: {overlaps}")
    return overlaps


def make_phase13_family(
    existing_paths: dict[int, Path],
    full_path: Path,
    output_3000: Path,
    calibration_path: Path,
    evaluation_path: Path,
    audit_path: Path,
) -> dict[str, Any]:
    full = load_manifest(full_path)
    if len(full["images"]) != 5000:
        raise ValueError("Canonical nested pool must contain 5000 images")
    selected = full["images"][:3000]
    output_payload = {
        **{key: value for key, value in full.items() if key not in {"images", "summary"}},
        "selection": {
            **dict(full.get("selection", {})),
            "experiment": "phase13_few_shot_label_efficiency",
            "nested_sizes": list(PHASE13_BUDGETS),
            "prefix_size": 3000,
            "derivation": "Exact first-3000 prefix of the verified nested train5000 manifest.",
        },
        "summary": summarize_images(selected),
        "images": selected,
    }
    if output_3000.exists() or audit_path.exists():
        raise FileExistsError("Refusing to overwrite Phase 13 manifest or audit")
    output_3000.parent.mkdir(parents=True, exist_ok=True)
    output_3000.write_text(json.dumps(output_payload, indent=2) + "\n", encoding="utf-8")

    paths = {**existing_paths, 3000: output_3000, 5000: full_path}
    manifests = {budget: load_manifest(path) for budget, path in paths.items()}
    validate_nested_family(manifests)
    calibration = load_manifest(calibration_path)
    evaluation = load_manifest(evaluation_path)
    isolation = validate_isolation(manifests[5000], calibration, evaluation)
    audit = {
        "phase": 13,
        "budgets": list(PHASE13_BUDGETS),
        "nested_prefixes_verified": True,
        "isolation": isolation,
        "calibration_evaluation_scene_independence": (
            "not claimed; partitions are image-disjoint but known to share scene folders"
        ),
        "manifests": {
            str(budget): {
                "path": str(paths[budget].resolve()),
                "sha256": sha256_file(paths[budget]),
                **summarize_images(manifests[budget]["images"]),
            }
            for budget in PHASE13_BUDGETS
        },
        "calibration": {
            "path": str(calibration_path.resolve()),
            "sha256": sha256_file(calibration_path),
            "images": len(calibration["images"]),
        },
        "evaluation": {
            "path": str(evaluation_path.resolve()),
            "sha256": sha256_file(evaluation_path),
            "images": len(evaluation["images"]),
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
