"""Integrity and statistical helpers for saved-prediction validation."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_artifact_path(value: str, artifact_root: Path) -> Path:
    expanded = value.replace("$LOGXY_ARTIFACT_ROOT", str(artifact_root))
    path = Path(os.path.expandvars(expanded)).expanduser()
    if not path.is_absolute():
        path = artifact_root / path
    return path.resolve()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_inventory(manifest: dict[str, Any]) -> dict[str, Any]:
    rows = manifest.get("images", [])
    image_ids = [int(row["image_id"]) for row in rows]
    file_names = [str(row["file_name"]) for row in rows]
    folders = [str(row.get("folder") or Path(row["file_name"]).parent) for row in rows]
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Manifest contains duplicate image IDs")
    if len(set(file_names)) != len(file_names):
        raise ValueError("Manifest contains duplicate file names")
    visibility_counts: Counter[int] = Counter()
    for row in rows:
        if row.get("visibility_counts"):
            visibility_counts.update(
                {int(key): int(value) for key, value in row["visibility_counts"].items()}
            )
        else:
            visibility_counts.update(int(value) for value in row.get("visibilities", []))
    return {
        "images": len(rows),
        "image_ids": image_ids,
        "folders": sorted(set(folders)),
        "folder_image_counts": dict(sorted(Counter(folders).items())),
        "manifest_ground_truth": sum(int(row.get("annotation_count", 0)) for row in rows),
        "visibility_counts": dict(sorted(visibility_counts.items())),
    }


def prediction_inventory(rows: list[dict[str, Any]], image_ids: set[int]) -> dict[str, Any]:
    selected = [row for row in rows if int(row["image_id"]) in image_ids]
    covered = {int(row["image_id"]) for row in selected}
    unknown = {int(row["image_id"]) for row in rows} - image_ids
    scores = [float(row["score"]) for row in selected]
    return {
        "predictions": len(selected),
        "covered_images": len(covered),
        "missing_images": sorted(image_ids - covered),
        "unknown_image_ids": sorted(unknown),
        "minimum_score": min(scores) if scores else None,
        "maximum_score": max(scores) if scores else None,
    }


def verify_inputs(config_path: Path, artifact_root: Path) -> dict[str, Any]:
    config = load_json(config_path)
    manifest_path = resolve_artifact_path(config["manifest"], artifact_root)
    if sha256_file(manifest_path) != config["manifest_sha256"]:
        raise ValueError("Manifest SHA-256 mismatch")
    manifest = load_json(manifest_path)
    manifest_stats = manifest_inventory(manifest)
    expected = {
        "images": int(config["expected_images"]),
        "manifest_ground_truth": int(config["expected_ground_truth"]),
        "folders": int(config["expected_folders"]),
    }
    observed = {
        "images": manifest_stats["images"],
        "manifest_ground_truth": manifest_stats["manifest_ground_truth"],
        "folders": len(manifest_stats["folders"]),
    }
    if observed != expected:
        raise ValueError(f"Manifest population mismatch: expected={expected} observed={observed}")

    models: dict[str, Any] = {}
    image_ids = set(manifest_stats["image_ids"])
    for model, spec in config["models"].items():
        path = resolve_artifact_path(spec["predictions"], artifact_root)
        digest = sha256_file(path)
        if digest != spec["prediction_sha256"]:
            raise ValueError(f"Prediction SHA-256 mismatch for {model}")
        inventory = prediction_inventory(load_json(path), image_ids)
        if inventory["predictions"] != int(spec["expected_saved_predictions"]):
            raise ValueError(f"Prediction count mismatch for {model}")
        if inventory["covered_images"] != len(image_ids) or inventory["missing_images"]:
            raise ValueError(f"Prediction image coverage mismatch for {model}")
        if inventory["unknown_image_ids"]:
            raise ValueError(f"Prediction file contains unknown image IDs for {model}")
        if abs(inventory["minimum_score"] - float(spec["expected_minimum_score"])) > 1e-12:
            raise ValueError(f"Minimum prediction score mismatch for {model}")
        models[model] = {"path": str(path), "sha256": digest, **inventory}

    return {
        "phase": config["phase"],
        "config": str(config_path.resolve()),
        "artifact_root": str(artifact_root.resolve()),
        "manifest": {"path": str(manifest_path), "sha256": config["manifest_sha256"], **manifest_stats},
        "models": models,
        "integrity": "PASS",
    }
