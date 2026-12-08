"""Phase 16A.16 helpers for leakage-safe few-shot completion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def image_key(row: dict[str, Any]) -> str:
    return str(row["file_name"])


def read_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("images"), list):
        raise ValueError(f"Manifest has no images list: {path}")
    keys = [image_key(row) for row in payload["images"]]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Manifest contains duplicate file_name values: {path}")
    return payload


def manifest_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protected_keys(manifests: Iterable[dict[str, Any]]) -> set[str]:
    return {
        image_key(row)
        for manifest in manifests
        for row in manifest["images"]
    }


def build_clean_prefix(
    source: dict[str, Any], protected: set[str], budget: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if budget <= 0:
        raise ValueError("budget must be positive")
    source_rows = source["images"]
    eligible = [row for row in source_rows if image_key(row) not in protected]
    if len(eligible) < budget:
        raise ValueError(f"Only {len(eligible)} eligible images remain for budget {budget}")
    selected = eligible[:budget]
    selected_keys = {image_key(row) for row in selected}
    if selected_keys & protected:
        raise AssertionError("Protected images escaped exclusion")
    return selected, {
        "source_images": len(source_rows),
        "protected_unique_images": len(protected),
        "source_protected_overlap": sum(image_key(row) in protected for row in source_rows),
        "eligible_images": len(eligible),
        "selected_images": len(selected),
        "selected_protected_overlap": 0,
        "selection_rule": "stable source order after exact file_name protected-set exclusion",
    }


def exposure_summary(images: int, epochs: int, gradient_accumulation: int = 1) -> dict[str, int]:
    if min(images, epochs, gradient_accumulation) <= 0:
        raise ValueError("images, epochs and gradient_accumulation must be positive")
    return {
        "unique_images": images,
        "epochs": epochs,
        "image_exposures": images * epochs,
        "optimizer_steps_floor": (images * epochs) // gradient_accumulation,
    }


def compatible_cell(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = ("manifest_sha256", "epochs", "seed", "image_exposures")
    return all(a.get(key) == b.get(key) for key in keys)
