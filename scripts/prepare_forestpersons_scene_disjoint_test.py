#!/usr/bin/env python3
"""Freeze all locally available ForestPersons val images from unused scenes."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def scene(file_name: str) -> str:
    return Path(file_name).parts[0]


def load_images(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("images"), list):
        raise ValueError(f"Manifest lacks images: {path}")
    return data["images"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--prior-eval-manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    annotations_path = args.root / "annotations/val.json"
    coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    train_scenes = {scene(item["file_name"]) for item in load_images(args.train_manifest)}
    prior_names: set[str] = set()
    prior_scenes: set[str] = set()
    for path in args.prior_eval_manifest:
        items = load_images(path)
        prior_names.update(item["file_name"] for item in items)
        prior_scenes.update(scene(item["file_name"]) for item in items)

    # Selection is complete before reading annotations: all available images in
    # scenes absent from both training and previous evaluation are retained.
    selected = []
    for image in coco["images"]:
        file_name = str(image["file_name"])
        if file_name in prior_names:
            continue
        if scene(file_name) in train_scenes or scene(file_name) in prior_scenes:
            continue
        if not (args.root / "images" / file_name).is_file():
            continue
        selected.append(dict(image))
    if not selected:
        raise ValueError("No locally available scene-disjoint validation images")

    selected_ids = {int(item["id"]) for item in selected}
    visibility = Counter()
    annotation_count = 0
    for annotation in coco["annotations"]:
        if int(annotation["image_id"]) in selected_ids:
            annotation_count += 1
            value = annotation.get("attributes", {}).get("visibility_level")
            visibility[str(int(value)) if value is not None else "missing"] += 1
    selected_scenes = sorted({scene(item["file_name"]) for item in selected})
    payload = {
        "source_annotations": str(annotations_path.resolve()),
        "selection": {
            "method": (
                "all locally available official val images whose scene folder is absent "
                "from train1000 and all prior evaluation manifests; GT-independent"
            ),
            "train_manifest": str(args.train_manifest.resolve()),
            "train_manifest_sha256": digest(args.train_manifest),
            "prior_eval_manifests": [
                {"path": str(path.resolve()), "sha256": digest(path)}
                for path in args.prior_eval_manifest
            ],
            "selected_scenes": selected_scenes,
            "scene_count": len(selected_scenes),
            "image_count": len(selected),
            "annotation_count": annotation_count,
            "visibility_counts": dict(sorted(visibility.items())),
            "identity_overlap_with_prior": 0,
            "scene_overlap_with_prior": 0,
            "scene_overlap_with_train": 0,
        },
        "images": [
            {
                "image_id": int(item["id"]),
                "file_name": item["file_name"],
                "width": item.get("width"),
                "height": item.get("height"),
                "scene": scene(item["file_name"]),
            }
            for item in selected
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["selection"], indent=2))


if __name__ == "__main__":
    main()
