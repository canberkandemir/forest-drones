#!/usr/bin/env python3
"""Prepare immutable POP train/calibration/development/test adaptation roles."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from forestpersons.domain_adaptation import (
    annotation_distribution, assert_role_isolation, nested_scene_balanced_rows,
    select_scene_rows, subset_coco,
)
from forestpersons.phase15_datasets import sha256_file, validate_pop_coco


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def manifest(rows, role, seed):
    return {"dataset": "Song et al. POP", "role": role, "seed": seed, "images": [
        {"image_id": int(row["id"]), "file_name": str(row["file_name"])} for row in rows
    ]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--extracted-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    if sha256_file(args.archive) != "14e7c4ddffe6555de1da9033217a7d95981fa1bc63f9cd6a514c348e593741cf":
        raise RuntimeError("POP archive checksum mismatch")

    with ZipFile(args.archive) as archive:
        train = json.loads(archive.read("POP/train/Annotations/train.json"))
        budgets = nested_scene_balanced_rows(train["images"], (25, 100, 400), args.seed)
        args.output_root.mkdir(parents=True)
        image_root = args.output_root / "images"; image_root.mkdir()
        for row in budgets[400]:
            member = f"POP/train/JPEGImages/{row['file_name']}"
            destination = image_root / str(row["file_name"])
            with archive.open(member) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)

    val_root = args.extracted_root / "val"
    test_root = args.extracted_root / "test"
    val = json.loads((val_root / "Annotations" / "val.json").read_text(encoding="utf-8"))
    test = json.loads((test_root / "Annotations" / "test.json").read_text(encoding="utf-8"))
    calibration = select_scene_rows(val["images"], {"F13", "F14"}, 200, args.seed + 1)
    development = select_scene_rows(val["images"], {"F15", "F16"}, 200, args.seed + 2)
    protected = list(test["images"])
    assert_role_isolation({"train": budgets[400], "calibration": calibration, "development": development, "protected_test": protected})

    train_coco = subset_coco(train, budgets[400])
    write_json(args.output_root / "annotations" / "train.json", train_coco)
    for size, rows in budgets.items():
        write_json(args.output_root / "manifests" / f"train{size}.json", manifest(rows, f"adaptation_train{size}", args.seed))
    write_json(args.output_root / "manifests" / "calibration200.json", manifest(calibration, "target_calibration", args.seed + 1))
    write_json(args.output_root / "manifests" / "development200.json", manifest(development, "target_development", args.seed + 2))
    write_json(args.output_root / "manifests" / "protected_test900.json", manifest(protected, "protected_evaluation", args.seed))

    train_validation = validate_pop_coco(train_coco, image_root, expected_scenes={f"F{i}" for i in range(1, 13)})
    if not train_validation["valid"]:
        raise RuntimeError("Selected POP training data failed validation")
    role_files = {
        "train": [image_root / row["file_name"] for row in budgets[400]],
        "calibration": [val_root / "JPEGImages" / row["file_name"] for row in calibration],
        "development": [val_root / "JPEGImages" / row["file_name"] for row in development],
        "protected_test": [test_root / "JPEGImages" / row["file_name"] for row in protected],
    }
    digest_roles = {}
    for role, paths in role_files.items():
        digest_roles[role] = {sha256_file(path) for path in paths}
    duplicate_roles = []
    names = list(digest_roles)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlap = digest_roles[left] & digest_roles[right]
            if overlap:
                duplicate_roles.append({"left": left, "right": right, "count": len(overlap)})
    if duplicate_roles:
        raise RuntimeError(f"Exact duplicate leakage: {duplicate_roles}")

    intensity = []
    for path in role_files["train"]:
        with Image.open(path) as image:
            low, high = image.convert("L").getextrema(); intensity.append((low, high))
    audit = {
        "status": "validated",
        "archive_sha256": sha256_file(args.archive),
        "seed": args.seed,
        "roles": {
            "train25": annotation_distribution(subset_coco(train, budgets[25])),
            "train100": annotation_distribution(subset_coco(train, budgets[100])),
            "train400": annotation_distribution(train_coco),
            "calibration200": annotation_distribution(subset_coco(val, calibration)),
            "development200": annotation_distribution(subset_coco(val, development)),
            "protected_test900": annotation_distribution(test),
        },
        "scenes": {"train": [f"F{i}" for i in range(1, 13)], "calibration": ["F13", "F14"], "development": ["F15", "F16"], "protected_test": ["T1", "T2", "T3"]},
        "exact_duplicate_leakage": duplicate_roles,
        "training_validation": train_validation,
        "training_intensity_min": min(low for low, _ in intensity),
        "training_intensity_max": max(high for _, high in intensity),
        "manifest_sha256": {path.stem: sha256_file(path) for path in sorted((args.output_root / "manifests").glob("*.json"))},
        "historical_exposure": "POP val F13-F16 and test T1-T3 have been evaluated previously; protected test remains excluded from model and threshold selection.",
    }
    write_json(args.output_root / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
