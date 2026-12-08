#!/usr/bin/env python3
"""Freeze the Phase 16A.15 train400/calibration100/evaluation200 protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from forestpersons.scene_disjoint import (
    construct_controlled_partitions,
    overlap_matrix,
    stable_digest,
    verified_group,
)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    visibility = Counter(str(int(value)) for row in rows for value in row.get("visibilities", []))
    pose = Counter(str(value) for row in rows for value in row.get("poses", []))
    season = Counter(str(row.get("season", "missing")) for row in rows)
    return {
        "images": len(rows),
        "person_annotations": sum(int(row.get("annotation_count", 0)) for row in rows),
        "groups": len({verified_group(row) for row in rows}),
        "visibility": dict(sorted(visibility.items())),
        "pose": dict(sorted(pose.items())),
        "season_images": dict(sorted(season.items())),
    }


def enrich_person_metadata(
    rows: list[dict[str, Any]], annotation_path: Path
) -> list[dict[str, Any]]:
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    person_categories = {
        int(item["id"]) for item in coco.get("categories", [])
        if str(item.get("name", "")).lower() == "person"
        or str(item.get("supercategory", "")).lower() == "person"
    }
    if not person_categories:
        raise ValueError("No person category in source annotations")
    by_image: dict[int, list[dict[str, Any]]] = {}
    for annotation in coco.get("annotations", []):
        if int(annotation.get("category_id", -1)) in person_categories:
            by_image.setdefault(int(annotation["image_id"]), []).append(annotation)
    enriched = []
    for row in rows:
        annotations = by_image.get(int(row["image_id"]), [])
        item = dict(row)
        item["annotation_count"] = len(annotations)
        item["visibilities"] = [
            int(annotation["attributes"]["visibility_level"])
            for annotation in annotations
            if annotation.get("attributes", {}).get("visibility_level") is not None
        ]
        item["poses"] = [
            str(annotation["attributes"]["pose"])
            for annotation in annotations
            if annotation.get("attributes", {}).get("pose")
        ]
        enriched.append(item)
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument(
        "--required-cache-root", type=Path, action="append", default=[],
        help="Restrict eligibility to images with an .npz in every supplied cache root",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--evaluation-groups", type=int, default=20)
    parser.add_argument("--overlap-train-per-group", type=int, default=20)
    parser.add_argument("--evaluation-per-group", type=int, default=10)
    parser.add_argument("--calibration-groups", type=int, default=10)
    parser.add_argument("--calibration-per-group", type=int, default=10)
    parser.add_argument("--disjoint-train-groups", type=int, default=20)
    parser.add_argument("--disjoint-train-per-group", type=int, default=20)
    parser.add_argument("--balance-trials", type=int, default=2000)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    source_items = enrich_person_metadata(source["images"], args.annotations)
    if args.required_cache_root:
        source_items = [
            item for item in source_items
            if all(
                (cache_root / Path(item["file_name"]).with_suffix(".npz")).is_file()
                for cache_root in args.required_cache_root
            )
        ]
    protocol = construct_controlled_partitions(
        source_items,
        seed=args.seed,
        evaluation_groups=args.evaluation_groups,
        overlap_train_per_group=args.overlap_train_per_group,
        evaluation_per_group=args.evaluation_per_group,
        calibration_groups=args.calibration_groups,
        calibration_per_group=args.calibration_per_group,
        disjoint_train_groups=args.disjoint_train_groups,
        disjoint_train_per_group=args.disjoint_train_per_group,
        balance_trials=args.balance_trials,
    )
    args.output_dir.mkdir(parents=True)

    all_rows = [row for rows in protocol["partitions"].values() for row in rows]
    missing = [row["file_name"] for row in all_rows if not (args.image_root / row["file_name"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} selected images; first={missing[0]}")
    hashes: dict[str, list[str]] = {}
    for row in all_rows:
        digest = file_sha(args.image_root / row["file_name"])
        hashes.setdefault(digest, []).append(row["file_name"])
    exact_duplicates = [files for files in hashes.values() if len(files) > 1]
    if exact_duplicates:
        raise ValueError(f"Exact-byte duplicates cross the controlled protocol: {exact_duplicates[:3]}")

    manifest_paths = {}
    for name, rows in protocol["partitions"].items():
        payload = {
            "phase": "16A.15",
            "partition": name,
            "source_manifest": str(args.source_manifest.resolve()),
            "source_manifest_sha256": file_sha(args.source_manifest),
            "selection_seed": args.seed,
            "group_definition": protocol["group_definition"],
            "partition_digest": protocol["partition_digest"],
            "groups": protocol["groups"][name],
            "summary": summary(rows),
            "images": rows,
        }
        path = args.output_dir / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        manifest_paths[name] = {"path": str(path), "sha256": file_sha(path)}

    overlaps = overlap_matrix(protocol["partitions"])
    with (args.output_dir / "overlap_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(overlaps[0]))
        writer.writeheader(); writer.writerows(overlaps)
    audit = {
        "phase": "16A.15",
        "status": "frozen_before_training",
        "source_manifest": str(args.source_manifest.resolve()),
        "source_annotations": str(args.annotations.resolve()),
        "source_annotations_sha256": file_sha(args.annotations),
        "source_manifest_images": len(source["images"]),
        "eligible_cached_images": len(source_items),
        "source_groups": len({verified_group(row) for row in source_items}),
        "required_cache_roots": [str(path.resolve()) for path in args.required_cache_root],
        "group_definition": protocol["group_definition"],
        "selection_seed": args.seed,
        "balance_score": protocol["balance_score"],
        "partition_digest": protocol["partition_digest"],
        "manifests": manifest_paths,
        "summaries": {name: summary(rows) for name, rows in protocol["partitions"].items()},
        "overlap_matrix": overlaps,
        "exact_hash_duplicates": 0,
        "hash_scope": "selected 1100 images only; hashes remain local and are not logged to W&B",
        "limitations": [
            "sequence folder is the strongest verified grouping unit, not a person identity or guaranteed physical site",
            "image-disjoint arm intentionally shares sequence folders with locked evaluation",
            "all images come from historically available train5000 and are not globally unseen to the research project",
            "DINOv3 pretraining exposure is not fully knowable",
        ],
    }
    (args.output_dir / "partition_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output_dir), "summaries": audit["summaries"]}, indent=2))


if __name__ == "__main__":
    main()
