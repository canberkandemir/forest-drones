#!/usr/bin/env python3
"""Freeze Phase 10D acquisition-disjoint ForestBelongings development manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from forestpersons.forestbelongings import load_coco
from forestpersons.forestbelongings_hard_negative import (
    build_development_records,
    summarize_development_records,
)


DEFAULT_GROUPS = {
    "training": [
        "20260714_forest_am_team1_eo_belongings_spot3",
        "20251130_forest_am_team2_eo_belongings_spot2",
    ],
    "calibration": ["20260710_forest_pm_team1_eo_belongings_spot1"],
    "development_evaluation": ["20260317_forest_pm_team1_eo_belongings_spot4"],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--protected-manifest", type=Path, required=True)
    parser.add_argument("--repository-tree", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")

    train = load_coco(args.train_annotations)
    protected = [
        json.loads(line) for line in args.protected_manifest.read_text().splitlines() if line
    ]
    records = build_development_records(train, protected, DEFAULT_GROUPS)
    summary = summarize_development_records(records, train)
    sizes: dict[str, int] = {}
    if args.repository_tree:
        tree = json.loads(args.repository_tree.read_text())["files"]
        for split, rows in records.items():
            sizes[split] = sum(int(tree[f"images/{row['file_name']}"]["size"]) for row in rows)

    args.output_dir.mkdir(parents=True)
    manifest_hashes = {}
    combined_rows = []
    for split, rows in records.items():
        path = args.output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        manifest_hashes[split] = sha256(path)
        summary[split]["expected_image_bytes"] = sizes.get(split)
        summary[split]["manifest_sha256"] = manifest_hashes[split]
        combined_rows.extend(rows)
    combined_path = args.output_dir / "all_development.jsonl"
    with combined_path.open("w", encoding="utf-8") as handle:
        for row in sorted(combined_rows, key=lambda item: (item["phase10d_partition"], item["file_name"])):
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    payload = {
        "protocol_id": "phase10d_forestbelongings_development_v1_20261119",
        "dataset_revision": "380f4c82be633135bd73dcc477efa928d5738842",
        "train_annotation_sha256": sha256(args.train_annotations),
        "protected_manifest_sha256": sha256(args.protected_manifest),
        "split_groups": DEFAULT_GROUPS,
        "partitions": summary,
        "total_images": sum(len(rows) for rows in records.values()),
        "combined_manifest_sha256": sha256(combined_path),
        "total_expected_image_bytes": sum(sizes.values()) if sizes else None,
        "group_disjoint": True,
        "protected_evaluation_excluded": True,
        "physical_scene_independence_verified": False,
        "limitations": [
            "acquisition groups are conservatively inferred from filenames",
            "physical scene identity is not author-verified",
            "person annotation exhaustiveness is undocumented",
        ],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
