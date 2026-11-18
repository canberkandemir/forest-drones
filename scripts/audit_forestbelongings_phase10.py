#!/usr/bin/env python3
"""Build the metadata-only Phase 10 ForestBelongings audit artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from forestpersons.forestbelongings import (  # noqa: E402
    audit_coco,
    build_evaluation_manifest,
    load_coco,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    payloads = {split: load_coco(args.annotations / f"{split}.json") for split in ("train", "val", "test")}
    audits = {split: audit_coco(payload) for split, payload in payloads.items()}
    manifest, manifest_summary = build_evaluation_manifest(payloads["train"], payloads["val"])
    protocol = {
        "protocol_id": "phase10_forestbelongings_metadata_gate_v1_20261117",
        "revision": "380f4c82be633135bd73dcc477efa928d5738842",
        "metadata_only": True,
        "detector_evaluation_executed": False,
        "wandb_runs": [],
        "annotation_sha256": {
            split: sha256(args.annotations / f"{split}.json") for split in payloads
        },
        "audits": audits,
        "evaluation_manifest": manifest_summary,
        "limitations": [
            "image payload is absent",
            "ForestBelongings intended-use authorization is not recorded",
            "person annotation exhaustiveness is unverified",
            "acquisition groups are conservatively inferred from sequence names",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(protocol, indent=2) + "\n")
    with (args.output_dir / "evaluation_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in manifest:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    rows = []
    for split, audit in audits.items():
        for category, count in audit["category_boxes_scored"].items():
            rows.append(
                {
                    "split": split,
                    "category": category,
                    "images_with_category": audit["category_images"].get(category, 0),
                    "scored_boxes": count,
                    "crowd_boxes": audit["category_boxes_crowd"].get(category, 0),
                    "median_area_px2": audit["category_median_area_px2"].get(category),
                }
            )
    with (args.output_dir / "class_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
