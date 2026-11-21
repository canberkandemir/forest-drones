#!/usr/bin/env python3
"""Validate the official Song et al. POP validation/test subsets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forestpersons.phase15_datasets import assert_disjoint_scenes, sha256_file, validate_pop_coco


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = {"val": {"F13", "F14", "F15", "F16"}, "test": {"T1", "T2", "T3"}}
    splits = {}
    for split, scenes in expected.items():
        root = args.dataset_root / split
        coco = json.loads((root / "Annotations" / f"{split}.json").read_text(encoding="utf-8"))
        splits[split] = validate_pop_coco(coco, root / "JPEGImages", expected_scenes=scenes)
        if not splits[split]["valid"]:
            raise RuntimeError(f"POP {split} integrity validation failed")
    assert_disjoint_scenes(splits["val"]["scenes"], splits["test"]["scenes"])
    payload = {
        "dataset": "Song et al. Partially Occluded Person (POP)",
        "official_source": "https://osf.io/kmcva/",
        "archive": str(args.archive.resolve()),
        "archive_bytes": args.archive.stat().st_size,
        "archive_sha256": sha256_file(args.archive),
        "expected_archive_sha256": "14e7c4ddffe6555de1da9033217a7d95981fa1bc63f9cd6a514c348e593741cf",
        "modality": "thermal infrared stored as JPEG",
        "coordinate_system": "native 1280x1024 pixel xywh boxes",
        "visibility_labels": None,
        "scene_disjoint_target_calibration_and_test": True,
        "splits": splits,
    }
    if payload["archive_sha256"] != payload["expected_archive_sha256"]:
        raise RuntimeError("POP archive hash differs from official OSF metadata")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
