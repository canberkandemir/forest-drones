#!/usr/bin/env python3
"""Freeze a deterministic ForestPersonsIR source-replay subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from forestpersons.domain_adaptation import deterministic_replay_rows


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--source-annotations", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    annotations = json.loads(args.source_annotations.read_text(encoding="utf-8"))
    eligible_ids = {int(row["image_id"]) for row in manifest["images"]}
    selected = deterministic_replay_rows(
        manifest["images"], annotations["annotations"], args.count, args.seed,
    )
    selected_ids = {int(row["image_id"]) for row in selected}
    if not selected_ids <= eligible_ids or len(selected_ids) != args.count:
        raise RuntimeError("Replay selection escaped the eligible source manifest")
    missing = [row["file_name"] for row in selected if not (args.source_root / "images" / row["file_name"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing replay images: {missing[:3]}")
    selected_annotations = [
        row for row in annotations["annotations"] if int(row["image_id"]) in selected_ids
    ]
    sequences = Counter(str(row["file_name"]).split("/", 1)[0] for row in selected)
    protected = {"052", "055", "056", "073", "076", "077", "084"}
    leaked = sorted(
        sequence for sequence in sequences if sequence.split("_", 1)[0] in protected
    )
    if leaked:
        raise ValueError(f"Protected source sequences entered replay: {leaked}")
    visibility = Counter(str(row["visibility_level"]) for row in selected_annotations)
    poses = Counter(str(row["pose"]) for row in selected_annotations)
    payload = {
        "dataset": "etri/ForestPersonsIR",
        "role": "phase16a5_1_source_replay",
        "seed": args.seed,
        "subset_size": len(selected),
        "source_manifest": str(args.source_manifest.resolve()),
        "source_manifest_sha256": digest(args.source_manifest),
        "protected_sequences": sorted(protected),
        "sequences": dict(sorted(sequences.items())),
        "visibility_counts": dict(sorted(visibility.items())),
        "pose_counts": dict(sorted(poses.items())),
        "images": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "images"}, indent=2))


if __name__ == "__main__":
    main()
