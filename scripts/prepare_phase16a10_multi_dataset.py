#!/usr/bin/env python3
"""Freeze B200 POP/ForestPersonsIR manifests for Phase 16A.10."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from forestpersons.domain_adaptation import deterministic_replay_rows
from forestpersons.multi_dataset_training import (
    assert_disjoint_roles,
    assert_images_readable,
    assert_nested,
    exposure_plan,
    image_and_instance_counts,
    manifest_images,
    nested_prefix,
)
from forestpersons.phase15_datasets import pop_filename_metadata


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pop-root", type=Path, required=True)
    parser.add_argument("--pop-train400", type=Path, required=True)
    parser.add_argument("--pop-train100", type=Path, required=True)
    parser.add_argument("--pop-calibration", type=Path, required=True)
    parser.add_argument("--pop-development", type=Path, required=True)
    parser.add_argument("--pop-test", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-train1000", type=Path, required=True)
    parser.add_argument("--source-replay100", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)

    pop400_payload = json.loads(args.pop_train400.read_text(encoding="utf-8"))
    pop100 = manifest_images(json.loads(args.pop_train100.read_text(encoding="utf-8")))
    pop400 = manifest_images(pop400_payload)
    pop200 = nested_prefix(pop400, args.count)
    assert_nested(pop100, pop200)
    assert_nested(pop200, pop400)

    calibration = manifest_images(json.loads(args.pop_calibration.read_text(encoding="utf-8")))
    development = manifest_images(json.loads(args.pop_development.read_text(encoding="utf-8")))
    protected_test = manifest_images(json.loads(args.pop_test.read_text(encoding="utf-8")))
    assert_disjoint_roles(
        {
            "train": pop200,
            "calibration": calibration,
            "development": development,
            "protected_test": protected_test,
        },
        group_key=lambda row: pop_filename_metadata(str(row["file_name"]))["scene_id"],
    )
    assert_images_readable(args.pop_root, pop200)

    source1000_payload = json.loads(args.source_train1000.read_text(encoding="utf-8"))
    source1000 = manifest_images(source1000_payload)
    source100 = manifest_images(json.loads(args.source_replay100.read_text(encoding="utf-8")))
    source_annotations_payload = json.loads((args.source_root / "annotations" / "train.json").read_text(encoding="utf-8"))
    source200 = deterministic_replay_rows(
        source1000, source_annotations_payload["annotations"], args.count, args.seed
    )
    assert_nested(source100, source200)
    assert_images_readable(args.source_root, source200)
    protected_source_sequences = {"052", "055", "056", "073", "076", "077", "084"}
    source_sequences = Counter(str(row["file_name"]).split("/", 1)[0] for row in source200)
    leaked = sorted(sequence for sequence in source_sequences if sequence[:3] in protected_source_sequences)
    if leaked:
        raise ValueError(f"Protected source sequence leakage: {leaked}")

    pop_annotations_payload = json.loads((args.pop_root / "annotations" / "train.json").read_text(encoding="utf-8"))
    target_manifest = {
        "dataset": "Song et al. POP",
        "role": "phase16a10_target_train200",
        "seed": args.seed,
        "subset_size": len(pop200),
        "source_manifest": str(args.pop_train400.resolve()),
        "source_manifest_sha256": digest(args.pop_train400),
        "images": pop200,
    }
    source_manifest = {
        "dataset": "etri/ForestPersonsIR",
        "role": "phase16a10_source_replay200",
        "seed": args.seed,
        "subset_size": len(source200),
        "source_manifest": str(args.source_train1000.resolve()),
        "source_manifest_sha256": digest(args.source_train1000),
        "protected_sequences": sorted(protected_source_sequences),
        "sequences": dict(sorted(source_sequences.items())),
        "images": source200,
    }
    args.output_root.mkdir(parents=True)
    target_path = args.output_root / "target_train200.json"
    source_path = args.output_root / "source_replay200.json"
    write_json(target_path, target_manifest)
    write_json(source_path, source_manifest)
    audit = {
        "status": "validated",
        "seed": args.seed,
        "budget": "B200",
        "target": image_and_instance_counts(pop200, pop_annotations_payload["annotations"]),
        "source": image_and_instance_counts(source200, source_annotations_payload["annotations"]),
        "source_reference_b100_images": len(source100),
        "target_scenes": dict(sorted(Counter(pop_filename_metadata(str(row["file_name"]))["scene_id"] for row in pop200).items())),
        "source_sequences": dict(sorted(source_sequences.items())),
        "target_only_plan": exposure_plan(source_images=0, target_images=200, epochs=2, gradient_accumulation=4),
        "mixed_plan": exposure_plan(source_images=200, target_images=200, epochs=2, gradient_accumulation=8),
        "protected_roles": {
            "POP": ["F13/F14 calibration200", "F15/F16 development200", "T1/T2/T3 test900"],
            "ForestPersonsIR": ["calibration100 sequence056", "val600 sequences052/073/077", "test1376 sequences055/076/084"],
        },
        "manifests": {
            "target": str(target_path.resolve()),
            "target_sha256": digest(target_path),
            "source": str(source_path.resolve()),
            "source_sha256": digest(source_path),
        },
        "notes": [
            "POP has no compatible visibility annotations.",
            "ForestPersonsIR boxes carry verified visibility and pose metadata.",
            "B200 target-only and mixed arms match target exposure and optimizer steps; mixed processes twice the total images.",
            "Protected evaluations have been historically examined and are not pristine unseen tests.",
        ],
    }
    write_json(args.output_root / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
