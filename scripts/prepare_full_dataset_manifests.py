#!/usr/bin/env python3
"""Generate split-preserving full-dataset manifests for LogXY cluster workflows.

Strictly preserves official dataset splits: never merges training, calibration,
validation, and test partitions into a single training dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def group_key_for_image(record: dict[str, Any], dataset: str) -> str:
    if record.get("sequence_id"):
        return str(record["sequence_id"])
    file_name = str(record["file_name"])
    parent = Path(file_name).parent.name
    if parent:
        return parent
    if dataset == "pop":
        return file_name.split("_", 1)[0]
    return Path(file_name).stem


def build_manifest(
    dataset_name: str,
    role: str,
    source_split: str,
    rows: list[dict[str, Any]],
    *,
    dataset_kind: str,
    seed: int,
) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda r: (str(r["file_name"]), int(r["id"])))
    groups = sorted({group_key_for_image(r, dataset_kind) for r in ordered})
    return {
        "dataset": dataset_name,
        "role": role,
        "official_source_split": source_split,
        "seed": seed,
        "count": len(ordered),
        "groups": groups,
        "images": [
            {
                "image_id": int(r["id"]),
                "file_name": str(r["file_name"]),
                "width": int(r["width"]) if r.get("width") is not None else None,
                "height": int(r["height"]) if r.get("height") is not None else None,
                "group_id": group_key_for_image(r, dataset_kind),
            }
            for r in ordered
        ],
    }


def split_groups_disjoint(
    rows: list[dict[str, Any]],
    *,
    dataset_kind: str,
    calibration_groups: list[str] | None,
    calibration_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[group_key_for_image(row, dataset_kind)].append(row)
    all_groups = sorted(by_group)
    if len(all_groups) < 2:
        raise ValueError(
            f"Need at least 2 distinct scene/sequence groups to carve a disjoint calibration split, found {all_groups}"
        )

    if calibration_groups:
        requested = set(calibration_groups)
        missing = requested - set(all_groups)
        if missing:
            raise ValueError(f"Requested calibration groups not found in train split: {sorted(missing)}")
        cal_group_set = requested
    else:
        rng = random.Random(seed)
        shuffled = list(all_groups)
        rng.shuffle(shuffled)
        target_images = max(1, int(round(len(rows) * calibration_fraction)))
        cal_group_set = set()
        acc = 0
        for grp in shuffled:
            if len(cal_group_set) + 1 >= len(all_groups):
                break
            cal_group_set.add(grp)
            acc += len(by_group[grp])
            if acc >= target_images:
                break

    train_rows = [r for g in all_groups if g not in cal_group_set for r in by_group[g]]
    cal_rows = [r for g in all_groups if g in cal_group_set for r in by_group[g]]
    if not train_rows or not cal_rows:
        raise ValueError("Disjoint train/calibration split produced an empty partition")
    return train_rows, cal_rows


def verify_zero_overlap(manifests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    names = list(manifests)
    checks: dict[str, dict[str, int]] = {}
    for i, left in enumerate(names):
        left_files = {row["file_name"] for row in manifests[left]["images"]}
        left_groups = set(manifests[left]["groups"])
        for right in names[i + 1 :]:
            right_files = {row["file_name"] for row in manifests[right]["images"]}
            right_groups = set(manifests[right]["groups"])
            file_overlap = len(left_files & right_files)
            group_overlap = len(left_groups & right_groups)
            checks[f"{left}_vs_{right}"] = {
                "shared_files": file_overlap,
                "shared_groups": group_overlap,
            }
            if file_overlap > 0:
                raise ValueError(f"File overlap between {left} and {right}: {file_overlap}")
    return checks


def prepare_forestpersons(args: argparse.Namespace) -> dict[str, Any]:
    ann_root = args.dataset_root / "annotations"
    train_coco = json.loads((ann_root / "train.json").read_text(encoding="utf-8"))
    val_coco = json.loads((ann_root / "val.json").read_text(encoding="utf-8"))
    test_path = ann_root / "test.json"
    test_coco = json.loads(test_path.read_text(encoding="utf-8")) if test_path.is_file() else None

    train_core, cal_rows = split_groups_disjoint(
        train_coco["images"],
        dataset_kind="forestpersons",
        calibration_groups=args.calibration_groups,
        calibration_fraction=args.calibration_fraction,
        seed=args.seed,
    )
    manifests = {
        "train_full_core": build_manifest("etri/ForestPersons", "train_core", "train", train_core, dataset_kind="forestpersons", seed=args.seed),
        "calibration_disjoint": build_manifest("etri/ForestPersons", "calibration", "train", cal_rows, dataset_kind="forestpersons", seed=args.seed),
        "val_official": build_manifest("etri/ForestPersons", "val", "val", val_coco["images"], dataset_kind="forestpersons", seed=args.seed),
    }
    if test_coco is not None:
        manifests["test_official"] = build_manifest(
            "etri/ForestPersons", "test", "test", test_coco["images"], dataset_kind="forestpersons", seed=args.seed
        )
    return manifests


def prepare_forestpersons_ir(args: argparse.Namespace) -> dict[str, Any]:
    ann_root = args.dataset_root / "annotations"
    train_coco = json.loads((ann_root / "train.json").read_text(encoding="utf-8"))
    val_coco = json.loads((ann_root / "val.json").read_text(encoding="utf-8"))
    test_path = ann_root / "test.json"
    test_coco = json.loads(test_path.read_text(encoding="utf-8")) if test_path.is_file() else None

    # Preserve official thermal camera-null rows if camera field is present
    def thermal_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        filtered = [r for r in rows if r.get("camera") is None]
        return filtered if filtered else rows

    cal_groups = args.calibration_groups or ["056_FPV_Person_summer_forest"]
    train_rows = thermal_only(train_coco["images"])
    available_groups = {group_key_for_image(r, "forestpersons_ir") for r in train_rows}
    resolved_cal_groups = cal_groups if set(cal_groups).issubset(available_groups) else None

    train_core, cal_rows = split_groups_disjoint(
        train_rows,
        dataset_kind="forestpersons_ir",
        calibration_groups=resolved_cal_groups,
        calibration_fraction=args.calibration_fraction,
        seed=args.seed,
    )
    manifests = {
        "train_full_core": build_manifest("etri/ForestPersonsIR", "train_core", "train", train_core, dataset_kind="forestpersons_ir", seed=args.seed),
        "calibration_disjoint": build_manifest("etri/ForestPersonsIR", "calibration", "train", cal_rows, dataset_kind="forestpersons_ir", seed=args.seed),
        "val_official": build_manifest("etri/ForestPersonsIR", "val", "val", thermal_only(val_coco["images"]), dataset_kind="forestpersons_ir", seed=args.seed),
    }
    if test_coco is not None:
        manifests["test_official"] = build_manifest(
            "etri/ForestPersonsIR", "test", "test", thermal_only(test_coco["images"]), dataset_kind="forestpersons_ir", seed=args.seed
        )
    return manifests


def prepare_pop(args: argparse.Namespace) -> dict[str, Any]:
    train_coco = json.loads((args.dataset_root / "train/Annotations/train.json").read_text(encoding="utf-8"))
    val_coco = json.loads((args.dataset_root / "val/Annotations/val.json").read_text(encoding="utf-8"))
    test_coco = json.loads((args.dataset_root / "test/Annotations/test.json").read_text(encoding="utf-8"))

    cal_rows = [r for r in val_coco["images"] if group_key_for_image(r, "pop") in {"F13", "F14"}]
    dev_rows = [r for r in val_coco["images"] if group_key_for_image(r, "pop") in {"F15", "F16"}]
    if not cal_rows or not dev_rows:
        cal_rows, dev_rows = split_groups_disjoint(
            val_coco["images"],
            dataset_kind="pop",
            calibration_groups=args.calibration_groups,
            calibration_fraction=0.5,
            seed=args.seed,
        )

    return {
        "train_full_official": build_manifest("Song et al. POP", "train", "train", train_coco["images"], dataset_kind="pop", seed=args.seed),
        "calibration_full_f13_f14": build_manifest("Song et al. POP", "calibration", "val", cal_rows, dataset_kind="pop", seed=args.seed),
        "development_full_f15_f16": build_manifest("Song et al. POP", "development", "val", dev_rows, dataset_kind="pop", seed=args.seed),
        "protected_test_full_t1_t3": build_manifest("Song et al. POP", "protected_test", "test", test_coco["images"], dataset_kind="pop", seed=args.seed),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("forestpersons", "forestpersons_ir", "pop"), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root containing official COCO annotations")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write generated manifests and audit JSON")
    parser.add_argument(
        "--calibration-groups", nargs="+", default=None,
        help="Optional explicit scene/sequence group IDs reserved for calibration from official train",
    )
    parser.add_argument(
        "--calibration-fraction", type=float, default=0.05,
        help="Target group-disjoint calibration fraction carved from official train when --calibration-groups is omitted",
    )
    parser.add_argument("--seed", type=int, default=20261210)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty {args.output_dir}")
    if args.dataset == "forestpersons":
        manifests = prepare_forestpersons(args)
    elif args.dataset == "forestpersons_ir":
        manifests = prepare_forestpersons_ir(args)
    else:
        manifests = prepare_pop(args)

    overlaps = verify_zero_overlap(manifests)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict[str, Any]] = {}
    for name, payload in manifests.items():
        path = args.output_dir / f"{name}.json"
        write_json(path, payload)
        written[name] = {
            "path": str(path.resolve()),
            "count": payload["count"],
            "groups": len(payload["groups"]),
            "official_source_split": payload["official_source_split"],
            "sha256": sha256_file(path),
        }
    audit = {
        "dataset": args.dataset,
        "dataset_root": str(args.dataset_root.resolve()),
        "seed": args.seed,
        "official_splits_preserved": True,
        "manifests": written,
        "overlap_audit": overlaps,
    }
    write_json(args.output_dir / "manifest_audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
