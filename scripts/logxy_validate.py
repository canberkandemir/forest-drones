#!/usr/bin/env python3
"""Validate a LogXY environment, configuration, dataset, or checkpoint set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from forestpersons.paths import ProjectPaths, load_json_config
from forestpersons.runtime import DEVICE_HELP, runtime_summary, select_device


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("images"), list):
        return payload["images"]
    if isinstance(payload, dict):
        for key in ("samples", "records", "items"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ValueError(f"Unsupported manifest structure: {path}")


def record_path(record: dict[str, Any]) -> str | None:
    for key in ("path", "image_path", "file_name", "filename", "file"):
        value = record.get(key)
        if value:
            return str(value)
    return None


def record_id(record: dict[str, Any]) -> str | None:
    for key in ("id", "image_id", "sample_id"):
        if record.get(key) is not None:
            return str(record[key])
    return None


def validate_dataset(args: argparse.Namespace) -> dict[str, Any]:
    raw_payload = None
    if args.manifest.suffix.lower() == ".json":
        raw_payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = load_records(args.manifest)
    ids = [value for record in records if (value := record_id(record)) is not None]
    duplicate_ids = sorted(value for value, count in Counter(ids).items() if count > 1)
    missing: list[str] = []
    unreadable: list[str] = []
    for record in records:
        raw = record_path(record)
        if raw is None:
            continue
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = args.dataset_root / candidate
        if not candidate.is_file():
            missing.append(str(candidate))
        elif args.open_images:
            try:
                with Image.open(candidate) as image:
                    image.verify()
            except Exception as error:  # noqa: BLE001 - report corrupt user data
                unreadable.append(f"{candidate}: {error}")
    overlaps: dict[str, dict[str, int]] = {}
    current_ids = set(ids)
    current_paths = {value for row in records if (value := record_path(row)) is not None}
    group_keys = ("acquisition_id", "scene_id", "sequence_id", "group_id")
    current_groups = {
        f"{key}:{row[key]}" for row in records for key in group_keys if row.get(key) is not None
    }
    for other in args.disjoint_from:
        other_rows = load_records(other)
        other_ids = {value for row in other_rows if (value := record_id(row)) is not None}
        other_paths = {value for row in other_rows if (value := record_path(row)) is not None}
        other_groups = {
            f"{key}:{row[key]}" for row in other_rows for key in group_keys if row.get(key) is not None
        }
        overlaps[str(other)] = {
            "image_ids": len(current_ids & other_ids),
            "paths": len(current_paths & other_paths),
            "groups": len(current_groups & other_groups),
        }
    annotation_audit = {
        "annotations": 0,
        "invalid_boxes": 0,
        "unknown_image_ids": 0,
        "duplicate_annotation_ids": 0,
    }
    if isinstance(raw_payload, dict) and isinstance(raw_payload.get("annotations"), list):
        annotations = raw_payload["annotations"]
        annotation_audit["annotations"] = len(annotations)
        known_ids = {str(value) for value in ids}
        annotation_ids = [str(row.get("id")) for row in annotations if row.get("id") is not None]
        annotation_audit["duplicate_annotation_ids"] = sum(
            count - 1 for count in Counter(annotation_ids).values() if count > 1
        )
        for annotation in annotations:
            bbox = annotation.get("bbox")
            try:
                valid_box = (
                    isinstance(bbox, list) and len(bbox) == 4
                    and float(bbox[2]) > 0 and float(bbox[3]) > 0
                )
            except (TypeError, ValueError):
                valid_box = False
            if not valid_box:
                annotation_audit["invalid_boxes"] += 1
            if str(annotation.get("image_id")) not in known_ids:
                annotation_audit["unknown_image_ids"] += 1
    disjoint_failure = any(
        values["paths"] or values["groups"] or (args.strict_id_disjoint and values["image_ids"])
        for values in overlaps.values()
    )
    result = {
        "manifest": str(args.manifest.resolve()),
        "records": len(records),
        "records_with_ids": len(ids),
        "duplicate_ids": duplicate_ids,
        "missing_files": missing,
        "unreadable_files": unreadable,
        "partition_overlap": overlaps,
        "annotation_audit": annotation_audit,
        "valid": (
            not duplicate_ids and not missing and not unreadable and not disjoint_failure
            and not annotation_audit["invalid_boxes"]
            and not annotation_audit["unknown_image_ids"]
            and not annotation_audit["duplicate_annotation_ids"]
        ),
    }
    return result


def validate_checkpoints(args: argparse.Namespace) -> dict[str, Any]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest.get("checkpoints", manifest)
    if not isinstance(entries, list):
        raise ValueError("Checkpoint manifest must contain a 'checkpoints' list")
    tier = getattr(args, "tier", "all")
    if tier == "core":
        entries = [entry for entry in entries if entry.get("tier", "core") == "core"]
    rows = []
    for entry in entries:
        relative = Path(entry["path"])
        path = relative if relative.is_absolute() else args.checkpoint_root / relative
        exists = path.is_file()
        actual = sha256(path) if exists else None
        expected = entry.get("sha256")
        rows.append({
            "id": entry.get("id"), "path": str(path), "tier": entry.get("tier", "core"),
            "exists": exists, "expected_sha256": expected, "actual_sha256": actual,
            "valid": bool(exists and expected and actual == expected),
        })
    return {"tier": tier, "checkpoints": rows, "valid": all(row["valid"] for row in rows)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    env = sub.add_parser("environment", help="Report Python, PyTorch, paths, and selected device")
    env.add_argument("--device", default="auto", help=DEVICE_HELP)
    env.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    config = sub.add_parser("config", help="Load JSON and expand required ${ENV_VAR} values")
    config.add_argument("--config", type=Path, required=True)
    dataset = sub.add_parser("dataset", help="Validate manifest paths and split isolation")
    dataset.add_argument("--dataset-root", type=Path, required=True)
    dataset.add_argument("--manifest", type=Path, required=True)
    dataset.add_argument("--disjoint-from", type=Path, action="append", default=[])
    dataset.add_argument(
        "--strict-id-disjoint", action="store_true",
        help="Treat raw image-ID overlap as failure; use only when IDs are globally unique",
    )
    dataset.add_argument("--open-images", action="store_true")
    checkpoints = sub.add_parser("checkpoints", help="Verify required checkpoint SHA-256 hashes")
    checkpoints.add_argument("--manifest", type=Path, default=Path("configs/checkpoints.json"))
    checkpoints.add_argument("--checkpoint-root", type=Path, required=True)
    checkpoints.add_argument(
        "--tier", choices=("all", "core"), default="all",
        help="Validate all manifest checkpoints or only core reference checkpoints",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "environment":
        import torch
        device = select_device(args.device)
        result = {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "runtime": vars(runtime_summary(device, args.precision)),
            "paths": ProjectPaths.from_environment().as_dict(),
            "torchvision": None,
        }
        try:
            import torchvision
            result["torchvision"] = torchvision.__version__
        except Exception as error:  # noqa: BLE001
            result["torchvision_error"] = str(error)
    elif args.command == "config":
        result = {"config": str(args.config), "value": load_json_config(args.config), "valid": True}
    elif args.command == "dataset":
        result = validate_dataset(args)
    else:
        result = validate_checkpoints(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("valid") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
