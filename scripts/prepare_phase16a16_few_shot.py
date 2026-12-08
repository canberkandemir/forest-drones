#!/usr/bin/env python3
"""Create the protected-partition-clean matched B400 manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forestpersons.phase16a16_few_shot import (
    build_clean_prefix,
    manifest_sha256,
    protected_keys,
    read_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--protected-manifest", type=Path, action="append", required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--monitor-manifest", type=Path)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=400)
    args = parser.parse_args()
    if args.output_manifest.exists() or args.audit_output.exists() or (
        args.monitor_manifest is not None and args.monitor_manifest.exists()
    ):
        raise FileExistsError("Refusing to overwrite Phase 16A.16 protocol artifacts")
    source = read_manifest(args.source_manifest)
    protected_payloads = [read_manifest(path) for path in args.protected_manifest]
    protected = protected_keys(protected_payloads)
    selected, audit = build_clean_prefix(source, protected, args.budget)
    selected_keys = {str(row["file_name"]) for row in selected}
    monitor = [
        row for row in source["images"]
        if str(row["file_name"]) not in protected and str(row["file_name"]) not in selected_keys
    ][:100]
    if args.monitor_manifest is not None and len(monitor) != 100:
        raise ValueError("Unable to construct the independent train-derived monitor100")
    payload = {
        "phase": "16A.16",
        "partition": f"clean_train{args.budget}",
        "source_manifest": str(args.source_manifest.resolve()),
        "source_manifest_sha256": manifest_sha256(args.source_manifest),
        "protected_manifests": [
            {"path": str(path.resolve()), "sha256": manifest_sha256(path)}
            for path in args.protected_manifest
        ],
        "selection": audit["selection_rule"],
        "images": selected,
        "summary": audit,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.monitor_manifest is not None:
        monitor_payload = {
            "phase": "16A.16",
            "partition": "train_derived_monitor100",
            "source_manifest": str(args.source_manifest.resolve()),
            "selection": "next 100 eligible source-order images after clean_train400",
            "images": monitor,
            "summary": {"images": 100, "train_overlap": 0, "protected_overlap": 0},
        }
        args.monitor_manifest.write_text(
            json.dumps(monitor_payload, indent=2) + "\n", encoding="utf-8"
        )
    audit_payload = {
        **audit,
        "output_manifest": str(args.output_manifest.resolve()),
        "output_manifest_sha256": manifest_sha256(args.output_manifest),
        "monitor_manifest": (
            str(args.monitor_manifest.resolve()) if args.monitor_manifest is not None else None
        ),
        "monitor_manifest_sha256": (
            manifest_sha256(args.monitor_manifest) if args.monitor_manifest is not None else None
        ),
        "protected_manifests": payload["protected_manifests"],
    }
    args.audit_output.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit_payload, indent=2))


if __name__ == "__main__":
    main()
