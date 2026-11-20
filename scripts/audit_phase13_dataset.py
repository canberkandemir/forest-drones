#!/usr/bin/env python3
"""Audit Phase 13 budgets against authoritative ForestPersons annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from forestpersons import ForestPersonsDataset


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", action="append", required=True, help="BUDGET=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    dataset = ForestPersonsDataset(args.root, split="train")
    by_file = {sample.file_name: sample for sample in dataset.samples}
    rows = []
    previous: list[str] = []
    for spec in args.manifest:
        budget_text, separator, path_text = spec.partition("=")
        if not separator:
            raise ValueError(f"Expected BUDGET=PATH: {spec}")
        budget, path = int(budget_text), Path(path_text)
        items = json.loads(path.read_text(encoding="utf-8"))["images"]
        files = [str(item["file_name"]) for item in items]
        if len(files) != budget or len(files) != len(set(files)):
            raise ValueError(f"Invalid budget manifest: {path}")
        if previous and files[: len(previous)] != previous:
            raise ValueError(f"Non-nested budget: {budget}")
        previous = files
        annotations = []
        for file_name in files:
            annotations.extend(
                annotation
                for annotation in by_file[file_name].annotations
                if annotation.get("metadata", {}).get("visibility_level")
                in {20, 40, 70, 100}
            )
        rows.append(
            {
                "budget": budget,
                "manifest": str(path.resolve()),
                "manifest_sha256": digest(path),
                "images": len(files),
                "person_annotations": len(annotations),
                "visibility": dict(
                    sorted(
                        Counter(
                            int(annotation["metadata"]["visibility_level"])
                            for annotation in annotations
                        ).items()
                    )
                ),
                "pose": dict(
                    sorted(
                        Counter(
                            str(annotation["metadata"].get("pose", "unknown"))
                            for annotation in annotations
                        ).items()
                    )
                ),
                "sequence_folders": len({str(item["folder"]) for item in items}),
            }
        )
    result = {
        "source": "authoritative ForestPersons train annotations loaded by ForestPersonsDataset",
        "nested_prefixes_verified": True,
        "budgets": rows,
        "note": (
            "These authoritative counts supersede stale per-image summary fields in the "
            "historical 2026-10-23 manifests; image membership and hashes are unchanged."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
