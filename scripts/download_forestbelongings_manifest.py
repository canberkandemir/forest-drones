#!/usr/bin/env python3
"""Download and validate only ForestBelongings images named by frozen manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--repository-tree", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repository", default="etri/ForestBelongings")
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    tree = json.loads(args.repository_tree.read_text(encoding="utf-8"))["files"]
    records = []
    for manifest in args.manifest:
        records.extend(
            json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
            if line
        )
    paths = [str(row["file_name"]) for row in records]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate image path across manifests")

    expected_bytes = sum(int(tree[f"images/{path}"]["size"]) for path in paths)
    downloaded_bytes = 0
    for index, row in enumerate(records, 1):
        remote = f"images/{row['file_name']}"
        local = Path(hf_hub_download(
            args.repository, remote, repo_type="dataset", revision=args.revision,
            local_dir=args.output_root,
        ))
        if local.is_symlink() or not local.is_file():
            raise ValueError(f"download is missing or symlinked: {local}")
        expected_size = int(tree[remote]["size"])
        if local.stat().st_size != expected_size:
            raise ValueError(f"size mismatch: {local}")
        with Image.open(local) as image:
            image.verify()
        with Image.open(local) as image:
            if image.size != (int(row["width"]), int(row["height"])):
                raise ValueError(f"dimension mismatch: {local}")
        downloaded_bytes += expected_size
        if index % 50 == 0 or index == len(records):
            print(f"validated {index}/{len(records)}", flush=True)
    if downloaded_bytes != expected_bytes:
        raise AssertionError("downloaded byte total differs from frozen expectation")
    summary = {
        "repository": args.repository,
        "revision": args.revision,
        "images": len(records),
        "bytes": downloaded_bytes,
        "expected_bytes": expected_bytes,
        "all_readable": True,
        "all_dimensions_match": True,
        "symlinks": 0,
        "manifests": [str(path.resolve()) for path in args.manifest],
    }
    (args.output_root / "integrity_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
