#!/usr/bin/env python3
"""Audit exact and low-distance dHash overlap across Phase 10E datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def load_manifest(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line]
    payload = json.loads(path.read_text())
    return list(payload["images"] if isinstance(payload, dict) else payload)


def fingerprints(root: Path, manifests: list[Path]) -> list[dict]:
    records = []
    seen = set()
    for manifest in manifests:
        for row in load_manifest(manifest):
            relative = str(row["file_name"])
            if relative in seen:
                continue
            seen.add(relative)
            path = root / relative
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as opened:
                gray = opened.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
                pixels = list(gray.getdata())
            bits = 0
            for y in range(8):
                for x in range(8):
                    bits = (bits << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
            records.append({"file_name": relative, "sha256": digest, "dhash64": bits})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forestpersons-root", type=Path, required=True)
    parser.add_argument("--forestpersons-manifest", type=Path, action="append", required=True)
    parser.add_argument("--forestbelongings-root", type=Path, required=True)
    parser.add_argument("--forestbelongings-manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    people = fingerprints(args.forestpersons_root, args.forestpersons_manifest)
    belongings = fingerprints(args.forestbelongings_root, args.forestbelongings_manifest)
    exact = sorted(set(row["sha256"] for row in people) & set(row["sha256"] for row in belongings))
    near = []
    minimum = 64
    for left in people:
        for right in belongings:
            distance = (left["dhash64"] ^ right["dhash64"]).bit_count()
            minimum = min(minimum, distance)
            if distance <= 2:
                near.append({
                    "forestpersons": left["file_name"],
                    "forestbelongings": right["file_name"], "dhash_distance": distance,
                })
    result = {
        "forestpersons_images": len(people),
        "forestbelongings_images": len(belongings),
        "exact_sha256_overlap": len(exact),
        "cross_dataset_dhash_distance_le_2": len(near),
        "minimum_cross_dataset_dhash_distance": minimum,
        "near_pairs": near,
        "limitations": "dHash is a coarse near-duplicate screen, not proof of scene independence",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
