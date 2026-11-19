#!/usr/bin/env python3
"""Export confirmed Phase 10C labels with held-out evaluation protection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forestpersons.forestbelongings_review import (
    ReviewStore,
    build_verified_candidate_dataset,
    load_review_cases,
    review_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--protected-manifest", type=Path, required=True)
    parser.add_argument(
        "--purpose", choices=("qualitative_evaluation", "training", "calibration"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = load_review_cases(args.package_dir / "cases.json")
    store = ReviewStore(
        args.package_dir / "reviews.json", [case["detection_id"] for case in cases]
    )
    reviews = store.load()
    protected = {
        int(row["image_id"])
        for row in (
            json.loads(line)
            for line in args.protected_manifest.read_text(encoding="utf-8").splitlines()
            if line
        )
        if row["primary_evaluation_eligible"]
    }
    dataset = build_verified_candidate_dataset(
        cases, reviews, protected_evaluation_image_ids=protected, purpose=args.purpose
    )
    payload = {
        "schema_version": 1,
        "review_summary": review_summary(reviews),
        "verified_dataset": dataset,
        "held_out_protection": {
            "protected_images": len(protected),
            "training_or_calibration_from_protected_images_allowed": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
