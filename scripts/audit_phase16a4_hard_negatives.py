#!/usr/bin/env python3
"""Audit whether Phase 16A.4 has defensible training-time negatives."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from forestpersons.hard_negative_mining import (
    assert_partition_isolation,
    reviewed_training_negatives,
    summarize_automatic_candidates,
    training_gate,
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-manifest", type=Path, required=True)
    parser.add_argument("--training-cases", type=Path, required=True)
    parser.add_argument("--training-reviews", type=Path, required=True)
    parser.add_argument("--protected-cases", type=Path, required=True)
    parser.add_argument("--protected-reviews", type=Path, required=True)
    parser.add_argument("--frozen-attributions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = load_jsonl(args.development_manifest)
    training_manifest = [row for row in manifest if row["phase10d_partition"] == "training"]
    training_cases = json.loads(args.training_cases.read_text(encoding="utf-8"))["cases"]
    training_reviews = json.loads(args.training_reviews.read_text(encoding="utf-8"))["reviews"]
    protected_cases = json.loads(args.protected_cases.read_text(encoding="utf-8"))["cases"]
    protected_reviews = json.loads(args.protected_reviews.read_text(encoding="utf-8"))["reviews"]
    protected_rows = [
        {"sample_key": f"validation:{row['image_id']}", "image_id": row["image_id"],
         "acquisition_group": row["acquisition_group"]}
        for row in protected_cases
    ]
    assert_partition_isolation(training_manifest, protected_rows)

    verified = reviewed_training_negatives(training_cases, training_reviews)
    protected_verified = sum(
        1 for case in protected_cases
        if protected_reviews.get(case["detection_id"], {}).get("label") in {
            "confirmed_belonging_false_positive", "other_confirmed_false_positive"
        }
    )
    training_ids = {int(row["image_id"]) for row in training_manifest}
    with args.frozen_attributions.open(encoding="utf-8", newline="") as handle:
        automatic = [row for row in csv.DictReader(handle) if int(row["image_id"]) in training_ids]
    summary = summarize_automatic_candidates(automatic)
    result = {
        "phase": "16A.4",
        "status": "BLOCKED_UNSUPPORTED_NEGATIVE_LABELS",
        "training_partition": {
            "images": len(training_manifest),
            "acquisition_groups": sorted({row["acquisition_group"] for row in training_manifest}),
            "review_package_cases": len(training_cases),
            "human_reviewed_cases": len(training_reviews),
            "verified_negative_regions": len(verified),
        },
        "canonical_frozen_mining_at_source_threshold": summary,
        "protected_phase10c": {
            "reviewed_cases": len(protected_reviews),
            "confirmed_false_positives": protected_verified,
            "eligible_for_training_or_calibration": False,
        },
        "gate": training_gate(len(verified), 100),
        "executed_training_arms": [],
        "unexecuted_arms": ["A_matched_control", "B_random_verified", "C_mined_verified", "D_category_balanced_verified"],
        "wandb_runs": [],
    }
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
