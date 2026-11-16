#!/usr/bin/env python3
"""Prepare a leakage-clean ISIC 2016 Task 1 genuine-mask manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forestpersons.segmentation.isic2016 import prepare_isic2016


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--calibration-size", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()
    audit = prepare_isic2016(
        args.dataset_root,
        args.manifest,
        args.audit,
        calibration_size=args.calibration_size,
        seed=args.seed,
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
