#!/usr/bin/env python3
"""Create the missing train3000 prefix and audit the Phase 13 subset family."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forestpersons.phase13_label_efficiency import make_phase13_family


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-100", type=Path, required=True)
    parser.add_argument("--manifest-400", type=Path, required=True)
    parser.add_argument("--manifest-1000", type=Path, required=True)
    parser.add_argument("--manifest-5000", type=Path, required=True)
    parser.add_argument("--output-3000", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    audit = make_phase13_family(
        {100: args.manifest_100, 400: args.manifest_400, 1000: args.manifest_1000},
        args.manifest_5000,
        args.output_3000,
        args.calibration_manifest,
        args.evaluation_manifest,
        args.audit,
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
