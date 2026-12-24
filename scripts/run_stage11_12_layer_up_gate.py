#!/usr/bin/env python3
"""Isolated Stage 11.12 promotion gate for Davide's optional 'layer-up' KD run.

Evaluates a candidate Thermal->AOS distillation summary JSON against frozen Stage 11.10
baselines (ViT-S/16 Web 16C.7, Arm 0, Arm 1, Arm 2) using strict FP-budget, empty-scene,
IR non-inferiority, and Holm-Bonferroni significance gates. Never accesses TEST splits.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GATE_CONFIG = _REPO_ROOT / "docs/publication/stage_11_12/distillation_layer_up_gate.json"


def evaluate_layer_up_candidate(candidate: dict[str, Any], gate_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return promotion decision and itemized checks without mutating frozen artifacts."""
    refs = gate_cfg["reference_baselines"]
    crit = gate_cfg["promotion_criteria"]

    # Hard forbidden-split check using token boundaries so "F1" blocks F1 without blocking F10
    splits_used = [str(s) for s in candidate.get("splits_used", [])]
    forbidden_hits = [
        s
        for s in splits_used
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(f.lower())}(?![a-z0-9])", s.lower())
            for f in gate_cfg["forbidden_splits"]
        )
    ]
    checks = {
        "no_forbidden_splits": len(forbidden_hits) == 0,
        "aos_fp25_within_budget": float(candidate["aos_fp25_a64"]) <= float(crit["max_aos_fp25"]),
        "aos_empty_fp_within_budget": float(candidate["aos_empty_fp"]) <= float(crit["max_aos_empty_fp"]),
        "beats_winner_aos_r25": float(candidate["aos_r25_a64"]) > float(refs["aos_r25_a64"]),
        "holm_significant": (not crit["require_holm_p_lt_05"]) or (float(candidate["p_holm_vs_winner"]) < 0.05),
        "multiseed_sufficient": int(candidate.get("n_seeds", 1)) >= int(crit["min_seeds"]),
        "ir_r50_non_inferior": (float(candidate["ir_r50_a64"]) - float(refs["ir_r50_a64"])) >= float(crit["require_ir_r50_non_inferiority_margin"]),
    }
    promoted = all(checks.values())
    return {
        "candidate_id": str(candidate.get("candidate_id", "unknown")),
        "promoted_over_frozen_winner": promoted,
        "decision": "PROMOTE_CANDIDATE" if promoted else "KEEP_FROZEN_WINNER_VITS16_16C7",
        "forbidden_split_hits": forbidden_hits,
        "checks": checks,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gate-config", type=Path, default=DEFAULT_GATE_CONFIG)
    p.add_argument("--candidate-json", type=Path, default=None)
    args = p.parse_args()

    gate_cfg = json.loads(args.gate_config.read_text(encoding="utf-8"))
    if args.candidate_json is None:
        print(json.dumps({"status": gate_cfg["status"], "decision": "KEEP_FROZEN_WINNER_VITS16_16C7", "reason": "No candidate run JSON provided yet."}, indent=2))
        return
    cand = json.loads(args.candidate_json.read_text(encoding="utf-8"))
    print(json.dumps(evaluate_layer_up_candidate(cand, gate_cfg), indent=2))


if __name__ == "__main__":
    main()
