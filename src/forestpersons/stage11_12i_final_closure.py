"""Stage 11.12I: Final Publication Benchmark, Architecture Selection & Research Closure.

Pure CPU-only consolidation utilities uniting verified archived results across
Stages 11.1-11.12H (extending Stage 11.12E with Stages 11.12F, 11.12G, and 11.12H).

Hard invariants:
  - Zero training, zero inference, zero architecture search.
  - Zero access to protected TEST splits (token-boundary guard).
  - Frozen winner preserved unchanged unless explicitly approved by the researcher.
  - Explicit separation of statistically supported, descriptive, and exploratory evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .stage11_12b_convnext_vits_fusion import assert_stage11_12b_split_allowed, sha256_file

REQUIRED_9_CATEGORIES: tuple[str, ...] = (
    "Standalone RGB",
    "Standalone Thermal",
    "AOS Thermal Multi-View",
    "AOS RGB-Thermal Multi-View",
    "Maximum Recall",
    "Maximum Localization",
    "False-Positive Reduction",
    "Cross-Dataset Generalization",
    "Computational Efficiency",
)

__all__ = [
    "REQUIRED_9_CATEGORIES",
    "assert_stage11_12i_no_test_access",
    "classify_evidence_tier",
    "pareto_mask_max_max",
    "pareto_mask_max_min",
    "sha256_file",
    "verify_workbook_and_checkpoint_chain",
]


def assert_stage11_12i_no_test_access(name: str, scene: str | None = None) -> None:
    """Block protected TEST splits and AOS TEST flights during final closure."""

    assert_stage11_12b_split_allowed(name, scene=scene)


def pareto_mask_max_max(points: Sequence[tuple[float, float]]) -> list[bool]:
    """Return True if (maximize x, maximize y) point is non-dominated."""

    n = len(points)
    out = [True] * n
    for i in range(n):
        xi, yi = points[i]
        for j in range(n):
            if i == j:
                continue
            xj, yj = points[j]
            if (xj >= xi and yj >= yi) and (xj > xi or yj > yi):
                out[i] = False
                break
    return out


def pareto_mask_max_min(points: Sequence[tuple[float, float]]) -> list[bool]:
    """Return True if (maximize x, minimize y) point is non-dominated."""

    n = len(points)
    out = [True] * n
    for i in range(n):
        xi, yi = points[i]
        for j in range(n):
            if i == j:
                continue
            xj, yj = points[j]
            if (xj >= xi and yj <= yi) and (xj > xi or yj < yi):
                out[i] = False
                break
    return out


def classify_evidence_tier(
    p_holm: float | None,
    p_exact: float | None = None,
    *,
    alpha: float = 0.05,
    repeated_dev_split: bool = True,
    is_prespecified: bool = True,
) -> str:
    """Classify a comparison honestly by statistical support and dev-set exposure."""

    if p_holm is None:
        return "descriptive_improvement" if is_prespecified else "exploratory_model_selection"
    holm_ok = float(p_holm) < float(alpha)
    exact_ok = (p_exact is None) or (float(p_exact) < float(alpha))
    if holm_ok and exact_ok:
        return (
            "statistically_supported_exploratory_dev"
            if repeated_dev_split
            else "statistically_supported"
        )
    if holm_ok and not exact_ok:
        return "descriptive_bootstrap_only_exact_ns"
    return "non_significant_or_negative"


def verify_workbook_and_checkpoint_chain(
    art_root: Path,
    workbook_rel_map: Mapping[str, str],
    expected_workbooks: Mapping[str, str],
    checkpoints_spec: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, str], dict[str, str], list[dict[str, Any]]]:
    """Verify SHA-256 integrity of all preserved workbooks and fixed checkpoints."""

    wb_shas: dict[str, str] = {}
    ck_shas: dict[str, str] = {}
    rows: list[dict[str, Any]] = []

    for label, exp in expected_workbooks.items():
        rel = workbook_rel_map[label]
        p = Path(art_root) / rel
        if not p.is_file():
            raise FileNotFoundError(f"Preserved workbook missing: {label} ({p})")
        got = sha256_file(p)
        if got != exp:
            raise RuntimeError(f"Workbook SHA-256 mismatch for {label}: {got} != {exp}")
        wb_shas[label] = got
        rows.append({
            "artifact_type": "preserved_workbook",
            "id": label,
            "role": "byte_identical_preservation",
            "rel_path": rel,
            "expected_sha256": exp,
            "verified_sha256": got,
            "status": "VERIFIED",
        })

    for cid, meta in checkpoints_spec.items():
        rel = meta["rel_path"]
        exp = meta["sha256"]
        p = Path(art_root) / rel
        if not p.is_file():
            raise FileNotFoundError(f"Fixed checkpoint missing: {cid} ({p})")
        got = sha256_file(p)
        if got != exp:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch for {cid}: {got} != {exp}")
        ck_shas[cid] = got
        rows.append({
            "artifact_type": "fixed_checkpoint",
            "id": cid,
            "role": meta.get("role", ""),
            "rel_path": rel,
            "expected_sha256": exp,
            "verified_sha256": got,
            "status": "VERIFIED",
        })

    return wb_shas, ck_shas, rows
