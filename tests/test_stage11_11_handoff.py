"""Offline CPU-safe regression tests for Stage 11.11 (Claim Traceability & Supervisor Brief)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "docs/publication/stage_11_11"
BRIEF_PATH = STAGE_DIR / "davide_results_brief.md"
TRACE_PATH = STAGE_DIR / "claim_traceability_matrix.csv"
INDEX_PATH = STAGE_DIR / "eaai_grsl_artifact_index.csv"
S1110_SUMMARY = ROOT / "docs/publication/stage_11_10/stage_11_10_summary.json"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_stage_11_11_hygiene_and_no_latex() -> None:
    for p in (BRIEF_PATH, TRACE_PATH, INDEX_PATH):
        assert p.is_file(), p.name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, p.name
        assert "/Users/" not in raw.decode("utf-8"), p.name
    for forbidden in ("*.tex", "*.pdf", "*.pptx", "*.xlsx", "*.png"):
        assert not list(STAGE_DIR.glob(forbidden)), forbidden

    s10 = json.loads(S1110_SUMMARY.read_text(encoding="utf-8"))
    assert s10["protected_test_accessed"] is False
    assert s10["airesq_zip_reopened"] is False
    assert s10["manuscript_writing_started"] is False
    assert len(s10["preserved_workbooks_sha256"]) == 9
    assert s10["workbook_sheets"] == 87


def test_davide_brief_compactness_no_prose_and_exact_table_parity() -> None:
    lines = BRIEF_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 90, f"Brief too long: {len(lines)} lines"
    for line in lines:
        s = line.strip()
        if not s or s.startswith(("#", "-", "|")):
            continue
        assert len(s) <= 120, f"Unexpected prose paragraph line: {s[:80]}"

    mat = {r["model_id"]: r for r in _read_csv(ROOT / "docs/publication/stage_11_10/final_benchmark_matrix.csv")}
    a64 = {
        r["model_id"]: r
        for r in _read_csv(ROOT / "docs/publication/stage_11_8/aos_min_area_sensitivity.csv")
        if r["min_area"] == "64"
    }
    syn = {r["model_id"]: r for r in _read_csv(ROOT / "docs/publication/stage_11_8/synthetic_boundary_summary.csv")}

    label_to_id = {
        "ViT-S/16 Web (16C.7, a64)": "vits16_pseudo_16c7",
        "ViT-S Box-Mask (a64)": "vits16_box_16c7",
        "ViT-L SAT-493M (a64)": "vitl16_sat_11_2",
        "ConvNeXt-Tiny Web (a64)": "convnext_tiny_11_5",
        "DINOvTree-B QT (a64)": "dinovtree_qt_11_4",
        "Arm 0 (NoKD, a64)": "arm0_nodistill_11_6",
        "Arm 1 (Feat KD, a64)": "arm1_feat_kd_11_6",
        "Arm 2 (Ctr KD, a64)": "arm2_ctr_kd_11_7",
    }
    checked = 0
    for line in lines:
        if not line.startswith("| "):
            continue
        parts = [c.strip() for c in line.strip().strip("|").split("|")]
        if parts[0] not in label_to_id:
            continue
        mid = label_to_id[parts[0]]
        m, ao, sb = mat[mid], a64[mid], syn[mid]
        assert parts[1] == ao["FROC25_0425"], mid
        assert parts[2] == m["aos_R25"], mid
        assert parts[3] == m["aos_FP25"], mid
        assert parts[4] == m["aos_empty_FP"], mid
        assert parts[5] == m["ir_R50"], mid
        assert parts[6] == m["ir_F1_50"], mid
        assert parts[7] == m["ir_AP75"], mid
        assert parts[8] == sb["vis_biou_occ0_60"], mid
        assert parts[9] == sb["vis_bf1_occ0_60"], mid
        assert parts[10] == m["pop_zs_R50"], mid
        assert parts[11] == m["pop_zs_FP50"], mid
        checked += 1
    assert checked == 8


def test_traceability_matrix_and_artifact_index() -> None:
    tr = _read_csv(TRACE_PATH)
    assert len(tr) == 34
    assert [r["claim_id"] for r in tr] == [f"C{i:02d}" for i in range(1, 35)]
    # Preserved C01-C16 counts: 7 confirmed / 5 trade-off / 4 downgraded; +C17/C19/C20/C22/C24/C26/C28/C30/C32/C34 (trade-off), +C18/C21/C23/C25/C27/C29/C31/C33 (confirmed)
    assert sum(1 for r in tr[:16] if r["status"] == "confirmed") == 7
    assert sum(1 for r in tr[:16] if r["status"] == "trade-off") == 5
    assert sum(1 for r in tr[:16] if r["status"] == "downgraded") == 4
    assert sum(1 for r in tr if r["status"] == "confirmed") == 15
    assert sum(1 for r in tr if r["status"] == "trade-off") == 15
    assert sum(1 for r in tr if r["status"] == "downgraded") == 4
    for r in tr:
        assert (ROOT / r["source_csv"]).is_file(), (r["claim_id"], r["source_csv"])

    idx = _read_csv(INDEX_PATH)
    assert len(idx) == 21
    grsl = [r for r in idx if r["venue"].startswith("Plan A")]
    eaai = [r for r in idx if r["venue"].startswith("Plan B")]
    assert sum(1 for r in grsl if r["item_type"] == "Table") == 3
    assert sum(1 for r in grsl if r["item_type"] == "Figure") == 4
    assert sum(1 for r in eaai if r["item_type"] == "Table") == 6
    assert sum(1 for r in eaai if r["item_type"] == "Figure") == 8
    for r in idx:
        assert (ROOT / r["repo_csv_path"]).is_file(), r["repo_csv_path"]
