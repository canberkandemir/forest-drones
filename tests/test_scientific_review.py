"""Public repository checks for Stage 10.7 scientific and technical report review."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "reports/review"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_review_summary_and_no_private_archives() -> None:
    summary = json.loads((REVIEW / "review_audit_summary.json").read_text())
    assert summary["stage"] == "10.7"
    assert summary["status"] == "verified"
    assert summary["workbook_sheets"] == 116
    assert summary["broken_relative_markdown_links"] == 0
    assert summary["canonical_bibliography_entries"] == len(
        _read_csv(ROOT / "docs/literature/literature_inventory.csv")
    )
    for rebuild in summary["independent_rebuilds"]:
        assert rebuild["rebuilt_exact_matches"] == rebuild["expected_pages"]
        assert rebuild["latex_warnings"] == 0
        assert rebuild["validator_passed"] is True
    assert not list(REVIEW.rglob("*.pdf"))
    assert not list(REVIEW.rglob("*.zip"))


def test_cross_document_checks_match_sources() -> None:
    rows = _read_csv(REVIEW / "cross_document_checks.csv")
    assert len(rows) == 29
    for row in rows:
        src = ROOT / row["source_file"]
        assert src.is_file(), row["source_file"]
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        assert digest == row["source_sha256"], row["check_id"]
        if src.suffix == ".csv":
            raw = _read_csv(src)[int(row["source_row"]) - 2]
            norm = {k.lower(): v for k, v in raw.items()}
            assert Decimal(norm[row["source_field"].lower()]) == Decimal(
                row["source_value"]
            ), row["check_id"]


def test_markdown_relative_links_and_showcase_urls() -> None:
    md_files = [
        ROOT / "README.md",
        *sorted((ROOT / "docs/showcase").glob("*.md")),
        *sorted((ROOT / "reports").rglob("*.md")),
    ]
    for md in md_files:
        text = md.read_text()
        for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            target = match.group(1).split("#")[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            assert (md.parent / target).resolve().exists(), (
                md.relative_to(ROOT).as_posix(),
                target,
            )

    bib_rows = _read_csv(ROOT / "docs/literature/literature_inventory.csv")
    known_urls = {
        *(
            f"https://doi.org/{row['doi']}"
            for row in bib_rows
            if row.get("doi")
        ),
        *(row["url"] for row in bib_rows if row.get("url")),
    }
    ref_urls = re.findall(
        r"https?://[^\s)]+", (ROOT / "docs/showcase/references.md").read_text()
    )
    assert len(ref_urls) == 15
    assert set(ref_urls) <= known_urls


def test_showcase_selected_profile_numbers_match_metrics() -> None:
    bm = (ROOT / "docs/showcase/benchmark_results.md").read_text()
    readme = (ROOT / "README.md").read_text()
    metrics = {
        r["result_id"]: r
        for r in _read_csv(ROOT / "docs/report_preparation/report_ready_metrics.csv")
    }
    assert Decimal(metrics["mr24_sar_all_families#2"]["R50"]).quantize(Decimal("0.0001")) == Decimal("0.9062")
    assert "90.62%" in readme and "90.62%" in bm
    assert "99.83%" in readme and "99.83%" in bm
    assert "99.48%" in readme and "99.48%" in bm
    assert "98.83%" in readme and "98.83%" in bm
    assert "90.80%" in readme and "90.80%" in bm and "over budget" in readme
    assert "77.78%" in readme and "77.78%" in bm


def test_presentation_summary_and_no_private_binaries() -> None:
    pres_dir = ROOT / "reports/presentation"
    summary = json.loads((pres_dir / "presentation_summary.json").read_text())
    assert summary["stage"] == "10.8"
    assert summary["speaker_notes_included"] is False
    assert summary["slides"] == 18
    assert summary["independent_render_matches"] == 18
    assert summary["latex_warnings"] == 0
    assert summary["workbook_sheets"] == 116
    for ext in ("*.pdf", "*.pptx", "*.zip"):
        assert not list(pres_dir.rglob(ext))


def test_repository_cleanup_hygiene() -> None:
    docs_to_check = [
        ROOT / "README.md",
        ROOT / "docs/REPOSITORY_MAP.md",
        ROOT / "docs/CHECKPOINTS.md",
        ROOT / "docs/DATASETS.md",
        ROOT / "docs/INSTALLATION.md",
        ROOT / "docs/CLEANUP_CANDIDATES.md",
        ROOT / "docs/GITHUB_RELEASE_CHECKLIST.md",
    ]
    for doc in docs_to_check:
        assert doc.is_file(), doc.relative_to(ROOT).as_posix()
        text = doc.read_text()
        assert "/Users/" not in text, doc.relative_to(ROOT).as_posix()
        for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            target = match.group(1).split("#")[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            assert (doc.parent / target).resolve().exists(), (
                doc.relative_to(ROOT).as_posix(),
                target,
            )

    gitignore = (ROOT / ".gitignore").read_text()
    for pattern in ("/presentation_output/", "*.pdf", "*.pptx", "*.zip"):
        assert pattern in gitignore, pattern

    ci_workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "tests/test_scientific_review.py" in ci_workflow


def test_wandb_benchmark_delivery_stage_10_10() -> None:
    wb_dir = ROOT / "reports/wandb_delivery"
    summary = json.loads(
        (wb_dir / "wandb_benchmark_delivery_summary.json").read_text()
    )
    assert summary["stage"] == "10.10"
    assert summary["status"] == "verified"
    assert summary["live_run_count"] == 367
    assert summary["workbook_sheets"] == 116
    assert summary["workbook_cached_formula_error_cells"] == 0
    assert (
        summary["workbook_sha256"]
        == "0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b"
    )
    assert len(_read_csv(wb_dir / "wandb_final_audit.csv")) == 367
    assert len(_read_csv(wb_dir / "wandb_failed_interrupted_provenance.csv")) >= 21
    assert len(_read_csv(wb_dir / "workbook_116_sheet_inventory.csv")) == 116
    assert len(_read_csv(wb_dir / "unresolved_historical_evidence.csv")) == 49
    for p in wb_dir.rglob("*"):
        if p.is_file():
            assert p.suffix not in {".pdf", ".pptx", ".zip", ".xlsx"}
            assert "/Users/" not in p.read_text()


def test_claude_skill_continuation_stage_10_11() -> None:
    skill_dir = ROOT / ".claude/skills/logxy-cluster"
    skill_text = (skill_dir / "SKILL.md").read_text()
    assert "name: logxy-cluster" in skill_text
    assert "research-continuation.md" in skill_text
    assert (skill_dir / "references/research-continuation.md").is_file()
    for md in sorted(skill_dir.rglob("*.md")):
        text = md.read_text()
        assert "/Users/" not in text, md.relative_to(ROOT).as_posix()
        for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            target = match.group(1).split("#")[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            assert (md.parent / target).resolve().exists(), (
                md.relative_to(ROOT).as_posix(),
                target,
            )


def test_delivery_package_record_stage_10_12_held() -> None:
    del_dir = ROOT / "reports/delivery"
    summary = json.loads((del_dir / "delivery_package_summary.json").read_text())
    assert summary["stage"] == "10.12"
    assert summary["delivery_status"] == "packaged_held_not_delivered"
    assert summary["delivered_externally"] is False
    assert summary["polito_submitted"] is False
    assert summary["github_release_created"] is False
    assert summary["speaker_notes_included"] is False
    assert summary["workbook_sheets"] == 116
    assert summary["wandb_live_runs"] == 367
    assert summary["package_file_count"] > 100
    assert len(summary["handover_zip_sha256"]) == 64
    for p in del_dir.rglob("*"):
        if p.is_file():
            assert p.suffix not in {".pdf", ".pptx", ".zip", ".xlsx"}
            assert "/Users/" not in p.read_text()
