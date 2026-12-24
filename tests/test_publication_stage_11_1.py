"""Offline checks for Stage 11.1 publication research roadmap and novelty audit."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "docs/publication"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_stage_11_1_files_hygiene_and_no_binaries() -> None:
    expected = [
        "PUBLICATION_RESEARCH_ROADMAP.md",
        "publication_research_roadmap.csv",
        "publication_literature_audit.md",
        "literature_search_log.csv",
        "publication_novelty_matrix.csv",
        "closest_publication_comparison.csv",
        "supervisor_recommendations.csv",
        "publication_experiment_plan.csv",
        "journal_comparison.md",
        "references.bib",
        "publication_references_delta.csv",
        "DAVIDE_SCIENTIFIC_BRIEF.md",
        "stage_11_1_summary.json",
    ]
    for name in expected:
        p = PUB / name
        assert p.is_file(), name
        text = p.read_text(encoding="utf-8")
        assert "/Users/" not in text, name
    for ext in ("*.pdf", "*.zip", "*.pptx", "*.pt", "*.pth"):
        assert not list(PUB.rglob(ext))


def test_stage_11_1_bibliography_extends_preserved_225() -> None:
    base_keys = re.findall(
        r"^@\w+\{([^,\s]+),",
        (ROOT / "docs/literature/references.bib").read_text(encoding="utf-8"),
        re.M,
    )
    pub_keys = re.findall(
        r"^@\w+\{([^,\s]+),",
        (PUB / "references.bib").read_text(encoding="utf-8"),
        re.M,
    )
    assert len(base_keys) == 225
    assert len(pub_keys) == 237
    assert len(set(pub_keys)) == 237
    assert set(base_keys) < set(pub_keys)
    delta = _read_csv(PUB / "publication_references_delta.csv")
    assert len(delta) == 12
    assert {r["key"] for r in delta} == set(pub_keys) - set(base_keys)


def test_stage_11_1_roadmap_novelty_and_preservation() -> None:
    summary = json.loads((PUB / "stage_11_1_summary.json").read_text(encoding="utf-8"))
    assert summary["stage"] == "11.1"
    assert summary["status"] == "completed_awaiting_approval"
    assert summary["training_or_inference_executed"] is False
    assert summary["protected_test_accessed"] is False
    assert summary["manuscript_writing_started"] is False
    assert summary["local_pdf_pages"] == 4
    assert len(summary["local_pdf_sha256"]) == 64

    # Preserved internship roadmap & bib SHA-256 unchanged
    for rel, key in (
        ("docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md", "preserved_internship_roadmap_md_sha256"),
        ("docs/benchmarks/master_research_roadmap_2026-12-10.csv", "preserved_internship_roadmap_csv_sha256"),
        ("docs/literature/references.bib", "preserved_internship_bib_sha256"),
    ):
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == summary[key], rel

    roadmap = _read_csv(PUB / "publication_research_roadmap.csv")
    assert [r["stage_id"] for r in roadmap] == [f"11.{i}" for i in range(1, 14)]
    assert roadmap[0]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[1]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[2]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[3]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[4]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[5]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[6]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[7]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[8]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[9]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[10]["status"] in ("COMPLETED", "COMPLETED_AWAITING_APPROVAL")
    assert roadmap[11]["status"] == "COMPLETED_AWAITING_APPROVAL"
    assert all(r["status"] == "PLANNED" for r in roadmap[12:])

    assert len(_read_csv(PUB / "publication_novelty_matrix.csv")) == 6
    assert len(_read_csv(PUB / "closest_publication_comparison.csv")) >= 15
    assert len(_read_csv(PUB / "supervisor_recommendations.csv")) >= 10
    assert len(_read_csv(PUB / "publication_experiment_plan.csv")) == 6
    assert len(_read_csv(PUB / "literature_search_log.csv")) >= 8


def test_stage_11_1_markdown_relative_links() -> None:
    for md in sorted(PUB.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            target = match.group(1).split("#")[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            assert (md.parent / target).resolve().exists(), (md.name, target)
