"""Public checks for the external technical report's scientific inputs."""

from pathlib import Path
from decimal import Decimal
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "docs/report_preparation"
REPORT = ROOT / "reports/technical"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_external_report_inventory():
    summary = json.loads((REPORT / "summary.json").read_text())
    for name, field in [
        ("mathematical_formulation_inventory", "equations"),
        ("algorithm_inventory", "algorithms"),
        ("report_ready_metrics", "report_ready_rows"),
        ("report_comparability_groups", "comparison_groups"),
        ("complete_research_history", "history"),
        ("negative_results_evidence_mapping", "negative_records"),
        ("missing_evidence_register", "gaps"),
    ]:
        assert len(records(PREP / (name + ".csv"))) == summary[field]
    assert summary["chapters"] == 27 and summary["appendices"] == 6
    assert summary["bibliography_entries"] <= summary["canonical_records"]
    assert summary["latex_warnings"] == []
    assert not list(REPORT.rglob("*.pdf"))


def test_claims_match_original_rows():
    metrics = records(PREP / "report_ready_metrics.csv")
    claims = records(PREP / "scientific_claims_ledger.csv")[:25]
    covered = {(r["canonical"], row) for r in claims for row in r["rows"].split()}
    assert covered == {(r["source"], r["row"]) for r in metrics}
    for r in metrics:
        source = ROOT / r["source"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == r["sha256"]
        raw = {k.lower(): v for k, v in records(source)[int(r["row"]) - 2].items()}
        for key in list(r)[list(r).index("AP") :]:
            if r[key]:
                assert Decimal(raw[key.lower()]) == Decimal(r[key]), (
                    r["result_id"],
                    key,
                )


def test_revision_inventory_and_ann_metric_labels():
    summary = json.loads((REPORT / "summary.json").read_text())
    assert summary["revision"] == 2
    assert summary["architecture_diagrams"] == 7 + summary["new_vector_diagrams"]
    assert summary["figures"] == 27 + summary["new_vector_diagrams"] + summary["new_benchmark_charts"]
    assert summary["tables"] == 32 + summary["added_tables"]
    assert summary["citation_review_records"] == len(
        records(ROOT / "docs/literature/literature_inventory.csv")
    )
    pilot = ROOT / "docs/reports/dinov3_mvr_ann2snn_val600_2026-10-22.md"
    rows = [line.strip("|").split("|") for line in pilot.read_text().splitlines()
            if line.startswith(("| Mode |", "| ANN |", "| SNN T="))]
    table = [[cell.strip() for cell in row[:3]] for row in rows]
    assert table == [
        ["Mode", "AP50", "Recall"],
        ["ANN", "0.8162", "0.8077"],
        ["SNN T=4", "0.7622", "0.7156"],
        ["SNN T=8", "0.8002", "0.7891"],
        ["SNN T=16", "0.8083", "0.7997"],
    ]
