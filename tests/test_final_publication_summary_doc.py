"""Offline CPU-safe regression tests for the Final Publication Summary LaTeX documentation."""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = ROOT / "docs/publication/final_summary"
SCRIPT = ROOT / "scripts/build_final_publication_summary_latex.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_final_summary_docs_hygiene_and_provenance() -> None:
    expected = (
        "README.md",
        "benchmark_source_provenance.csv",
        "figure_manifest.csv",
        "compilation_validation_report.md",
    )
    for name in expected:
        p = DOC_DIR / name
        assert p.is_file(), name
        raw = p.read_bytes()
        assert b"\r\n" not in raw, name
        assert "/Users/" not in raw.decode("utf-8"), name

    for forbidden in ("*.pdf", "*.zip", "*.png", "*.xlsx"):
        assert not list(DOC_DIR.glob(forbidden)), forbidden

    with (DOC_DIR / "benchmark_source_provenance.csv").open(encoding="utf-8", newline="") as f:
        prov_rows = list(csv.DictReader(f))
    assert len(prov_rows) >= 50
    for r in prov_rows:
        src = ROOT / r["source_csv"]
        assert src.is_file(), r["source_csv"]
        assert _sha256(src) == r["source_sha256"], (r["source_csv"], r["row_id"])

    with (DOC_DIR / "figure_manifest.csv").open(encoding="utf-8", newline="") as f:
        fig_rows = list(csv.DictReader(f))
    assert len(fig_rows) == 9
    assert sum(1 for r in fig_rows if r["type"] == "Figure") == 2
    assert sum(1 for r in fig_rows if r["type"] == "Table") == 7

    val_txt = (DOC_DIR / "compilation_validation_report.md").read_text(encoding="utf-8")
    assert "`4` A4 pages" in val_txt
    assert "References / Citations | **`0`**" in val_txt
    assert "LaTeX Warnings / Overfull / Underfull | **`0`**" in val_txt
    assert "frozen_winner_changed = false" in val_txt
    assert "Stage `11.13` Started | `false`" in val_txt
    assert "`225` internship / `237` publication" in val_txt


def test_builder_cli_help_and_skip_compile_dry_run(tmp_path: Path) -> None:
    help_res = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_res.returncode == 0, help_res.stderr

    out_dir = tmp_path / "summary_out"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--artifact-root",
            str(tmp_path / "nonexistent_artifacts"),
            "--out-dir",
            str(out_dir),
            "--skip-compile",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "anchors=6/6 verified" in res.stdout
    assert (out_dir / "Editable_LaTeX/main.tex").is_file()
    zip_path = out_dir / "Editable_LaTeX.zip"
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
    assert "Editable_LaTeX/main.tex" in names
    assert "Editable_LaTeX/bibliography.tex" not in names
    assert "Editable_LaTeX/references.bib" not in names
    assert not any(n.endswith((".pdf", ".log", ".aux")) for n in names)
