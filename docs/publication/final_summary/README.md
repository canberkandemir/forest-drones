# Final Publication Benchmark & Architecture Summary (LaTeX PDF)

Sanitized repository provenance and validation record for the standalone 7-page A4 monochrome academic summary covering Stages `11.1–11.12I` (anchor commit `33ddd6f`). **Documentation and visualization only** — zero new training, inference, architecture search, W&B runs, protected `TEST` access, or winner promotion.

## Local Deliverables (Kept Outside Git)

| Artifact | Size / Format | SHA-256 |
|---|---|---|
| `LogXY_Final_Publication_Benchmark_and_Architectures.pdf` | `7` A4 pages, `135,205` bytes (pure vector) | `2ecc9fd241d8a5099c6df98bda2788cd3b34a170eca7de266c9a74ef64105735` |
| `Editable_LaTeX.zip` | `24` source files (`.tex`, `.bib`, `.md`) | `ec45de53c2902863369e70b37d4658cf94dd50bda226d7fa0b1b22fe5a2e0aa8` |
| `Editable_LaTeX/` | Self-contained TikZ + PGFPlots + `booktabs` project | See [compilation_validation_report.md](compilation_validation_report.md) |

## Repository Records (Committed)

- [benchmark_source_provenance.csv](benchmark_source_provenance.csv) — row-level provenance linking every table entry to its source CSV and SHA-256 digest.
- [figure_manifest.csv](figure_manifest.csv) — manifest of all `6` vector figures and `6` `booktabs` tables (`12` exhibits).
- [compilation_validation_report.md](compilation_validation_report.md) — `Tectonic 0.17.0` build log audit (`0` warnings, `0` overfull/underfull, `7/7` independent ZIP rebuild parity) and 6-anchor verification.
- Generator & validator: `scripts/build_final_publication_summary_latex.py`.

## Reproduce PDF

Extract `Editable_LaTeX.zip` into a clean directory and run two Tectonic passes:

```bash
tectonic --keep-logs --keep-intermediates main.tex
tectonic --keep-logs --keep-intermediates main.tex
```

Or regenerate the editable project, ZIP, PDF, and provenance CSVs directly from this repository:

```bash
python3 scripts/build_final_publication_summary_latex.py --sync-repo-docs
```

## Preservation & Governance

- **Verified W&B runs referenced (no new run executed):** `orju0shv` (11.12I), `5a8skocq` (11.12H), `nvznbekn` (11.12G), `m1prrpjx` (11.12F), `pyj4xjr2` (11.12E), `fyb19zjq/1r8c83fa` (11.12D), `t60v6wbb` (11.12C), `lajp2xp0` (11.12B), `pjph63cd` (11.12A), `jf1sryv3` (11.10), `qn84fsjt` (11.9), `v19jh4x2` (11.8), `7k5jra02` (11.7), `b1sihjtp` (11.6), `8u1kvsar` (11.5), `mxhetvsq` (11.4), `itpeu0s5` (11.3), `2gws6vns` (11.2).
- **Cumulative workbook preserved:** `LogXY_Publication_Benchmark_Stage11_12I.xlsx` (`165` sheets, SHA-256 `14ea8284f0f1b6f4c89313199b12e094d5fe0b6c1f411689b89172b96992c7e2`) plus all `18` prior workbooks verified byte-identically.
- **Bibliographies preserved:** `225` internship / `237` publication BibTeX entries (`20` cited IEEE references formatted cleanly in `bibliography.tex`).
- **Frozen winner unchanged:** `frozen_winner_changed = false` (`DINOv3 ViT-S/16 Web + Dino U-Net, 16C.7, min_area=64`).
- **Protected `TEST` splits untouched:** All `5` locks remain closed; **stopped cleanly before Stage `11.13`**.
