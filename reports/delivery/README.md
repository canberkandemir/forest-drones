# Stage 10.12 Final Project Delivery Package (Packaged & Held — Not Yet Delivered)

All final LogXY handover deliverables are assembled, verified by SHA-256, and packaged locally outside Git as `LogXY_Final_Handover_2026-12-17/` and `LogXY_Final_Handover_2026-12-17.zip` under the external delivery directory.

> **Status: PACKAGED & HELD (`packaged_held_not_delivered`).**
> No external delivery, PoliTO submission, email dispatch, or GitHub release tag has been executed yet.

## Package Contents (`7` Structured Folders)

1. **`01_Reports_PDF/`**
   - `Final_Technical_Research_Report_118pp.pdf` (`SHA-256: 82bde68d622b6260e175c9561ee69ea0256d669ebd92e98ca4c531b908ac4732`)
   - `Final_Technical_Research_Report_102pp_Original.pdf` (`SHA-256: 5c5ddf18ff7d0f47fb0903764444c3e5a780c1dd274c97849a12349920082a32`)
   - `PoliTO_Curricular_Internship_Report_25pp.pdf` (`SHA-256: 1bd1a0af017d413594f55ef7e6195b79cbf9dc5ee713bc1089ddd4a852a8703d`)
   - `LogXY_Executive_Summary_7pp.pdf` (`SHA-256: 6ad149f23a22a52ff83a6106e99170d8d543bf9b56c442cc7f959eec27f49355`)
2. **`02_Presentation/`** (speaker notes omitted per researcher instruction)
   - `LogXY_Final_Research_Presentation_18slides.pdf` (`SHA-256: 94e6fea15411f039d440295af3291b9dd3e3210fce5cd9fb393629212a122d21`)
   - `LogXY_Final_Research_Presentation_18slides.pptx` (`SHA-256: 7ebc926be78c0e233e8f7fbe6903410ba1aec0834fd997b2f3e51c730c1a119c`)
3. **`03_Editable_LaTeX_Sources/`**
   - `Stage_10_4_Technical_Report_118pp_Editable_LaTeX.zip` (`39ca0054b46606c1fb14920714c23791e3a584dd54f62308b57f013f6dd4e331`)
   - `Stage_10_5_PoliTO_Internship_Report_25pp_Editable_LaTeX.zip` (`1b35a68f7fa400d26271158b16d3ba6ae956ac6260a54d7ac0b46956bfdf018a`)
   - `Stage_10_6_Executive_Summary_7pp_Editable_LaTeX.zip` (`7fc3e5b86d5ae86f31f645c7f1dda566d4683ae12876c55714722379a15015e8`)
   - `Stage_10_8_Final_Presentation_18slides_Editable_LaTeX.zip` (`f3d1d38697ec388fa71d6517014a14ce05891765f0258f6633598ab23e624ef2`)
4. **`04_Benchmarks_and_Workbook/`**
   - `LogXY_Benchmark_20261213_selection.xlsx` (`116` sheets, `SHA-256: 0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b`)
   - `11` companion selection PNG charts, [final_selection_20261213](../../docs/benchmarks/final_selection_20261213/), [mr13_consolidation_20261213](../../docs/benchmarks/mr13_consolidation_20261213/), [experiments.csv](../../docs/experiment_registry/experiments.csv), and [master_research_roadmap_2026-12-10.csv](../../docs/benchmarks/master_research_roadmap_2026-12-10.csv)
5. **`05_Bibliography_and_Evidence/`**
   - [references.bib](../../docs/literature/references.bib) (`225` entries), [literature_inventory.csv](../../docs/literature/literature_inventory.csv), [missing_unverified_references.csv](../../docs/literature/missing_unverified_references.csv), [report_ready_metrics.csv](../../docs/report_preparation/report_ready_metrics.csv), [missing_evidence_register.csv](../../docs/report_preparation/missing_evidence_register.csv), and [Stage 10.7 scientific review](../review/README.md)
6. **`06_WandB_and_Reproducibility/`**
   - [Stage 10.10 W&B and benchmark audit](../wandb_delivery/README.md) (`367` live runs), [configs/checkpoints.json](../../configs/checkpoints.json), [configs/final_selection/](../../configs/final_selection/) (`30` profiles), [claude_skill_logxy_cluster](../../.claude/skills/logxy-cluster/SKILL.md), [DATASETS.md](../../docs/DATASETS.md), [CHECKPOINTS.md](../../docs/CHECKPOINTS.md), [INSTALLATION.md](../../docs/INSTALLATION.md), [reproducibility.md](../../docs/showcase/reproducibility.md), [model_zoo.md](../../docs/showcase/model_zoo.md), and [architecture.md](../../docs/showcase/architecture.md)
7. **`07_Public_Showcase_Media/`**
   - All `48` reviewed public exhibits under [assets/showcase/](../../assets/showcase/) with [asset_manifest.csv](../../docs/showcase/asset_manifest.csv) and [ASSET_ATTRIBUTION.md](../../docs/showcase/ASSET_ATTRIBUTION.md)

## Held Archive Metadata

<!-- PACKAGE_STATS_START -->
- **Bundle directory (external, held):** `LogXY_Final_Handover_2026-12-17/` (`190` files, `51,721,212` bytes)
- **Bundle ZIP (external, held):** `LogXY_Final_Handover_2026-12-17.zip` (`190` entries, `42,807,826` bytes)
- **Bundle ZIP SHA-256:** `9607bb8799db5dce92b440d584c06ad7995f7b34f2b1f983c001d6bb5b88570f`
- **Integrity check:** `zipfile.ZipFile.testzip()` passed (`None`); `DELIVERY_MANIFEST_SHA256.csv` verifies all payload files.
<!-- PACKAGE_STATS_END -->

Machine-readable metadata lives in [delivery_package_summary.json](delivery_package_summary.json). Gated datasets and model checkpoints are never bundled; obtain them separately and validate against [configs/checkpoints.json](../../configs/checkpoints.json).
