# Stage 10.2 evidence workspace

Start with the [audit](research_history_evidence_mapping_report.md), [summary](report_readiness_summary.json), [technical plan](technical_report_blueprint.md), [PoliTO plan](polito_internship_report_blueprint.md), [executive plan](executive_summary_blueprint.md) and [LaTeX specification](latex_project_structure.md). These are preparation materials. The canonical bibliography remains [references.bib](../literature/references.bib).

## Follow a finding

1. Select the permitted wording and limits in [scientific claims](scientific_claims_ledger.csv). C26–28 are prohibited claims. The comparison group gives the baseline, member IDs and one-based interval rows in the [statistical evidence](../benchmarks/mr13_consolidation_20261213/mr13_statistical_evidence.csv). Intervals in a cell use the original order of comparison, sample, metric, unit, estimate, lower and upper 95% limits, source and limitations.
2. Join each member to [report-ready metrics](report_ready_metrics.csv) on result_id. Each ID identifies one original file and row, counting the header as row one. Use the native metric columns for numeric extraction. The export standardizes the case of the LOSO prefix to avoid duplicate spreadsheet headings. The values field retains the exact source spellings and precision. The groups column records every comparison in which a row appears. A blank is unavailable. Use the original measurement units, including proportions, percentage points and false positives per 100 images. The native source is authoritative. Where fields are absent from the normalized schema, retain the native extension with its verified file hash.
3. For other results, filter the [MR-13 normalized table](../benchmarks/mr13_consolidation_20261213/mr13_normalized_benchmark.csv) by the exact source in [benchmark index](benchmark_index.csv). The first and last IDs are boundary checks. The index covers CSV and JSON records. Its E anchor identifies the research family, not a one-to-one run assignment. Use the existing [report evidence](../benchmarks/mr13_consolidation_20261213/mr13_report_evidence.csv) for 2,029 additional historical table extracts and the [run reconciliation](../benchmarks/mr13_consolidation_20261213/mr13_wandb_reconciliation.csv) for tracking roles.
4. Use [experiment assignments](experiment_to_report_mapping.csv) to locate a study and its original outputs. Historical paths can point to ignored local files or external prerequisites. Only verified repository paths appear in the extracted code, config and report columns. Empty fields denote no directly extracted statement. Baseline, calibration, adaptation and statistical fields are search aids extracted from notes. Read full notes and original protocol before reuse. Chapter questions are editorial. No hypothesis is inferred from results.
5. The [literature mapping](literature_to_evidence_mapping.csv) separates method attribution from evidence of performance. The same key can appear in several contrasts. Count distinct keys separately. The [verification inventory](../literature/literature_verification.csv) gives primary URLs. Inspect the requested passage and reconcile editions before using a citation. Name original methods and local changes separately.
6. Verify [architecture](final_architecture_evidence_mapping.csv) against the [final manifests](../benchmarks/final_selection_20261213/) and [profile configurations](../../configs/final_selection/). Route numbers count the routing CSV header. Resolve checkpoint_keys against final_checkpoint_manifest.csv. Missing input prerequisites can rule out a route.

## Reproduction

Run from the repository root in an environment with assertions enabled. The standard library suffices for index validation. Use the project environment for tests. The local chart generator needs Matplotlib.

```sh
python docs/report_preparation/build.py
python docs/literature/validate.py
python -m pytest -q tests/test_report_evidence.py tests/test_bibliography.py
python docs/report_preparation/charts.py /tmp/logxy-report-charts
```

The nine pipe-delimited files preserve reviewed inputs. Only after editing inputs, use `python docs/report_preparation/build.py --write` to refresh derived CSVs, the technical blueprint and JSON. Review the diff and update manually maintained plans. Never amend the historical source files to make a check pass. The registry cutoff is 218 entries at `53df93b`. This stage's own registry record is intentionally outside that snapshot.

The [asset manifest](report_asset_manifest.csv) hashes source material, not proposed future exhibits. V rows refer to local files relative to the external project data root. T and H rows identify the input to each plan. Each hash describes the inspected copy. Rendering with different fonts or libraries can change chart hashes. Check licenses, recognizability, paths, EXIF, captions and scale again before any release. Never commit the local image tree.

For a read-only check on the original workstation, run `python docs/report_preparation/verify_local.py "$LOGXY_OUTPUT_ROOT"` with the historical output root configured. It compares all 53 inspected PNG files with the recorded checksums and dimensions, then reports their count alongside the verified workbook sheet count. CI only requires the portable records. External images stay on the workstation.
