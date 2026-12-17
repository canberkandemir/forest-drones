# Stage 10.10 Final W&B and Benchmark Delivery

Final online Weights & Biases audit, verified benchmark evidence index, 116-sheet workbook verification, and unresolved historical provenance record for the LogXY research internship.

## 1. Live Weights & Biases Reconciliation

- **W&B Project:** [canberkandemir23-politecnico-di-torino/logxy](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy)
- **Live verified run count:** `367` runs (`346` finished, `14` failed, `4` killed, `3` crashed)
- **Reconciliation result:** `365` prior runs match [mr13_wandb_reconciliation.csv](../../docs/benchmarks/mr13_consolidation_20261213/mr13_wandb_reconciliation.csv) with `0` missing runs, plus the two final consolidation/selection runs (`za4goo6z` MR-13 consolidation and `iyz4y6n0` Stage 9 final selection). No unauthorized W&B runs exist after Stage 9.
- **Complete audit tables:**
  - [wandb_final_audit.csv](wandb_final_audit.csv) (`367` live runs with state, role, registry link, URL, and reconciliation source)
  - [wandb_failed_interrupted_provenance.csv](wandb_failed_interrupted_provenance.csv) (`34` non-finished/interrupted runs preserved verbatim for scientific provenance)
  - [wandb_benchmark_delivery_summary.json](wandb_benchmark_delivery_summary.json) (machine-readable summary)

### Key Milestone & Dashboard Runs

| Run ID | Role / Stage | State | W&B Link |
|---|---|---|---|
| `iyz4y6n0` | Stage 9 Final Model & Pipeline Selection | finished | [iyz4y6n0](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/iyz4y6n0) |
| `za4goo6z` | MR-13 Final Benchmark Consolidation (110 sheets) | finished | [za4goo6z](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/za4goo6z) |
| `05035byl` | MR-27B Camera Compatibility & Robustness | finished | [05035byl](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/05035byl) |
| `zqkt5yzp` | MR-30 Drone Swarm Simulation (primary export) | finished | [zqkt5yzp](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/zqkt5yzp) |
| `jjwsydnc` | MR-30 Initial Run (failed during export, preserved) | failed | [jjwsydnc](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/jjwsydnc) |
| `r8w4sb31` | MR-29 Multi-View + Multi-Modal Simulation | finished | [r8w4sb31](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/r8w4sb31) |
| `pjtfkxn9` | MR-28 Real AOS Multi-View + Multi-Modal Fusion | finished | [pjtfkxn9](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/pjtfkxn9) |
| `tirxjvx6` | MR-07 Multimodal RGB–Thermal Fusion | finished | [tirxjvx6](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/tirxjvx6) |
| `230htgy0` | MR-27A Official AOS Dataset Audit | finished | [230htgy0](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/230htgy0) |
| `2buwj9cj` | MR-25 Geometric Multi-View Consensus | finished | [2buwj9cj](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/2buwj9cj) |
| `qh93g40r` | MR-24 Historical SAR Benchmark Re-evaluation | finished | [qh93g40r](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/qh93g40r) |
| `etloizsy` | MR-23 Joint Dino U-Net + FCOS Pilot | finished | [etloizsy](https://wandb.ai/canberkandemir23-politecnico-di-torino/logxy/runs/etloizsy) |

## 2. Final Benchmark Workbook & Visualizations

- **Workbook (local outside Git):** `LogXY_Benchmark_20261213_selection.xlsx` (`SHA-256: 0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b`, unchanged since Stage 9).
- **Sheet inventory:** [workbook_116_sheet_inventory.csv](workbook_116_sheet_inventory.csv) verifies all `116` sheets (`81` historical + `29` MR-13 consolidation + `6` Stage 9 selection sheets) with `0` cached Excel formula error tokens (`#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`, `#N/A`, `#NUM!`). Note the documented Dec 8 `Summary!B9` boolean-vs-text `COUNTIF` discrepancy preserved in [unresolved_historical_evidence.csv](unresolved_historical_evidence.csv).
- **Structured CSV/JSON exports:** Authoritative tables live in [docs/benchmarks/final_selection_20261213/](../../docs/benchmarks/final_selection_20261213/) (`30` profiles, `20` routes, `11` external checkpoint hashes) and [docs/benchmarks/mr13_consolidation_20261213/](../../docs/benchmarks/mr13_consolidation_20261213/) (`7,133` normalized source rows, `24` comparison groups, `720` workbook checks).
- **Scientific visualizations:** `11` vector SVGs committed under [docs/benchmarks/final_selection_20261213/](../../docs/benchmarks/final_selection_20261213/), paired with `11` local PNGs under the external selection figures folder and the `48` reviewed exhibits in [docs/showcase/](../../docs/showcase/README.md).

## 3. Preserved Failures & Unresolved Historical Evidence

All `49` known historical metric discrepancies (`12`), report evidence gaps (`26`), and unverified literature leads (`11`) are consolidated in [unresolved_historical_evidence.csv](unresolved_historical_evidence.csv) rather than silently omitted:

- Metric/provenance discrepancies: [mr13_metric_discrepancies.csv](../../docs/benchmarks/mr13_consolidation_20261213/mr13_metric_discrepancies.csv) (`12` items, including `Summary!B9`, `finished` vs. aborted IDs, `localize` `0.4667 > 0.425` budget excess, MR-29 ranked vs. locked gaps, and NOMAD quota block).
- Evidence gaps: [missing_evidence_register.csv](../../docs/report_preparation/missing_evidence_register.csv) (`26` items, `G01–G26`).
- Open bibliography leads: [missing_unverified_references.csv](../../docs/literature/missing_unverified_references.csv) (`11` items).
