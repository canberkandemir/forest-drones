# Native W&B tracking, historical recovery, and local evidence

## Phase 16A.16 update (2026-12-08)

The final few-shot aggregate run is `77ej5kn1`. It records seven explicit
aggregate tables and 13 native charts for historical RGB, clean B400, thermal
label efficiency, schedule compatibility, visibility, FP-budget compliance and
compute. Frozen and YOLO training/evaluation runs are `bn57l3yr`/`r860njgn`
and `q3y7yock`/`2dx16zri`. LoRA run `3xlzs789` is retained as an interrupted
resource-safety record and contributes no evaluation metric. Failed aggregate
attempt `boqk8ipj` and superseded aggregate `hwny7z99` remain provenance only;
neither is accepted primary evidence. No raw predictions, images, datasets,
weights or feature caches were uploaded.

## Outcome

LogXY now uses one centralized tracking implementation for W&B initialization,
step/epoch histories, evaluation summaries, aggregate tables, native plots, and
versioned local evidence. Online mode remains the default and actual training or
evaluation fails closed if W&B cannot initialize. Offline mode remains an
explicit operator choice.

No model training or inference was executed for this work. The only new online
run was a clearly identified retrospective reporting run built from verified
local benchmark tables.

## Tracking architecture

`src/forestpersons/experiment_tracking.py` provides:

- online/offline run initialization and finalization;
- configuration, scalar, step-level, and epoch-level logging;
- safe local JSON and CSV persistence using atomic replacement;
- configuration credential redaction;
- aggregate-only `wandb.Table` validation;
- automatic native evaluation-summary and metric-value tables at finalization;
- automatic native evaluation-metric bar charts when finite metrics exist;
- native W&B bar and line plots;
- local run metadata, summary, history, metrics, tables, and chart provenance.

The default local root is
`/Users/canberk/Desktop/LogXY/experiment_tracking/`. Large exports remain
outside Git. New Frozen and LoRA MVR training runs log optimizer step, epoch,
total/classification/regression/centerness loss, learning rate, gradient norm,
image exposure, unique-image exposure, elapsed time, and MPS memory at a
configurable interval. Missing component metrics are not invented.

The narrow W&B artifact exception is aggregate scalar tables only. Datasets,
images, per-image predictions, annotations, feature caches, checkpoints, and
credentials remain prohibited.

## Historical recovery

- Server: `https://api.forge.coreweave.com`
- Entity: `canberkandemir23-politecnico-di-torino`
- Project: `logxy`
- Catalogued runs: **215**
- States: **204 finished, 8 failed, 2 killed, 1 crashed**
- Registry-accepted finished non-smoke primary runs: **75**
- Primary histories exported: **75 runs / 7,000 history rows**
- Normalized local benchmark rows: **208**
- Directly comparable metric discrepancies: **0**

Failed, crashed, killed, smoke, write-check, superseded, and unmapped runs remain
in the catalog for provenance but are excluded from primary comparisons.
Failed table-schema attempts remain preserved as failed runs and are excluded
from evidence. No failed run contributed a benchmark value.

The final successful retrospective run is `ywqsor2o`:

<https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ywqsor2o>

It records 484 verified aggregate scalar rows, zero new training, and zero new
inference. It created 16 protocol-specific comparison tables, seven
supplemental JSON-derived tables, one few-shot curve table, 61 metric-specific
native chart logs, and the tracker's automatic evaluation tables/chart. The
W&B workspace showed 85 native table panels in total.

## Local exports

The verified version is:

`/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261128T202201Z/`

It contains the 215-run catalog, 208 normalized metrics, zero-row discrepancy
CSV/report, provenance JSON, and an editable expanded Excel comparison workbook.
Per-run
evidence is versioned under `runs/<phase>/<run_id>/historical_recovery/` so
historical exports are not overwritten.

- Workbook: `/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261128T202201Z/wandb_benchmark_comparisons.xlsx`
- Authentic UI evidence: `/Users/canberk/Desktop/LogXY/experiment_tracking/presentation/native_wandb/`

Native W&B dashboard panel images are not available through the supported
public API used here. Six authentic browser captures were therefore recorded
from the logged-in Forge workspace; five are used in the final presentation.
These are UI evidence, not recreated dashboard artwork. The presentation also
contains 20 editable API/local-data charts derived from version-controlled
benchmark values. No fabricated historical learning curve was created.

## Presentation

The corrected final edition contains 38 slides and 36 unique raster assets:
31 genuine research images, masks, heatmaps, augmentations, or predictions and
five authentic W&B captures. It includes editable PowerPoint tables/charts,
explicit blocked/interrupted non-results, and W&B provenance. Original run IDs
remain available per row in the workbook. It contains no personal names,
meeting references, roadmap, or bibliography slides.

Final files:

- `presentation_output/LogXY_Research_Progress_WandB_Final.pptx`
- `presentation_output/LogXY_Research_Progress_WandB_Final.pdf`

## Validation

- Focused tracker tests: `8 passed` after the automatic evaluation-table change.
- Maintained repository suite: `583 passed, 3 skipped`.
- Presentation package and layout finalization: passed.
- Workbook: expanded comparison sheets and rendered previews generated from the
  final export; zero source metric discrepancies.
- Presentation: all 38 rendered slides visually inspected; no observed clipping
  or overflow.
