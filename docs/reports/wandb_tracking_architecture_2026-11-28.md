# Native W&B tracking, historical recovery, and local evidence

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
- Catalogued runs: **214**
- States: **204 finished, 7 failed, 2 killed, 1 crashed**
- Registry-accepted finished non-smoke primary runs: **75**
- Primary histories exported: **75 runs / 7,000 history rows**
- Normalized local benchmark rows: **208**
- Directly comparable metric discrepancies: **0**

Failed, crashed, killed, smoke, write-check, superseded, and unmapped runs remain
in the catalog for provenance but are excluded from primary comparisons.
The failed first table-upload attempt `3u5iq5pu` is preserved as a failed run and
is not used as evidence.

The successful retrospective run is `pujtf5dt`:

<https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pujtf5dt>

It records 159 verified aggregate rows, zero new training, and zero new
inference. It created eight benchmark tables plus one auxiliary few-shot curve
table, and five native W&B charts (four AP75 bars and one few-shot line).

## Local exports

The verified version is:

`/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261128T131741Z/`

It contains the run catalog, normalized metrics, discrepancy CSV/report,
provenance JSON, and an editable 12-sheet Excel comparison workbook. Per-run
evidence is versioned under `runs/<phase>/<run_id>/historical_recovery/` so
historical exports are not overwritten.

Native W&B dashboard panel images are not available through the supported
public API used here. This limitation is explicit: nine native table payloads
were exported locally as CSV, while chart imagery in the presentation is an
editable API/local-data fallback and is not represented as a native W&B
screenshot. No fabricated dashboard screenshot or historical learning curve
was created.

## Presentation

The revised 32-slide W&B evidence edition includes 19 genuine local project
images, editable PowerPoint tables/charts, explicit blocked/interrupted
non-results, and W&B provenance. Original run IDs remain available per row in
the workbook. It contains no personal names, meeting references, roadmap, or
bibliography slides.

## Validation

- Focused tracking/export tests: `10 passed`.
- Maintained repository suite: `582 passed, 3 skipped`.
- Presentation package and layout finalization: passed.
- Workbook: 12 sheets visually inspected; zero formula-error matches.
- Presentation: all 32 rendered slides visually inspected; no observed clipping
  or overflow.
