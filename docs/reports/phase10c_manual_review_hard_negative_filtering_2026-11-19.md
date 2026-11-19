# Phase 10C manual review and verified hard-negative gate

Date: 2026-11-19

Status: **BULK REVIEW INFRASTRUCTURE COMPLETED / STRUCTURED SUBTYPE PENDING / FILTER NOT TRAINED**

## Objective and preserved baseline

Phase 10C asks whether belonging-related false person detections can be reduced
without sacrificing ForestPersons recall, especially R20/R40. The three Phase
10B detectors, thresholds, predictions and checkpoints remain unchanged. On
the protected 1,179-image ForestBelongings primary partition, YOLO11s,
Frozen-MVR and LoRA-MVR produced 817, 1,114 and 1,154 belonging-overlap review
candidates and matched 4, 10 and 10 of 29 released person boxes. Geometric
overlap is not a human false-positive label.

## Existing package audit

The frozen `manual_review_v2` package contains 60 rows from 57 unique images:
23 YOLO, 17 Frozen-MVR and 20 LoRA candidates. Fifty-six rows are model
disagreements. Category counts are clothes 12, bag 12, shoes 12, hat 11,
gloves 10 and `etc` 3. The selection is category-balanced and deliberately
enriched for disagreements; it is not a population-random sample.

All 60 `review_status` fields were blank. The legacy CSV did not retain the
selected detection box or a stable original detection identifier, so it was
not sufficient for reliable save/resume annotation or later candidate-level
deduplication. The images did contain useful GT/target overlays. No legacy
file was modified.

## Reproducible review workflow

`scripts/prepare_forestbelongings_review_v3.py` reconstructs each frozen
selection from the original attribution CSV, assigns a deterministic ID from
model/image/box/score, and verifies that every source image belongs to the
protected primary partition. Each local composite shows:

- the legacy released-GT and selected-target overlay;
- the original RGB image;
- fixed-threshold YOLO (white), Frozen-MVR (cyan) and LoRA-MVR (magenta)
  predictions;
- the review target in yellow, with model and confidence.

The package is local-only at:

`/Users/canberk/Desktop/LogXY/outputs/forestbelongings/phase10c_manual_review_20261119/review_v3`

It contains 60 composites, `cases.json`, `cases.jsonl`, an initially empty
`reviews.json`, and instructions. Its current size is approximately 69 MiB.
No image or raw prediction is committed or uploaded.

Launch the resumable local interface with:

```bash
cd "/Users/canberk/Documents/LogXY Project"
PYTHONPATH=src /Users/canberk/Desktop/LogXY/.venv-dinov3/bin/python \
  scripts/serve_forestbelongings_review.py \
  --package-dir /Users/canberk/Desktop/LogXY/outputs/forestbelongings/phase10c_manual_review_20261119/review_v3 \
  --reviewer canberk \
  --host 127.0.0.1 \
  --port 8765
```

Open `http://127.0.0.1:8765`. The interface validates the five allowed labels,
stores reviewer, UTC timestamp and notes, writes atomically, and resumes from
the same `reviews.json`. The labels are `confirmed_person`,
`confirmed_belonging_false_positive`, `other_confirmed_false_positive`,
`ambiguous` and `ignore_crowd`.

The interface also provides `Select All`, `Select Unreviewed`, and clear-
selection actions. One explicitly confirmed bulk operation may assign
`confirmed_belonging_false_positive`, `other_confirmed_false_positive`, or
`ambiguous` to the selected set. Every row receives the same bulk operation
ID, reviewer, UTC timestamp, scope size, and method
`select_all_single_confirmation`. Bulk submission is atomic and refuses to
overwrite any existing review. A previously saved case can still be corrected
individually, but the interface asks for a separate overwrite confirmation and
records `individual_correction`.

## Current human-review evidence

| Quantity | Verified count |
|---|---:|
| Prepared cases | 60 |
| Saved individual human reviews | 6 |
| Confirmed person | 0 |
| Confirmed belonging-related false positive | 6 |
| Other confirmed false positive | 0 |
| Ambiguous | 0 |
| Crowd/ignore | 0 |
| Unreviewed | 54 |
| Verified hard-negative records | 0 |

Before the bulk feature was committed, the preserved local `reviews.json`
contained six earlier individual saves, all labeled
`confirmed_belonging_false_positive`. They are retained unchanged. After
inspecting the workflow, the user reported that all 60 selected
detections are false person detections. This is a single bulk statement, not a
claim that 60 cases were individually visually verified. The user did not
select whether the set should be recorded as belonging-related false positives,
other false positives, or ambiguous. The software therefore did not infer a
subtype or write labels automatically for the remaining 54. The structured
counts above remain at six until the user chooses one of the three bulk labels
in the interface. Selecting all 60 with the same existing label preserves the
six original records and writes only the 54 missing records; selecting a
different label is rejected rather than overwriting them. No
overall false-positive rate can be estimated from this selectively sampled
package.

## Leakage protection and filter status

The frozen manifest SHA-256 remains
`3f5852b7a5caf95714e23b7b44856a7d28db269f51e2879f6b76a002fae1935a`.
Every review case comes from its 1,179-image held-out primary benchmark.
`forestbelongings_review.py` therefore rejects any confirmed case from this
partition when the requested purpose is filter training or calibration.
Ambiguous and crowd/ignore labels are excluded from supervised exports.
Acquisition groups may not cross fit/calibration/evaluation partitions.

No separately reviewed, acquisition-disjoint ForestBelongings development
set exists. Consequently no logistic filter or MLP was fitted, no threshold
was selected, and no ForestPersons filtered evaluation was run. A minimal
inference-only logistic-filter primitive and validated export path are ready,
but using them for fitting requires a separate train-derived review package
with genuine human labels.

## Recall-preservation evidence

No new mitigation result exists. The only applicable trade-off remains the
Phase 10B diagnostic: Frozen-MVR threshold 0.59→0.65 reduced review candidates
from 1,114 to 866 but reduced ForestPersons recall/R20/R40 from
0.8411/0.6149/0.8235 to 0.7770/0.5402/0.7235. LoRA-MVR similarly fell from
0.8531/0.6552/0.8235 to 0.7864/0.5575/0.7353. This is why global thresholding
was not adopted and why Phase 10C requires verified hard negatives.

## W&B, runtime and limitations

No W&B run was created: this phase performed manual-review preparation and
static/focused validation only, not model training or evaluation. Online W&B
remains mandatory for any future filter fit and matched evaluation. No model
runtime or memory result is therefore applicable.

The released person annotations may be incomplete, crowd status is not made
more certain by the legacy visualization, and model-disagreement enrichment
creates selection bias. Human review can improve qualitative/evaluation labels
for these cases but cannot make them eligible for training.

## Recommended continuation

Use the bulk interface to record the user's intended structured subtype for the
remaining cases; individual relabeling is required only for exceptions. If the
reviewed cases justify pursuing filtering, prepare a separate acquisition-group-
disjoint sample from eligible training imagery, review it independently, and
reserve distinct groups for filter fitting and calibration. Only then run a
frozen-detector logistic baseline with mandatory online W&B and a matched
ForestPersons recall-preservation evaluation. Phase 10C stops before that
supervised experiment.

Even after a bulk label is applied, all 60 cases remain qualitative/evaluation
annotations from the protected 1,179-image partition. The export guard rejects
them for filter fitting or calibration.
