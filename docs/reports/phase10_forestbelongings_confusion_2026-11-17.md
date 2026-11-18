# Phase 10 ForestBelongings person–object confusion

Date: 2026-11-17

Status: **METADATA AUDIT AND ANALYSIS PIPELINE COMPLETED / MODEL EVALUATION BLOCKED**

## Research objective

This phase asks whether the established RGB person detectors systematically
confuse belongings with people and whether those errors can be reduced without
losing ForestPersons recall, especially R20/R40. It preserves all detector
weights and historical thresholds. Phase 9B NII-CU work was not resumed.

## Access and execution boundary

Authenticated Hugging Face access to `etri/ForestBelongings` was reverified
without exposing credentials. The repository remains at revision
`380f4c82be633135bd73dcc477efa928d5738842`, contains 31,904 files and totals
10,907,199,768 bytes. The local cache contains only README/license and four
COCO JSON files (about 12 MiB); no JPEG is present in the Hugging Face cache,
LogXY data root or Downloads. Current free disk space is about 75 GiB.

The dataset is CC BY-NC-SA 4.0 with additional ETRI terms. The project records
contain ForestPersonsIR intended-use confirmation, but no equivalent
ForestBelongings confirmation. This prompt does not independently provide that
authorization. Therefore no image was downloaded, no detector inference or
training was run, and no W&B run was opened. The minimum unbiased image payload
remains the complete 4,486-image validation slice, approximately 1.38 GB.

## Classes and annotation integrity

The actual seven classes are `person`, `clothes`, `hat`, `gloves`, `bag`,
`shoes`, and `etc`. `person` is a separate category; ForestBelongings is not a
pure negative dataset.

| Class | Images containing class | Train scored | Validation scored | Test scored | Total scored | Crowd/ignore |
|---|---:|---:|---:|---:|---:|---:|
| person | 237 | 179 | 47 | 28 | 254 | 1 |
| clothes | 18,047 | 15,197 | 3,472 | 3,228 | 21,897 | 205 |
| hat | 3,761 | 2,685 | 603 | 600 | 3,888 | 71 |
| gloves | 2,879 | 2,193 | 513 | 498 | 3,204 | 132 |
| bag | 5,043 | 3,757 | 857 | 701 | 5,315 | 104 |
| shoes | 3,549 | 3,514 | 714 | 696 | 4,924 | 183 |
| etc | 331 | 277 | 19 | 53 | 349 | 0 |

Split totals are 22,984/4,486/4,427 images and
28,238/6,399/5,890 annotations for train/validation/test. Dimensions are
1920×1080 (27,663 images) and 1280×720 (4,234). The metadata audit found zero
duplicate filenames, invalid boxes or missing image references. It found
2,878/175/180 images without any annotation. Those images cannot be declared
person-free because annotation exhaustiveness is undocumented.

Median scored box area varies materially by class and split. On validation it
is 8,578 px² for clothes, 5,313 bag, 4,368 hat, 3,690 gloves, 2,682 shoes,
8,580 etc and 3,416 person. This supports size-conditioned diagnostics once
images/predictions are available, but does not itself establish confusion.

## Leakage analysis and frozen manifest

Exact sequence directory and filename overlap remains zero across official
splits. Physical scene independence is weaker. The new deterministic grouping
removes sequence-number and repeated-take suffixes from modern descriptors;
legacy FPV sequences are conservatively grouped by date and terrain because no
spot identity is encoded.

Under that rule, validation contains 35 exact sequences but only 19 acquisition
groups. Three acquisition groups overlap train:

- `20260204_valley_am_team1_eo_belongings_spot1`;
- `legacy_20230925_forest`;
- `legacy_20231101_forest`.

The frozen manifest contains all 4,486 official validation images and marks
3,307 as train-group-overlapping. The remaining 1,179 form the primary
evaluation candidate. This is a conservative metadata split, not proof of
physical scene independence. Manifest SHA-256:
`3f5852b7a5caf95714e23b7b44856a7d28db269f51e2879f6b76a002fae1935a`.

## Valid confusion protocol

The prepared evaluator applies each model's historical ForestPersons threshold
without ForestBelongings tuning:

1. match person predictions to released person GT one-to-one at IoU ≥ 0.50;
2. remove predictions overlapping `iscrowd=1` ignore regions at IoU ≥ 0.50;
3. assign each remaining prediction to at most one scored belonging category
   when maximum IoU ≥ 0.30;
4. label that result `belonging_overlap_requires_review`, not a confirmed FP;
5. retain all other predictions as `ambiguous_or_other`;
6. report per-class counts/confidence and sequence-group uncertainty;
7. create hard-negative labels only after manual review explicitly records
   `confirmed_belonging_no_person`.

This protocol prevents an unannotated person from silently becoming a hard
negative. It also keeps ForestBelongings candidate-overlap metrics separate
from ForestPersons AP/recall metrics.

Prepared historical model operating points are:

| Model | Checkpoint SHA-256 | Fixed threshold |
|---|---|---:|
| YOLO11s RGB train5000 | `cf30fae2b6fc08c84a26c9310114fb15fe60e844b6e510d09003372f785cf896` | 0.04 |
| Frozen DINOv3 Full-MVR FCOS | `6843d1d519adb2fc26fd13827774c3b8c5c06a3ac6516ac4b394e1edc3f46796` | 0.59 |
| LoRA DINOv3 Full-MVR FCOS | `67cca34f29ae99d11a6b945203a4820d33e942442aa4502d961875a211807400` | 0.59 |

## Detector and mitigation results

No numerical YOLO11s, Frozen-MVR or LoRA-MVR ForestBelongings result is
reported because images and predictions are absent. Consequently:

- the most problematic belongings category is **not yet known**;
- confirmed belongings FP/image is unavailable;
- confidence-threshold suppression and ForestPersons recall trade-offs were
  not executed;
- Phase 8B quality scores were not treated as person-likelihood scores;
- no hard-negative classifier or detector adaptation was trained;
- additional parameters, inference latency, peak memory and training time are
  unavailable;
- no W&B run ID exists for Phase 10.

This is deliberate: metadata counts cannot answer whether detector boxes
overlap belongings, and overlap alone cannot confirm a false person detection.

## Implemented infrastructure

- `src/forestpersons/forestbelongings.py`: strict COCO/category audit,
  acquisition grouping, frozen-manifest creation, one-to-one person matching,
  ignore handling, conservative belonging attribution, class summaries and a
  hard-negative review gate.
- `scripts/audit_forestbelongings_phase10.py`: reproducible metadata audit and
  manifest generation.
- `scripts/evaluate_forestbelongings_confusion.py`: saved-prediction evaluator
  with mandatory W&B initialization and no media/artifact upload.
- `configs/phase10_forestbelongings_confusion_20261117.json`: frozen protocol,
  hashes, thresholds and blockers.
- `docs/benchmarks/phase10_forestbelongings_metadata_20261117/`: summary,
  class counts and 4,486-record evaluation manifest.

Focused tests cover category/box parsing, acquisition leakage, one-to-one
person matching, ignore regions, ambiguous outcomes, hard-negative review and
the rule that candidate overlaps are never reported as confirmed FPs.

Validation completed on 2026-11-17:

- focused ForestBelongings/benchmark/W&B metadata tests: **19 passed**;
- complete maintained `tests/` suite: **452 passed, 3 skipped**;
- Python compilation, JSON/CSV/JSONL parsing and `git diff --check`: passed;
- the three referenced RGB checkpoint hashes were reverified exactly.

## Next executable step

After intended-use authorization is explicitly recorded:

1. download and checksum the complete official validation image slice, not a
   category-targeted subset;
2. manually review a deterministic sample to assess person-label completeness;
3. initialize online W&B group `phase10_forestbelongings_confusion`;
4. export unchanged YOLO11s, Frozen-MVR and compatible LoRA-MVR predictions;
5. evaluate the frozen 1,179-image primary manifest and report the complete
   official validation set only as a leakage-limited diagnostic;
6. manually review high-confidence belonging-overlap candidates;
7. only if verified confusions are numerous, compare a calibration-only
   threshold rule or frozen-detector secondary classifier against the matched
   ForestPersons development protocol, including AP/AP75/recall/R20/R40 and
   FP/image.

## Central research question

The current evidence cannot establish that the existing detectors
systematically confuse belongings with people, nor that those errors can be
reduced without harming heavily occluded-person recall. It establishes the
class distribution, annotation ambiguity, substantial acquisition-group
leakage risk and a reproducible evaluation path that will answer the question
without fabricating negative labels.
