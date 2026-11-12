# RGBTDronePerson Full-Scale Thermal Detection Error Analysis

**Date:** 2026-11-05
**Scope:** fixed train4685 checkpoint; near-duplicate-filtered val1172; no
training or threshold tuning
**Primary bottleneck:** **confidence/quality ranking at the operational FP
budget**, with secondary NMS and box-scale limitations

## Protocol

The analysis reused the fixed checkpoint and calibration100-selected threshold
0.655. Existing post-NMS predictions and metrics were reused. One minimal
cached-context inference pass reconstructed each image's raw FCOS grid and the
canonical floor 0.001 -> top-300 -> NMS 0.50 -> top-100 stages. Raw candidates
were not persisted; only per-GT diagnostics and summaries were saved.

Oracle results below use evaluation GT and are explicitly **non-deployable
upper-bound diagnostics**. Top-300 and later oracle recall uses one-to-one
Hungarian matching. Raw-grid coverage is independent per GT and can reuse a
candidate, so it is reported only as coverage, not recall.

## Operating result

The locked model has AP/AP50/AP75 0.12730/0.45482/0.02214, AR@100 0.27932,
recall 0.12508 (1,456/11,641), precision 0.78070 and 0.3490 FP/image. The very
large AP50-to-AP75 gap confirms that accurate localization remains weak, but it
does not explain most IoU50 misses at the operating point.

## Stage decomposition

Every GT is assigned to its first failing stage using fixed canonical
postprocessing.

| First limiting stage | GT | Share |
|---|---:|---:|
| No raw-grid candidate with IoU>=0.50 | 1,368 | 11.75% |
| Raw candidate exists but is outside top-300 | 526 | 4.52% |
| Valid top-300 candidate suppressed by NMS | 1,065 | 9.15% |
| Valid post-NMS candidate falls outside top-100 | 79 | 0.68% |
| Valid top-100 candidate is below threshold 0.655 | **7,147** | **61.40%** |
| Candidate survives the operating pipeline | 1,456 | 12.51% |

One-to-one oracle recall is 83.72% at top-300, 74.58% after NMS, 73.90% at
top-100, and 12.51% after the locked threshold. Thus NMS costs 9.14 recall
points, max-100 costs 0.68, and the confidence threshold costs **61.40**. The
actual operating recall equals the operating oracle, so matching order or
duplicate competition does not create an additional gap.

At IoU>=0.75, one-to-one coverage drops from 30.55% at top-300 to 14.69%
after NMS, 14.60% at top-100 and 2.89% at the operating threshold. NMS is
therefore especially damaging to accurate boxes in dense tiny-person groups.

## Scale and localization

| Size | GT | Raw IoU50 / IoU75 coverage | Top-300 IoU50 / IoU75 | Median center error | Median width / height / area ratio |
|---|---:|---:|---:|---:|---:|
| `<16 px` | 6,819 | 84.50% / 29.77% | 80.17% / 27.73% | 1.29 px | 1.106 / 1.114 / 1.239 |
| `16–32 px` | 4,784 | 94.17% / 40.59% | 89.36% / 34.78% | 1.33 px | 0.964 / 0.912 / 0.886 |
| `>=32 px` | 38 | 15.79% / 2.63% | 13.16% / 2.63% | 7.84 px | 0.497 / 0.544 / 0.315 |

Tiny boxes are typically over-sized, while 16–32 px boxes are slightly too
small. Center localization is already precise for the two dominant groups;
scale mismatch dominates their high-IoU error. The 38 `>=32 px` regions are a
small heterogeneous group that includes merged crowd annotations, so they do
not justify a separate architecture conclusion.

## Confidence and false positives

Valid top-100 matches have median score 0.544 (p90 0.687), below the locked
threshold. Unmatched top-100 candidates have median 0.220, but their high-score
tail overlaps heavily with true detections. At the operating point, TP and FP
median scores are 0.697 and 0.685. Score-to-best-IoU Spearman correlation is
only 0.387.

Of 409 operating false positives:

- 101 have maximum GT IoU below 0.10 and are background-like;
- 308 overlap a GT at IoU 0.10–0.50 and are localization errors;
- zero are duplicate IoU>=0.50 detections after canonical NMS.

Simply lowering the threshold is therefore not viable at FP/image <=0.425:
it exposes 7,147 potentially valid matches together with a very large
low-quality candidate population. Better ordering/calibration is required.

## Improvement ceilings

The raw grid independently covers 88.25% of GT at IoU50 and 34.13% at IoU75.
The deployable pipeline cannot attain these GT-informed ceilings, but they show
that the stride-8 representation usually produces a usable IoU50 box. The
largest recoverable opportunity is ranking valid top-100 boxes above
background/localization false positives. NMS is the second opportunity,
especially for IoU75 and adjacent annotations. Purely increasing spatial
resolution would address the remaining 11.75% raw-IoU50 failures but not the
dominant confidence loss.

## Recommendation

Recommend **A — one controlled confidence/quality-aware ranking experiment**,
not threshold lowering. It should learn or calibrate candidate localization
quality from training-only data, preserve the current boxes, and be selected
on calibration100 under the same 0.425 FP/image budget. It must report ranking
gain separately from box-IoU and NMS changes. This is justified specifically
for the full-scale thermal tiny-object detector; historical ForestPersons
quality-scoring NO-GOs must not be presented as equivalent evidence.

Do not prioritize another resolution branch: raw IoU50 coverage is already
88.25%. Do not change NMS first: its 9.14-point opportunity is meaningful but
much smaller than the 61.40-point confidence/ranking gap. If a bounded
training-only reranker cannot improve recall/AP at the fixed FP budget, stop
architecture development and move to Phase 5 efficiency work.

## Artifacts and limitations

- Script: `scripts/analyze_rgbtdroneperson_thermal_full_errors.py`
- Focused tests: `tests/test_rgbtdroneperson_thermal_error_analysis.py`
- Canonical output:
  `outputs/rgbtdroneperson/thermal_highres_stride8_full_error_analysis_20261105_rerun1`
- Files: `summary.json`, `gt_diagnostics.csv`, `error_gallery.jpg`

The evaluation split has unresolved scene leakage and has been examined
repeatedly. RGBTDronePerson has no visibility labels, so ForestPersons-style
R20/R40 cannot be reported. The merged person/rider/crowd protocol and crowded
regions also make some NMS losses annotation-dependent.
