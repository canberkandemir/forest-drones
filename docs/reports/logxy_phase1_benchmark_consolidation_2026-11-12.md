# LogXY Phase 1 benchmark consolidation and research foundation

Date: 2026-11-12
Status: **COMPLETED — reporting and analysis infrastructure only**

## Scope and safeguards

This phase consolidates the existing LogXY record without training, inference,
checkpoint loading, dataset changes or new W&B runs. The experiment registry
remains authoritative for execution status and paths. The generated inventory
contains all 141 registry rows: 123 executed or verified records (including
audits, feasibility results and two explicitly marked legacy entries), 11
prepared records, three blocked records, two not-executed feasibility/not-started
records, one interrupted record and one in-progress record. The final row is
this consolidation itself; the other 140 rows are the pre-existing research
record.

A stricter 26-row result table contains only metrics with sufficiently explicit
provenance. Missing or non-applicable values are written as `unavailable`, not
zero. Negative, inconclusive and blocked studies remain in the inventory.

## Benchmark framework

The normalized schema records dataset, split, image-set identity, metric family,
IoU matching, maximum detections, threshold provenance, NMS provenance, model,
checkpoint, configuration, W&B run IDs, report path, detection metrics,
efficiency metrics and future segmentation metrics. Comparisons are controlled
only when these protocol fields are compatible.

Generated files:

- `docs/benchmarks/phase1_experiment_inventory_20261112.csv`
- `docs/benchmarks/phase1_verified_results_20261112.csv`
- `docs/benchmarks/phase1_benchmark_summary_20261112.json`
- `$LOGXY_ARTIFACT_ROOT/outputs/phase1_benchmark_consolidation_20261112/LogXY_Phase1_Benchmark_Consolidation.xlsx`

COCO-style AP/AR and fixed-threshold operating metrics remain separate. Patch
anomaly AUROC/AP are not bounding-box AP. Validation, calibration, holdout,
independent test, development multiview and cross-dataset rows are not pooled.

## Dataset and split map

| Dataset | Verified use | Split/protocol limitation |
|---|---|---|
| ForestPersons RGB | train5000, calibration200, val600, image-disjoint holdout1200, limited scene216 | holdout1200 has been repeatedly examined and is not scene-disjoint |
| ForestPersonsIR | thermal train400 sequence060, calibration100 sequence056, val600 sequences052/073/077, locked test1376 sequences055/076/084 | locked test is already observed and cannot support further tuning |
| ForestBelongings | authenticated schema and sequence audit | non-commercial terms; person false-positive study remains unexecuted pending permitted use |
| RGBTDronePerson | validated 6,125 pairs, near-duplicate-filtered val1172 thermal studies | RGB/thermal spatial registration is inadequate; evaluation is not verified scene-disjoint |
| AOS | 18 independent canonical integral samples and 9,612 correlated paired renderings per modality | integral representation only; raw-view reprojection remains geometry-blocked |
| SARD | frozen detector pilot200 | cross-domain pilot; not comparable with ForestPersons splits |
| Weitefeld | annotation review and frozen pilot | person-label ambiguity prevents reliable confirmed-person recall |

## RGB detector benchmark

The strongest matched retrospective table uses the same 1,200 images and 1,461
GT people. Thresholds were selected on calibration200 and applied unchanged.
The split is image-disjoint from training/calibration/val600 but not
scene-disjoint and has already been inspected.

| Model | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s train5000 | 0.5710 | 0.9027 | 0.6247 | 0.6373 | 0.9062 | 0.7859 | 0.8818 | 0.3367 |
| Frozen DINOv3 Full-MVR FCOS | 0.3628 | 0.8133 | 0.2741 | 0.4823 | 0.8371 | 0.6305 | 0.7758 | 0.3750 |
| LoRA DINOv3 Full-MVR FCOS | 0.3660 | 0.8199 | 0.2657 | 0.4838 | 0.8392 | 0.6452 | 0.7818 | 0.3933 |

The registry also preserves shared/decoupled heads, focal normalization,
FPN/stride-8, GIoU/CIoU/DFL, assignment, quality scoring, box scaling, RoI
refinement, TOOD-inspired, DETR-head, high-resolution, LoRA, label-efficiency,
occlusion augmentation, hard sampling and fusion studies. Their pilot protocols
and training budgets differ, so they are not inserted into the holdout table.

## Thermal IR benchmark

### Sequence-disjoint development val600

| Model | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s RGB zero-shot | 0.6265 | 0.9571 | 0.7775 | 0.6935 | 0.9750 | 0.9812 | 0.9901 | **0.7550** |
| Frozen DINOv3 RGB zero-shot | 0.2438 | 0.6634 | 0.0952 | 0.4038 | 0.7883 | 0.8216 | 0.7987 | 0.3400 |
| DINOv3 thermal head adaptation | 0.4783 | 0.9406 | 0.3799 | 0.5813 | 0.9817 | 0.9953 | 0.9967 | 0.3950 |
| Thermal lightweight U-Net decoder | 0.3732 | 0.8366 | 0.2122 | 0.4928 | 0.8950 | 0.9906 | 0.9241 | **1.0767** |

The thermal adaptation generalized poorly to the once-only locked test1376:
AP/AP50/AP75 0.2460/0.6203/0.1404, AR@100 0.3677, recall 0.7280,
R20/R40 0.7886/0.8917 and 0.7558 FP/image. This result remains frozen and is
not a development target.

## U-Net decoder comparison

| Modality and split | Matched control AP75 / recall / FP/img | Decoder AP75 / recall / FP/img | Main verified failure |
|---|---:|---:|---|
| RGB val600 | 0.2254 / 0.8251 / 0.4233 | 0.1546 / 0.6929 / 0.3300 | raw high-IoU ceiling was retained, but ranking/top-300/NMS lost accurate candidates |
| Thermal val600 | 0.3799 / 0.9817 / 0.3950 | 0.2122 / 0.8950 / 1.0767 | raw IoU75 coverage fell 530→429 before postprocessing and confidence transfer failed |

Both are negative results, but their mechanisms differ. The RGB decoder mostly
degraded candidate retention/ranking after a similar raw localization ceiling;
the thermal decoder already lost localization coverage on the dense grid and
then exceeded the FP budget. Neither result supports segmentation conclusions.
The available ForestPersonsIR annotations contain boxes but no verified masks.

## Anomaly detection

All rows below use the same val600 intersecting 16×16 patch-label protocol.
They measure anomaly discrimination, not person-box detection.

| Method | Patch AUROC | Patch AP | Timing |
|---|---:|---:|---:|
| RX RGB6 | 0.5787 | 0.0314 | 0.092 s/image |
| Masked-background EfficientAD-S adaptation | 0.6018 | 0.0339 | 0.530 s/image |
| DINOv3 patch-kNN | 0.8037 | 0.1338 | 0.045 s/image, cached-feature scoring only |

Patch-kNN proposalization remained a box-detection NO-GO: it recovered no
additional GT and introduced 276 additional false positives. This does not
change the patch-level discrimination result.

## Cross-dataset, multi-view and fusion evidence

- SARD pilot200: YOLO11s recall/AP/AR@100 0.0787/0.0052/0.0482; DINOv3
  0.1311/0.0160/0.1000. This is zero-shot cross-domain evidence.
- Weitefeld: annotation ambiguity prevents confirmed-person benchmark claims.
- AOS frozen-feature detection: thermal-only outperformed RGB and equal-mean or
  thermal-weighted fusion in the small canonical integral representation.
  Correlated renderings are not independent samples and raw-view geometry is
  still blocked.
- ForestPersons benchmark49 multiview: registration-only averaging reduced
  recall 0.8706→0.5882; alignment-aware selective fusion reached 0.8824 on the
  development set. It is not an untouched final test.
- RGBTDronePerson: a genuine stride-8 thermal branch was useful, and the
  full-scale model reached AP 0.1273 and recall 0.1251 on val1172. Direct
  RGB–thermal fusion remains registration-limited.

## Efficiency and ANN2SNN

FP32 end-to-end profiling measured 436.87 ms/image, 2.29 FPS and 2.265 GiB peak
MPS allocation for ForestPersons; thermal inference measured 241.56 ms/image,
4.14 FPS and 1.399 GiB. DINOv3 contributed 91.7% and 86.5% of latency.

FP16 was a hardware/numerical NO-GO on MPS. Reduced-depth DINOv3 improved
backbone latency but the matched pilot lost ForestPersons R20. Hybrid ANN2SNN
V2 preserved the analog box path, yet T=4 was slower and lower quality than the
ANN reference (AP75 0.1600 versus 0.2524; recall 0.7262 versus 0.8248). Spike
activity is not an energy measurement.

## Prepared Phase 2 interfaces

`src/forestpersons/benchmarking.py` now provides:

- strict protocol compatibility checks and duplicate result-ID detection;
- explicit missing-value handling;
- pose, visibility, pose×visibility, dataset and model subgroup aggregation
  with GT counts and Wilson 95% confidence intervals;
- validated ForestBelongings overlap candidates grouped by category, labeled
  for human person/ambiguity review rather than asserted as false positives;
- separate Dice, binary mask IoU, multiclass mIoU and HD95 interfaces for future
  U-Net, Dino U-Net and nnU-Net studies.

These interfaces do not implement or train a segmentation architecture. Future
segmentation records must use a segmentation metric family and cannot be mixed
with bounding-box AP rows.

## Reproducibility and W&B

W&B remains mandatory and online by default for new training/evaluation runs.
The consolidation is an offline report-generation operation, so it intentionally
created no W&B run and uploaded no files. Existing W&B references are preserved
where reports provide them; older missing run IDs remain `unavailable`.

Rebuild command:

```bash
PYTHONPATH=src python scripts/build_phase1_benchmark_index.py
```

## Limitations and open questions

1. Many early or diagnostic experiments report metrics only in prose and do
   not preserve every checkpoint hash, W&B ID, latency or memory value.
2. Several result families use different splits, thresholds, image universes,
   or metric definitions and therefore cannot support a single leaderboard.
3. ForestPersonsIR locked test and ForestPersons holdout1200 have already been
   observed; future model selection needs fresh predeclared independent data.
4. ForestBelongings attribution still needs permitted image use and ambiguity
   review before detections can be called belongings false positives.
5. Segmentation remains unsupported by verified pixel masks in the audited
   ForestPersonsIR release. Phase 2 must resolve supervision provenance before
   training U-Net, Dino U-Net or nnU-Net.

## Phase 1 conclusion

Phase 1 now has a complete path/status inventory, a protocol-aware normalized
result index, consolidated RGB/thermal/U-Net/anomaly/efficiency evidence and
tested future-analysis interfaces. The original DINOv3/FCOS architecture,
checkpoints, datasets, splits and locked-test results were not modified. Phase 2
is prepared at the infrastructure level but has not started.
