# Final Comprehensive Benchmark Consolidation and Scientific Evidence Audit

**MR-13 · 13 December 2026 · Stage 8 of 10**

The strongest result depends on the observation and the cost of a false alarm. YOLO11s localized RGB targets more accurately on the matched ForestPersons holdout. The thermal Dino U-Net pseudo-mask system recovered more targets through foliage on AOS, particularly with geometric consensus. RGB refinement improved box placement but exceeded the locked false-positive target. Synchronized capture helped moving targets in the simulator. No pipeline was selected.

[Evidence directory](../benchmarks/mr13_consolidation_20261213/) · [Candidate matrix](../benchmarks/mr13_consolidation_20261213/mr13_final_candidate_matrix.csv) · [Scientific evidence brief](mr13_paper_evidence_2026-12-13.md) · [Online consolidation](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/za4goo6z)

## What was recovered

The cutoff is Git snapshot `d54372c`, before MR-13. The registry captured **215 named entries**. A transparent text-based separation assigns nine to supporting activities such as manifests, handoff and release work. That leaves **206 research, audit or feasibility entries**, 181 with a completed status. Across all entries 190 had a completed status, including negative decisions. These are counts of recorded activities. One entry may contain several arms, earlier preparations may have later follow-ups, and a single arm can have many W&B attempts. There is no defensible count of independent training trials from these records alone.

| Evidence | Count | Interpretation |
|---|---:|---|
| Registry entries in the November baseline | 150 | All found in the current inventory, counted once by experiment name |
| Git history | 143 commits | First commit October 22. Dated October reports predate it. 82 PROGRESS revisions and 24 revisions matching the master roadmap paths were located. |
| Technical reports | 221 | 2,029 numerical Markdown table rows from 163 reports indexed separately, including early pilots |
| Benchmark CSV and JSON files | 261 | Digests, Git revisions and contribution counts in the provenance table |
| Normalized records | 7,133 | Source rows and JSON metric blocks including strata, timing, intervals, calibration and diagnostics. Repeated settings remain traceable. |
| Historical W&B runs | 365 | Snapshot before this consolidation. The run itself is excluded. |
| Workbook | 81 + 29 = 110 sheets | Historical XML preserved. New sheets include 1,514 data rows. |

The inventory included the original registry, experiment index, historical configurations, roadmap versions, reports, dataset notes, presentation extracts, checkpoint paths and local output listings. All 28 workbooks located under the surveyed output roots opened. The latest one was the historical base. The local tree contained thousands of tensor files including caches. A filename extension alone does not establish a model identity. Use the archived checkpoint hashes, model names and registry paths. No weights or raw predictions were reopened for scoring. The repository history, historical presentations and W&B all contain overlapping evidence. The normalized count excludes the W&B catalog, report transcriptions and workbook mirrors. It also excludes known rollups such as MR-29's duplicate summary. It does not imply 7,133 independent results. A missing record, erased run or inaccessible account cannot be ruled out.

### How to read an evidence row

Start with [comparison groups](../benchmarks/mr13_consolidation_20261213/mr13_comparability_audit.csv). A denotes direct same-protocol comparisons, B controlled differences, C descriptive evidence and D insufficient information. Categories are conservative at row level. A more specific comparison requires the named group, matched subset and metric. Within RGB holdout1200, the three trained detectors share the evaluation sample, ranked scoring and calibration policy. The optimization recipes still differ. The raw and integral AOS studies, calibration settings, synthetic conditions, checkpoints and observation counts do not share a global ordering.

Use [normalized results](../benchmarks/mr13_consolidation_20261213/mr13_normalized_benchmark.csv) for the source path and one-based CSV record including header, or JSON path. The file-level revision records publication, which may postdate execution. Source-specific numerical fields retain their native names. An empty field means unavailable or inapplicable. Run links may identify the reporting run for a whole table. A source digest is distinct from a checkpoint hash. The [report index](../benchmarks/mr13_consolidation_20261213/mr13_report_evidence.csv) retains original table context for scores that cannot be harmonized safely. Consult the indicated line for precise column semantics. In group selectors the tilde separates alternatives.

The target is **0.425 FP/image**. A threshold chosen on calibration data can exceed that target on evaluation data. FP25 and FP50 count different unmatched detections. Empty-scene FP uses separate controls. FROC25 and FROC50 below refer to pooled ranked recall at that budget. AP25, AP50 and AP75 measure ranked areas at their stated overlaps. COCO AP averages across thresholds. R20 and R40 in legacy visibility tables denote strata. Historical recall without explicit IoU retains its own label. Mask Dice, patch AUROC, candidate coverage and tracking IDF1 cannot substitute for box recall. All performance metrics are fractions except where stated.

## Reconstruction from October to December

* **October.** Dataset access and visibility labels preceded patch scoring, kNN background banks, frozen and LoRA FCOS, FPN, multiscale and YOLO-like heads. The registry preserves interrupted linear-head work and the later HPO and feasibility outcomes. Weitefeld and SARD exposed the small-target transfer problem. Single-image feature fusion, learned gates, hybrid spiking conversion and shared versus decoupled towers all predate the final benchmark. These small pilots used different subsets.
* **November.** The matched detector benchmark established the RGB reference. Alternative head, localization-aware confidence and NMS diagnostics separated rank loss from box availability. RGBTDronePerson registration and tiny targets limited fusion. ISIC supplied genuine masks independently of person boxes. Thermal U-Net, nnU-Net-inspired, LoRA, scaling and quality prediction preceded ForestBelongings review, pose and season analysis, few-shot work, external transfer and domain replay. Retain the old HPO and interrupted runs even when a later arm succeeded.
* **December.** Feature depth, uncertainty, disjoint splits, temporal prediction, paired statistics and AIResQ preceded decoder calibration. The AOS sequence covered image formation, visibility and pose correction, inverse AOS, tracking, SAAI, joint heads, retrospective scoring, geometry, area filtering, precision and tiling. The final technical work combined calibrated views, modalities, volumetric scenes, motion schedules and camera perturbations. The [chronology](../benchmarks/mr13_consolidation_20261213/mr13_research_timeline.csv) records commit dates, not the date of every physical observation.

## Detector comparisons

### ForestPersons RGB

The [retrospective scoring table](../benchmarks/mr24_sar_all_families_2026-12-12.csv) contains 49 saved-output evaluations. The matched RGB group uses train5000, calibration200 and holdout1200 with 1,461 person annotations in 50 folders. Images were disjoint but acquisition folders overlap and the holdout had been examined before.

| System | AP50 | AP75 | Locked R50 | FP50/image | FROC25 |
|---|---:|---:|---:|---:|---:|
| YOLO11s | .9027 | .6247 | .9062 | .3367 | .9446 |
| Frozen DINOv3 Full-MVR FCOS | .8133 | .2741 | .8371 | .3750 | .9220 |
| LoRA DINOv3 Full-MVR FCOS | .8199 | .2657 | .8392 | .3933 | .9206 |

The [paired folder analysis](../benchmarks/mr24_paired_bootstrap_gaps_2026-12-12.csv) gives YOLO minus LoRA AP50 +8.283 percentage points (95% interval +3.703 to +13.181) and AP75 +35.893 (+29.524 to +42.299). Its FROC25 advantage of +2.396 points spans zero (−0.665 to +5.571). LoRA minus frozen AP50 was +0.658 points (−0.500 to +1.717). The data support a localization advantage for YOLO on these folders. They do not establish a reliable LoRA gain or universal superiority.

The older selective YOLO plus FCOS rule B raised reported recall .9062 to .9185 at .3533 FP/image versus .3367, gaining 18 matches and 20 false positives while lowering AP and AR. That result supports a recall trade-off. Equal feature averaging lost recall and the learned gate tied the .8542 single-view result in an exposed pilot. The scoring populations differ. Do not combine these effects.

On nested RGB validation subsets, frozen FCOS AP50 rose from .3081 at 100 training images to .7658 at 3,000 and .7750 at 5,000. At 100 images LoRA reached AP50 .4812 and R50 .5120. Separate disjointness diagnostics reduced AP50 from .5685 to .4558. Shared versus decoupled heads improved AP75 .2254 to .2356 but raised FP .4233 to .4900. A lightweight U-Net dropped AP75 to .1546 despite similar raw candidate coverage. Its post-selection IoU75 coverage was 262 versus 316, and a validation-only threshold search still missed the control. Quality-aware centerness improved AP75 to .2691 in another pilot. These are arm-specific outcomes.

### Thermal detection and cross-domain performance

On ForestPersonsIR val600 at 1,000 training images, frozen FCOS and YOLO matched R50 .9933. LoRA reached .9950. Actual FP50 was .2250, .4817 and .3717 respectively. YOLO led AP50 at .9865 and AP75 at .9435. Frozen and LoRA AP50 were .9698 and .9688. At 3,000 images both FCOS arms reached .9983 R50. More data and target adaptation prevent attributing the result solely to architecture. The calibrated box-mask Dino U-Net reached .9740 AP50 and .9817 R50 at .2233 FP50. Pseudo masks reached .9237 and .9550 at .3067. Calibration reduced the pseudo-mask FP50 from 2.7700. The best decoder depends on domain.

On **AOS integral Slice A**, the pseudo-mask decoder reached AP25 .8535 versus thermal LoRA .6748 and YOLO .0011. Its source-locked FP25 was 2.1273, so this is evidence for ranking under transfer. On **AIResQ** YOLO found 76 of 2,643 and each FCOS model found 20. All exceeded the FP target. On POP val400, frozen zero-shot R50 .1397 rose to .4293 after adaptation. The .3916 replay arm used different training data. SARD, Weitefeld and RGBTDronePerson remain bounded pilots. WiSARD failed all six label-free alignment gates. NOMAD's 800 planned frames were blocked. No score was inferred from the plan.

## Multi-view and multimodal evidence

The [real pipeline table](../benchmarks/mr28_multiview_multimodal_20261213/mr28_pipeline_comparison.csv) uses 564 distinct calibrated source views for 40 references. There are 30 positive references over six scenes and ten empty references in two controls. The 192 labels include repeated people. LOSO metrics weight positive scenes equally. AP and FROC are pooled. Prior training and held-out scene calibration are different questions.

| Pipeline | AP25 | AP50 | LOSO R25 | LOSO R50 | FP25 | FROC25 | FROC50 | Empty FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single thermal | .86157 | .32643 | .83516 | .48545 | .36667 | .82292 | .11458 | .48333 |
| Thermal geometric consensus | .98367 | .31429 | .97500 | .55134 | .33333 | .99479 | .08854 | 0 |
| Consensus then thermal-primary RGB rescue | .97931 | .55583 | .98827 | .72966 | .33333 | .99479 | .28646 | 0 |
| Consensus then alignment-tolerant WBF | .96141 | .58471 | .98827 | .73306 | .40000 | .99479 | .36458 | 0 |
| RGB refinement then box consensus | .95528 | .90800 | .95409 | .92880 | .46667 | .96875 | .85417 | 0 |

**Contribution of views.** Relative to the single thermal pipeline, canonical geometry gained 13.984 points of R25 and 17.187 points of FROC25 while lowering AP50 by 1.214 points. The separate view-count sweep starts with a different one-view policy. Its FROC25 went from .8125 at one view to .6198 at four, .9063 at eight and .9948 at sixteen. More views were not monotonically better.

**Contribution of RGB.** The heterogeneous pair uses RGB DINOv3 LoRA Full-MVR FCOS and thermal Dino U-Net pseudo masks. Rescue added 1.327 points of R25 and 24.154 points of AP50 over geometry alone. AP25 fell 0.436 points and FROC25 tied. WBF tied rescue R25 with more false positives. Refinement before geometry delivered the strongest AP50, with AP75 only .0710 and FP25 **.04167 above budget**. Its FROC50 gain was .76563 as a fraction. The earlier across-the-board improvement claim is rejected. The maximum-recall label names a configuration and does not guarantee a unique maximum.

**Did the DINOv3 systems beat YOLO?** With the same AOS geometric method, thermal YOLO FROC25 was .40625, frozen FCOS .19792, LoRA FCOS .08854 and pseudo-mask Dino U-Net .99479. YOLO retained better thermal-only AP50 than pseudo masks (.46492 versus .31429). In the [pair table](../benchmarks/mr28_multiview_multimodal_20261213/mr28_model_pair_comparison.csv) the symmetric YOLO, frozen and LoRA P2b FROC25 values are .40625, .16667 and .06771. The heterogeneous LoRA plus pseudo-mask pair reached .98438 in that refinement comparison. The .99479 rescue result uses another fusion rule. This is system-level evidence. Added RGB, geometry and supervision cannot be credited to a backbone alone.

Continuous hot thermal RX SAAI reached LOSO R25 .7780 at .4000 FP and FROC25 .8021 without trained weights. On 214 ForestBelongings diagnostic images, RGB RX at .50 emitted 12,070 alerts and 323 belongings-associated detections, including 139 clothes and 32 bags. Earlier overlap candidates required review. A belongings image cannot be presumed person-free. See [confusion counts](../benchmarks/mr21_saai_through_foliage_20261212/forestbelongings_detector_confusion.csv). EfficientAD's connected-component proposal conversion scored zero AP. Patch anomaly results use different units.

## Visibility, motion and geometry

[Historical strata](phase11_pose_season_visibility_robustness_2026-11-19.md) show YOLO recall .7859 at visibility 20 and .9843 at 100. Lying, sitting and standing recall was .8745, .9189 and .8860. Fall, summer and winter were .7688, .9219 and .9481 with 186, 1,063 and 212 labels. Thermal historical records were summer-only. These are confounded by scene, size and acquisition. Thermal contrast cannot be reconstructed from season. Daily temperature, real ray occlusion and independent subject identities are unavailable where the source lacks them.

**Synthetic forest.** The [paired simulator](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_final_candidate_comparison.csv) used 12 calibration and 90 evaluation scenes. The pooled 20–85% subset has 15 positive scenes and 45 labels. Thermal FROC25 .4444 became .5333 with rescue or WBF, an 8.89-point increase. Locked R25 instead fell .5333 to .4222 for rescue. WBF reached .5556 at 1.1333 FP25. Refinement reached AP50 .4166 and FROC50 .4000. At nominal 95% occlusion, target rays were fully blocked and thermal R25 was zero. View selection reduced oracle blind area without eliminating it. Uncertainty selection left .6369 blind at 16 views versus .6237 for geometric coverage. The oracle sees information unavailable to a real operator.

In the 310 K low-contrast simulation WBF recovered ranked FROC25 .4444 but locked recall remained zero. On nine pooled high-altitude or wide-FoV scenes, 2×2 tiles with RGB rescue reached FROC25 .6667 and zero FP25 versus .0000 FROC25 without tiles. Thermal tiling alone incurred 2.4444 FP25. Conditional tiling merits review, with field validation still missing.

**Motion.** [Six paired simulated scenes](../benchmarks/mr30_aos_drone_swarm_simulation_20261213/mr30_final_candidate_comparison.csv) cover straight and turning trajectories at 1.2 m/s. Holding 16 observations fixed, synchronized thermal detection improved 3/18 to 13/18 (+55.56 points, historical paired interval +27.78 to +77.78). FP/image fell 3.500 to zero, ghosts 21 to zero and FROC25 .0556 to .7778. Synchronized WBF found 14/18 and synchronized refinement reached AP50 .7723. Kalman and ByteTrack-inspired observed IDF1 were .7651 and .7617 over two episodes. The margin cannot establish tracking superiority. The official swarm release was audited only. Real IAOS and camera-array diagnostics lack verified box or track truth. Inverse AOS with Radon can miss stationary targets. DINO-WM's action-free feature predictor MSE .0012757 exceeded averaging .0004862. It had no frame-level person benchmark.

**Camera.** On five O6 references with 22 labels, nominal thermal consensus R25 1.000 fell to zero at −10% depth and .0455 at +10%. RGB refinement AP50 fell from .7570 to .6244 under a sparse COLMAP plane. The principal nominal geometric pipelines produced 1.000 FP/image. Thermal FROC25 was .3182. Depth, pose, relief, blur, exposure and alignment remain software sensitivity tests. One flight cannot establish physical compatibility.

## Audit, statistical limits and handoff boundary

The [W&B reconciliation](../benchmarks/mr13_consolidation_20261213/mr13_wandb_reconciliation.csv) preserves all 310 December 8 IDs including 294 finished and 16 unsuccessful. The 323 normalized workbook rows were an earlier export. The 100 positive text flags in Run Catalog agree by ID with the original CSV and manifest. Summary B9 applies a Boolean criterion to text and has no cached formula result in the latest workbook. A zero display is unreliable. The original viewer's calculation behavior remains unknown.

Of 365 runs, 344 were finished, 14 failed, four killed and three crashed. Thirteen finished IDs had explicit prior-abort notes. Evidence roles separate 129 primary-linked, 101 unverified, 43 smoke, 39 diagnostic, 18 retrospective, 17 failed or crashed, 17 interrupted and one superseded. Five legacy positives now count as retrospective. Matching uses actual run IDs, completed registry references or verified legacy membership, with failure, abort, test and diagnostic exclusions. Name heuristics are imperfect. No duplicate or reproduction label was assigned without a qualifying match. Repeated display names alone cannot prove duplication. The 129 count is linkage evidence, not 129 independent discoveries.

[Consistency checks](../benchmarks/mr13_consolidation_20261213/mr13_numerical_checks.csv) cover 720 values across the workbook and CSVs. Where present, 217 corresponding JSON fields and 46 remote scalar values agreed within 0.00001. Missing links remain blank. [Discrepancies](../benchmarks/mr13_consolidation_20261213/mr13_metric_discrepancies.csv) preserve corrections. FP16 map rounding changed ranking and FP. Keep exact FP32 maps and canonical geometry. Historical ANN2SNN T4 reduced AP50 .8162 to .7622. Archived MPS timings for RGB YOLO and Full-MVR were 21 and 250 ms/image in the MR-24 table. Timing scope and hardware differ across studies. No additional optimization or inference was performed.

The new [paired analysis](../benchmarks/mr13_consolidation_20261213/mr13_statistical_evidence.csv) enumerates all 46,656 ordered resamples of the six published positive scene pairs. It resamples **scenes**, keeps thresholds fixed and uses rounded fold values. Shared LOSO training folds and selection across many variants limit interpretation. WBF minus thermal R25 is +1.3265 points (percentile range −1.0205 to +5.0000). Refinement minus thermal R50 is +37.7460 (+26.9700 to +47.0223). These exploratory intervals do not establish population significance. The rescue arm lacks a separate scene row in that export. Its interval cannot be borrowed from WBF. Historical image-level intervals also cannot establish acquisition-level independence.

The 18 candidate rows cover the 13 requested use cases. Review YOLO and LoRA on RGB, FCOS, YOLO and calibrated decoders on thermal, thermal consensus, rescue, WBF and refinement for paired views, and the conditional, tracking, training-free and coverage alternatives in their own domains. Open evidence needs include independent sites and seasons, subject-level identities, better real alignment and depth, native-camera validation, annotated movement, and predeclared operating points. No TEST partition was reopened. No training, hardware trial, model selection or handover began.

## Reproduction and validation

The historical base is `LogXY_Benchmark_20261213_mr27b.xlsx` with SHA-256 `bfc4de420da5124bb426c5b8b1e80492c94ee2dabd7119cd470daaab34338a58`. The new file is `outputs/mr13_consolidation/LogXY_Benchmark_20261213_mr13.xlsx` under the external project root with SHA-256 `9fe65a81e74234c8100ffec74224082f4b4e73379125538b3d3d9f414d587790`. The writer creates new worksheets separately and appends their relationships and styles. Validation matched all 81 historical worksheet XML parts byte for byte, all 13,120 new data cells, frozen headers, filters and worksheet names. Nine PNG/SVG figure pairs are in the adjacent `figures` directory. They remain local with the historical W&B snapshot.

Use the [rebuild instructions](../../scripts/mr13/README.md) with a new output directory. A second build from the private scalar snapshot matched every CSV byte for byte. The maintained test suite passed 826 tests with three skips and three warnings. The [implementation CI](https://github.com/canberkandemir/forest-drones/actions/runs/49160491976) and [evidence CI](https://github.com/canberkandemir/forest-drones/actions/runs/49161269818) passed. The online run logged aggregate tables, scalar checks and native plots only.
