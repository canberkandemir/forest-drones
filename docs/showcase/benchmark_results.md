# Reading the benchmark

At a fixed score cutoff, recall is the number of matched people divided by labeled people. False positives per image count unmatched detections divided by evaluated frames or references. The number after R or FP gives the IoU requirement in percent. AP uses ranked predictions. FROC25 samples ranked recall at 0.425 false positives per image at IoU 0.25. IDF1 measures identity consistency. Do not rank across datasets or mix ranked and frozen operating points.

[Selection rows](../benchmarks/final_selection_20261213/final_model_selection.csv) · [Report metrics](../report_preparation/report_ready_metrics.csv) · [Consolidated records](../benchmarks/mr13_consolidation_20261213/mr13_normalized_benchmark.csv)

## ForestPersons · holdout1200

| Method | R50 | AP50 | AP75 | FP50 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11s | 90.62% | 90.27% | 62.47% | 0.337 |
| Frozen FCOS | 83.71% | 81.33% | 27.41% | 0.375 |
| LoRA FCOS | 83.92% | 81.99% | 26.57% | 0.393 |
| Selective fusion | 91.85% | 87.62% | 60.88% | 0.353 |

[Historical evaluations](../benchmarks/mr24_sar_all_families_2026-12-12.csv). Selective rule B comes from the separate archived independent1200 JSON, recorded as legacy in the [reproduction manifest](../benchmarks/final_selection_20261213/final_reproducibility_manifest.csv).

## ForestPersonsIR · val600

| Method | R25 | R50 | AP50 | AP75 | FP25 | FP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA FCOS · 3000 | 99.83% | 99.83% | 98.09% | 60.95% | 0.365 | 0.365 |
| Frozen FCOS · 3000 | 99.83% | 99.83% | 98.08% | 54.61% | 0.232 | 0.232 |
| YOLO11s · 1000 | 99.50% | 99.33% | 98.65% | 94.35% | 0.480 | 0.482 |
| Box mask · 400 | 99.83% | 98.17% | 97.40% | 39.71% | 0.207 | 0.223 |
| Pseudo mask · 400 | 99.17% | 95.50% | 92.37% | 79.38% | 0.270 | 0.307 |

[Thermal audit](thermal_detection.md) covers unequal training sizes and the two overlap criteria.

## Thermal geometry · AOS

| Thermal model | FROC25 at 0.425 |
| --- | ---: |
| Dino U-Net pseudo mask | 99.48% |
| YOLO11s | 40.63% |
| Frozen Full-MVR FCOS | 19.79% |
| LoRA Full-MVR FCOS | 8.85% |

[Fixed geometry](../benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv) compares ranked thermal models only.

## Fusion · AOS

| Method | R25 | AP50 | FROC25 | FP25 |
| --- | ---: | ---: | ---: | ---: |
| Single thermal | 83.52% | 32.64% | 82.29% | 0.367 |
| Thermal consensus | 97.50% | 31.43% | 99.48% | 0.333 |
| RGB rescue | 98.83% | 55.58% | 99.48% | 0.333 |
| Weighted fusion | 98.83% | 58.47% | 99.48% | 0.400 |
| Refine first | 95.41% | 90.80% | 96.88% | 0.467 |

[Pipeline comparison](../benchmarks/mr28_multiview_multimodal_20261213/mr28_pipeline_comparison.csv) uses scene averages for R25 and FP25 and pooled AP and FROC. Refine first exceeds budget. [Empty-frame analysis](../benchmarks/mr28_multiview_multimodal_20261213/mr28_empty_scene_false_positives.csv) is separate.

## Moving people · synthetic

| Method | R25 | AP50 | FP25 |
| --- | ---: | ---: | ---: |
| Sequential thermal | 16.67% | 0.24% | 3.500 |
| Sync thermal | 72.22% | 19.14% | 0.000 |
| Sync WBF | 77.78% | 37.55% | 0.000 |
| Sync refinement | 72.22% | 77.23% | 0.000 |

[Synthetic comparison](../benchmarks/mr30_aos_drone_swarm_simulation_20261213/mr30_final_candidate_comparison.csv) covers six worlds. AP50 is distinct from R25.

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
