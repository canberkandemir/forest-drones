# ForestPersonsIR · boxes and masks

![Thermal detector and segmentation comparisons](../../assets/showcase/animations/thermal.gif)

Direct FCOS regresses edges. Dino U-Net estimates a foreground map with either filled box targets or pseudo-mask supervision. Thresholding and grouping connected pixels yields candidate boxes. A coarse rectangle can recover a person but miss a tight overlap requirement. Exact FP32 maps are required for downstream reuse.

![Detector comparison](../../assets/showcase/thermal/detectors.svg)

[PNG version](../../assets/showcase/thermal/detectors.png)

![Overlap audit](../../assets/showcase/thermal/overlap.svg)

[PNG version](../../assets/showcase/thermal/overlap.png)

## Resolving the two recall labels

The [calibration manifest](../benchmarks/final_selection_20261213/final_calibration_manifest.csv) identifies IoU 0.50 for source calibration. The [training-scale export](../benchmarks/phase5_thermal_data_scaling_20261117.csv) shows one false negative each. Rows 30–31 of the [native re-evaluation](../benchmarks/mr24_sar_all_families_2026-12-12.csv) independently store R25, R50 and their FP counts. At 0.60 frozen and 0.58 LoRA both columns equal 0.998333. The evidence map's R25 and selection's R50 therefore agree numerically. For the pseudo mask those recalls differ by 3.67 percentage points. Comparisons must stay within one column.

The [local gallery](reproducibility.md) preserves the archived pseudo-mask, FCOS, joint and probability panels. The public comparison uses measured aggregates. There is no verified public paired RGB frame, standalone box-mask overlay or labeled low-contrast failure here.

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
