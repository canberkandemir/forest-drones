# Phase 5: DINOv3 Depth-12 vs Depth-9 MVR-3 Pilot

**Date:** 2026-11-05
**Status:** **COMPLETED — NO-GO as a replacement for the established detectors**

## Controlled comparison

The frozen web-pretrained DINOv3 ViT-S/16 was executed to either block 12 or
block 9. The readout used relative thirds: blocks **4/8/12** for depth 12 and
**3/6/9** for depth 9. Both arms used independently extracted features and the
same new MVR-3/FCOS initialization within each dataset. The initialization
SHA-256 values were identical across depths (`6c7d...1da4` Forest and
`02bd...6b7` thermal). DINOv3 remained frozen; all inference was FP32.

Training was matched at two epochs, seed 20261105, short side 672, AdamW
3e-4/1e-4, gradient accumulation 4, Smooth L1 FCOS regression, unchanged
assignment and NMS. Forest used train5000/calibration200/val600/holdout1200.
Thermal used train4685/calibration100/near-duplicate-filtered val1172. Operating
thresholds were selected only on calibration data for the 0.425 FP/image
budget.

## ForestPersons results

### Locked holdout1200

| Arm | Threshold | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Depth-12 MVR-3 | 0.55 | 0.24295 | 0.69240 | 0.09827 | 0.40144 | 0.71116 | 0.45748 | 0.66364 | 0.38583 |
| Depth-9 MVR-3 | 0.58 | **0.25427** | **0.69321** | **0.11194** | **0.41170** | 0.70157 | 0.40762 | **0.68485** | 0.39583 |

Depth 9 lost 0.96 percentage points of overall recall, narrowly within the
one-point tolerance, but lost **4.99 points of R20**. This is a meaningful
degradation in the primary difficult subgroup. On val600, depth 9 also
overshot the actual budget (0.44167 FP/image), although holdout1200 remained
within budget.

### Efficiency

| Arm | End-to-end median / p95 | FPS | Peak MPS | Backbone params | Trainable params | 2-epoch training |
|---|---:|---:|---:|---:|---:|---:|
| Depth 12 | 437.81 / 442.51 ms | 2.28 | 1.659 GiB | 21.60M | 0.824M | 84.65 min |
| Depth 9 | **377.81 / 559.78 ms** | **2.65** | **1.628 GiB** | 16.27M | 0.824M | 65.82 min |

Median end-to-end latency improved 13.7%, below the feasibility study's
predeclared 15% target; p95 was noisier and worse. The separate fixed-input
backbone profiler measured 395.53 to 297.36 ms (**24.8%**) for the same depth
change. Training was 22.3% faster.

## RGBTDronePerson thermal results

### Locked near-duplicate-filtered val1172

| Arm | Threshold | AP | AP50 | AP75 | AR@100 | Recall | <16 px | 16–32 px | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Depth-12 MVR-3 | 0.65 | 0.08891 | **0.31129** | 0.01584 | 0.27236 | 0.03728 | 0.03036 | 0.04745 | 0.19198 |
| Depth-9 MVR-3 | 0.65 | **0.08969** | 0.30567 | **0.02037** | **0.28218** | **0.04716** | **0.03813** | **0.06041** | 0.22952 |

Against the matched MVR-3 control, depth 9 improved recall by 0.99 points,
AP75 by 0.00453, and both tiny-object subgroups while remaining under the FP
budget. AP50 declined by 0.00562.

| Arm | End-to-end median / p95 | FPS | Peak MPS | Backbone params | Trainable params | 2-epoch training |
|---|---:|---:|---:|---:|---:|---:|
| Depth 12 | 247.74 / 248.01 ms | 4.04 | 1.391 GiB | 21.60M | 0.916M | 45.04 min |
| Depth 9 | **201.45 / 232.47 ms** | **4.96** | **1.360 GiB** | 16.27M | 0.916M | 36.51 min |

Median latency improved 18.7%, peak driver allocation 2.2%, and training time
18.9%. The separate fixed-input backbone profiler measured 208.23 to 158.57 ms
(23.9%). Quality NMS was not evaluated because its learned predictor was fit
to the established Full-MVR fused-feature distribution.

## Established-model context

These are controlled **MVR-3 two-epoch** results, not replacements for the
established Full-MVR benchmarks. The established Forest Full-MVR holdout1200
model has AP/AP75/recall 0.3628/0.2741/0.8371. The established thermal
Full-MVR model has AP/AP75/recall 0.12730/0.02214/0.12508. Both are materially
stronger than either MVR-3 arm, so the depth-9 gains against its matched
depth-12 control must not be described as improvements over production.

## Decision

- **ForestPersons: NO-GO.** The R20 loss violates the subgroup-preservation
  criterion, and median end-to-end speedup did not reach 15%.
- **Thermal matched ablation: bounded GO signal**, because speed and recall
  improved without exceeding the FP budget.
- **Overall replacement decision: NO-GO.** The depth-9 MVR-3 model is retained
  as a research checkpoint, but neither depth arm matches the established
  Full-MVR accuracy. Do not replace the established detector or launch an
  automatic longer run.

## Reproducibility

Implementation: `src/forestpersons/dinov3_depth.py` and
`scripts/run_phase5_depth_mvr3_pilot.py`. Four focused tests passed. A manifest
collector integration bug that assumed every Forest manifest contained 600
images was fixed locally in the pilot runner; verified counts are 200/600/1200.

Outputs are under
`outputs/phase5/depth12_vs_depth9_mvr3_20261105/`. Final checkpoint hashes:

- Forest depth 12: `a63fc33d...290f55`
- Forest depth 9: `7770b74d...4f0ca`
- Thermal depth 12: `6c6f1b83...a62e7d`
- Thermal depth 9: `47ece34a...2be04`
