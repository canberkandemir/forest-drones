# Phase 16A.10 — Multi-Dataset Training and Domain Generalization

## Scope and status

Phase 16A.10 completed the smallest genuinely new nested budget: POP B200
target-only adaptation and balanced ForestPersonsIR/POP B200+B200 replay. It
extends Phase 16A.5.1 B100+B100 rather than repeating it. DINOv3 ViT-S/16,
Full-MVR, FCOS, preprocessing, source initialization, seed, optimizer and 100
optimizer steps were held fixed. The POP and ForestPersonsIR tests are
protected from Phase 16A.10 tuning but had been examined historically; they are
not pristine unseen tests.

B400, fresh-head joint training, alternative domain ratios, LoRA and thermal
YOLO multi-dataset arms were not executed. No compatible independent third
thermal person-detection dataset was available: NOMAD remains blocked and AOS
integral images are not equivalent ordinary thermal frames.

## Frozen manifests and annotation compatibility

The target manifest contains 200 POP F1–F12 images, 671 person boxes and all 12
eligible scenes (16–17 images per scene). The source replay contains 200
ForestPersonsIR images, 428 person boxes and all 12 eligible training sequences
(16–17 images per sequence). It includes visibility counts 76/254/43/55 at
20/40/70/100 and 97 lying/331 standing instances. POP has no compatible
visibility labels, so POP R20/R40 are unavailable rather than zero.

Both B200 manifests strictly contain the historical B100 subsets. No training
image, scene or sequence overlaps the protected POP calibration/development/
test or ForestPersonsIR calibration/validation/test roles. Boxes remain native
pixel `xywh`; original annotations were not modified.

## Training controls and cost

| Arm | Unique target/source | Target/source exposures | Steps | Runtime | Peak MPS |
|---|---:|---:|---:|---:|---:|
| Target-only B200 | 200 / 0 | 400 / 0 | 100 | 106.6 s | 1.42 GiB |
| Mixed B200 1:1 | 200 / 200 | 400 / 400 | 100 | 217.2 s | 1.68 GiB |

Target exposure and optimizer steps are matched; total exposure is necessarily
larger for mixed replay. The target-only loss fell 0.7195→0.6288 and mixed loss
0.7196→0.6634. All gradients were finite and no step was clipped. The canonical
head has 923,622 trainable parameters; the backbone remained frozen.

## POP target results

Thresholds were selected on POP calibration200 only. POP test900 contains
1,840 GT in T1/T2/T3.

| Model | AP | AP50 | AP75 | AR@100 | Precision | Recall | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target-only B100 | 0.1145 | 0.3717 | 0.0338 | 0.2774 | 0.4339 | 0.4299 | 1.1467 |
| Mixed B100 | 0.1193 | 0.3667 | 0.0374 | 0.2807 | 0.4294 | 0.4495 | 1.2211 |
| Target-only B200 | **0.1211** | **0.4248** | 0.0290 | 0.2727 | **0.4986** | 0.4712 | **0.9689** |
| Mixed B200 | 0.1118 | 0.3698 | 0.0307 | 0.2682 | 0.4069 | **0.4739** | 1.4122 |

Target-only B200 improved AP by +0.0066 and recall by +0.0413 over target-only
B100, but AP75 fell 0.0048 and FP/image remained more than twice the target.
Mixed B200 versus mixed B100 changed AP by −0.0074, AP75 by −0.0067, recall by
+0.0245 and FP/image by +0.1911. Against target-only B200, mixed B200 added only
five net matched GT while increasing FP/image by 0.4433.

At each target-domain operating threshold, the saved post-NMS/top-300 IoU50/
IoU75 coverage was 75.76%/12.99% for target-only B200 and 74.46%/12.50% for
mixed B200. Tiny `<32 px` recall was 4.0% and 3.5%, respectively. B200 replay
did not resolve tiny-person or high-IoU localization.

Paired against mixed B100, mixed B200 recovered 95 GT, lost 50 and retained
777. These changes are operating-point detections, not raw proposal changes.

## ForestPersonsIR source retention

Source thresholds were selected independently on calibration100. Test1376 has
1,577 GT in sequences 055/076/084.

| Model | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original source | 0.3678 | 0.2813 | 0.4798 | 0.8694 | 0.9463 | 0.9323 | 0.4397 |
| Target-only B100 | 0.2637 | 0.1784 | 0.3814 | 0.7508 | 0.7416 | 0.9019 | 1.0378 |
| Mixed B100 | **0.3710** | **0.3141** | **0.4797** | **0.8681** | **0.9262** | **0.9323** | 0.5342 |
| Target-only B200 | 0.2582 | 0.1645 | 0.3580 | 0.7204 | 0.7282 | 0.8799 | 0.9150 |
| Mixed B200 | 0.3472 | 0.2829 | 0.4597 | 0.8199 | 0.8523 | 0.9239 | 0.6882 |

Balanced replay still substantially reduced target-only forgetting, but
expanded B200 replay was weaker than B100 replay: AP −0.0238, AP75 −0.0312,
recall −0.0482, R20 −0.0738 and FP/image +0.1541. Relative to B100 replay it
recovered eight source GT and lost 84 (net −76). The low-visibility loss is
measured, but a causal explanation is not established by one seed.

Mixed B200 source saved-candidate IoU50/IoU75 coverage was 84.97%/45.53%, below
mixed B100 at 89.66%/48.26%. Tiny source GT are only 17 cases; all B100/B200
operating recalls were 9/17, so this subgroup is too small for strong claims.

## Calibration transfer and FP budget

Domain-specific calibration met 0.425 FP/image on its own calibration split:
target thresholds 0.50/0.49 and source thresholds 0.60/0.59 for target-only/
mixed B200. Neither model met the budget on both protected evaluations.

A shared threshold was selected exclusively from the union of target
calibration200 and source calibration100. Thresholds 0.56 (target-only) and
0.53 (mixed) each produced 0.3867 combined calibration FP/image. On test they
transferred poorly:

| Model | Shared t | POP recall / FP | Source recall / FP |
|---|---:|---:|---:|
| Target-only B200 | 0.56 | 0.3810 / 0.5078 | 0.7286 / 1.2144 |
| Mixed B200 | 0.53 | 0.4168 / 1.0289 | 0.8256 / 0.9971 |

Thus a single scalar threshold did not provide cross-domain false-positive
control. Calibration compliance must not be confused with evaluation-budget
compliance.

## Saved-candidate and visualization limits

Predictions were exported after NMS=0.50 and top-300 selection with a 0.001
floor. Raw dense-head coverage, direct NMS loss, raw duplicate counts and raw
IoU distributions cannot be reconstructed and are not reported. Local paired
galleries use authentic images, GT and predictions; none were uploaded:

- POP: `/Users/canberk/Desktop/LogXY/outputs/phase16a10_multi_dataset_20261130/offline_diagnostics/visualizations/`
- ForestPersonsIR: `/Users/canberk/Desktop/LogXY/outputs/phase16a10_multi_dataset_20261130/offline_diagnostics/source/visualizations/`

## W&B and local evidence

All actual execution used online W&B in group
`phase16a10_multi_dataset_training`; no images, datasets, predictions,
annotations, checkpoints or feature caches were uploaded.

- smoke `sjc1xs08`
- target training `cqjt8ci1`; mixed training `o40ugurf`
- POP target/mixed evaluation `pnwzyvv2`, `whg5squ9`
- source calibration target/mixed `vo0byy70`, `x0tfu1sd`
- source test target/mixed `h0c4hfbv`, `gpyuse2n`
- aggregate tables/charts `imk49pxw`:
  <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/imk49pxw>

The aggregate run contains native POP/source benchmark, retention, budget,
calibration, size, visibility, cost, training-loss and scaling tables plus
native comparison charts. Versioned local exports are under
`/Users/canberk/Desktop/LogXY/experiment_tracking/runs/phase16a10_multi_dataset_training/imk49pxw/`.
The updated workbook is
`/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261202T101535Z/wandb_benchmark_comparisons.xlsx`.

## Interpretation

Increasing unique POP training images from 100 to 200 improved target-only
recall but not high-IoU localization or deployable FP control. Balanced B200
replay mitigated catastrophic forgetting relative to target-only B200, yet it
did not match the stronger B100 replay retention and added many POP false
positives. The evidence supports a data-budget trade-off finding, not unseen-
domain generalization. Further B400 or model-variant execution was deliberately
left unexecuted rather than expanding an already bounded negative trade-off.
