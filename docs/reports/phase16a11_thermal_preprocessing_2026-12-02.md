# Phase 16A.11 — Thermal Image Preprocessing

## Scope and protocol

This phase tested deterministic image-input preprocessing without changing the
canonical frozen DINOv3 ViT-S/16 + Full-MVR + FCOS architecture. Historical
code review found grayscale-to-RGB conversion, native DINOv3 normalization,
multi-scale TTA and training-time scale/crop policies, but no previous matched
CLAHE/normalization/gamma/denoising matrix. ForestPersonsIR calibration100
(sequence 056) and POP calibration200 (F13/F14) alone selected the method.
ForestPersonsIR val600, the historically examined test1376, POP development200
and POP test900 were excluded from selection.

The executed matrix was identity, CLAHE, per-image percentile normalization
(1–99%), gamma 0.8, Gaussian radius 1.0 and bilateral filtering. The planned
percentile+CLAHE combination was not run: CLAHE degraded AP, AP75 and recall on
both calibration domains, so combining it was not supported. All transforms
preserved image size and annotation coordinates.

The shared RGB/thermal trainer keeps a no-op `none` default so historical RGB
inputs retain their original channels. Thermal transforms, including the
canonical grayscale `identity` conversion, must be selected explicitly in
training configurations; the thermal-only evaluators retain `identity` as
their backward-compatible default.

## Thermal image audit

Fifty training-side images per dataset were decoded. Both datasets contain
rendered 8-bit grayscale intensities stored as equal RGB channels, not verified
radiometric temperatures.

| Dataset | Resolution | Intensity range | Mean ± SD | p1–p99 | Saturation |
|---|---:|---:|---:|---:|---:|
| ForestPersonsIR | 640×480 | 35–251 | 109.66 ± 21.36 | 65–171 | no 0/255 samples |
| POP | 1280×1024 | 0–255 | 110.47 ± 48.92 | 19–201 | 0: 0.00025%; 255: 0.00035% |

POP has much wider rendered dynamic range. Per-image transforms therefore do
not have equivalent effects across domains. The local montages and histograms
are under
`/Users/canberk/Desktop/LogXY/outputs/phase16a11_thermal_preprocessing_20261202/image_audit/`.

## Calibration-only preprocessing screen

### ForestPersonsIR calibration100

| Method | AP | AP75 | Recall | R20 | R40 | FP/image | Preprocess ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| identity | 0.4051 | 0.2854 | 0.8429 | 0.7674 | 0.9310 | 0.370 | 1.92 |
| CLAHE | 0.3216 | 0.1682 | 0.7906 | 0.7209 | 0.8966 | 0.410 | 13.46 |
| percentile | 0.3679 | 0.2345 | 0.8272 | 0.7674 | 0.9052 | 0.360 | 3.94 |
| gamma | 0.4150 | 0.3270 | 0.8534 | 0.7907 | 0.9310 | 0.420 | 3.15 |
| **Gaussian** | **0.4241** | **0.3642** | 0.8534 | 0.7442 | 0.9397 | 0.420 | 3.26 |
| bilateral | 0.4248 | 0.3405 | **0.8639** | 0.7674 | **0.9483** | 0.420 | 44.11 |

### POP calibration200

POP has no visibility labels; R20/R40 are unavailable.

| Method | AP | AP75 | Recall | FP/image | Preprocess ms |
|---|---:|---:|---:|---:|---:|
| identity | 0.2390 | 0.1173 | 0.5084 | 0.420 | 6.58 |
| CLAHE | 0.1937 | 0.1110 | 0.3002 | 0.415 | 55.35 |
| percentile | **0.2447** | 0.1217 | 0.4962 | 0.395 | 11.42 |
| gamma | 0.2377 | 0.1147 | **0.5100** | 0.415 | 12.47 |
| **Gaussian** | 0.2408 | 0.1266 | 0.5054 | 0.405 | 12.88 |
| bilateral | 0.2417 | **0.1274** | 0.4824 | 0.400 | 196.96 |

Gaussian was frozen by the predeclared rule: minimum summed AP75 rank across
the two calibration domains, with summed AP75 breaking its tie with bilateral.
It also costs far less than bilateral filtering.

## Experiment I — inference-only Gaussian input

### ForestPersonsIR val600

| Input / threshold | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Identity / calibrated 0.61 | 0.5435 | 0.5622 | 0.6372 | 0.9933 | 1.0000 | 1.0000 | 0.2250 |
| Gaussian / calibrated 0.58 | 0.5473 | 0.5637 | 0.6375 | 0.9950 | 1.0000 | 1.0000 | 0.3217 |
| Gaussian / historical 0.61 | 0.5473 | 0.5637 | 0.6375 | 0.9917 | 1.0000 | 1.0000 | 0.2283 |

Gaussian changed rank-based quality only marginally: AP +0.0037, AP75 +0.0015
and AR@100 +0.0003. Recalibration lowered the threshold and added 56 false
positives for two true positives. At the fixed 0.61 threshold it recovered one
GT and lost two relative to identity. Post-NMS candidate IoU≥0.75 coverage was
unchanged at 442/600 (0.7367); the median best IoU moved 0.8071→0.8093. Raw
pre-NMS coverage was not regenerated because the all-grid cache would conflict
with the bounded-storage requirement.

### ForestPersonsIR historically examined test1376

The transform and thresholds were frozen before this single pass. The test is
sequence-disjoint but historically exposed, not researcher-unseen.

| Input / threshold | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Identity / fixed 0.61 | 0.3678 | 0.2813 | 0.4798 | 0.8694 | 0.9463 | 0.9323 | 0.4397 |
| Gaussian / calibrated 0.58 | 0.3781 | 0.2970 | 0.4859 | 0.8795 | 0.9497 | 0.9408 | 0.5327 |
| Gaussian / fixed 0.61 | 0.3781 | 0.2970 | 0.4859 | 0.8763 | 0.9430 | 0.9408 | 0.4251 |

Gaussian improved AP/AP75 on this historically exposed split, but the
calibration-selected 0.58 threshold failed the FP budget. The historical 0.61
threshold was effectively at the boundary (585/1376 = 0.42515 FP/image).
Sequence 076 remained the dominant weakness at 1.057 FP/image and 0.765 recall
under threshold 0.58; sequences 055/084 were 0.286/0.208 FP/image.

### POP mixed-B100

| Split | Input | AP | AP75 | AR@100 | Recall | FP/image |
|---|---|---:|---:|---:|---:|---:|
| calibration200 | identity | 0.2390 | 0.1173 | 0.3628 | 0.5084 | 0.420 |
| calibration200 | Gaussian | 0.2408 | 0.1266 | 0.3625 | 0.5054 | 0.405 |
| development200 | identity | 0.2497 | 0.1477 | 0.3924 | 0.5627 | 0.645 |
| development200 | Gaussian | 0.2535 | 0.1705 | 0.3923 | 0.5627 | 0.680 |
| test900 | identity | 0.1193 | 0.0374 | 0.2807 | 0.4495 | 1.2211 |
| test900 | Gaussian | 0.1134 | 0.0362 | 0.2713 | 0.4408 | 1.2100 |

The calibration improvement did not transfer to test900. Gaussian reduced AP,
AP75, AR@100 and recall while leaving the false-positive failure essentially
unchanged. This is evidence against preprocessing as a solution to POP domain
shift or tiny-person detection.

## Experiment II — matched training and inference

Both arms continued from the same frozen train1000 checkpoint on the identical
train400 manifest for one epoch, 400 image exposures and 100 optimizer steps.
Only the Full-MVR/FCOS head (923,622 parameters) was trainable. The two-step MPS
smoke test had finite loss and gradients in all 32 head tensors.

| Arm | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image | IoU75 coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identity | **0.5667** | **0.9764** | **0.6112** | **0.6535** | **0.9983** | 1.0000 | 1.0000 | **0.2400** | **458/600** |
| Gaussian | 0.5642 | 0.9738 | 0.5792 | 0.6485 | 0.9967 | 1.0000 | 1.0000 | 0.3367 | 446/600 |

Matched Gaussian training reduced AP75 by 0.0320, AR@100 by 0.0050 and accurate
candidate coverage by 12 GT while adding 58 false positives. Training took
136.4/131.5 s for identity/Gaussian; both peaked at 1,565,360,128 MPS driver
bytes. Gaussian preprocessing added about 1.45 ms/image relative to the
matched identity conversion. Bilateral was not advanced because its source and
POP preprocessing costs were 44.1 and 197.0 ms/image.

## Interpretation

- Visually stronger local contrast was not a reliable detection signal. CLAHE
  was the clearest negative result.
- Per-image Gaussian smoothing slightly changed rank-based source metrics and
  helped the historically exposed source test, but produced no consistent
  calibration-to-evaluation or source-to-POP gain.
- Low-visibility val600 recall was already saturated for this thermal subset;
  preprocessing could not demonstrate additional R20/R40 recovery there.
- The matched arm shows that train/inference consistency does not rescue the
  selected transform. Localization and FP control both worsened.
- Saved outputs support post-NMS coverage only. No raw-candidate, background-FP
  category or POP visibility claim is made.

The completed evidence does not justify replacing canonical identity
preprocessing. Gaussian remains an optional diagnostic transform, not a new
default. No GO/NO-GO label is assigned, per the phase protocol.

## W&B and local evidence

All actual inference, training and evaluation runs initialized online before
model execution. Key runs include source/POP identity screens `2n1tyqql` and
`c4s5502d`, smoke `6gnvx6sz`, matched training `7pyfi2mp`/`67iv25c8`, matched
evaluation `y1ts66v9`/`htoaibpa`, source val/test `3i3zybvg`/`snuq8p7w`, POP
final `b9jkqeou`, and final aggregate `0dpg62ak`. The final aggregate run is:

`https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/0dpg62ak`

It contains nine native scalar tables and 17 native W&B charts. W&B's SDK
stores table/chart backing artifacts; no dataset images, raw predictions,
annotations, checkpoints or feature caches were uploaded. Native panel-image
export is unsupported by the established API and was not fabricated.

Local aggregate evidence is under
`/Users/canberk/Desktop/LogXY/experiment_tracking/runs/phase16a11_thermal_preprocessing/0dpg62ak/`.
It includes config, summary, metrics CSV, run metadata and table CSVs. Genuine
image comparisons, prediction overlays and intensity histograms
remain local under
`/Users/canberk/Desktop/LogXY/outputs/phase16a11_thermal_preprocessing_20261202/`.
The consolidated benchmark workbook was extended without changing its prior
sheets at
`/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261202T183333Z/wandb_benchmark_comparisons.xlsx`.

## Limitations

- Single seed and a one-epoch continued-head adaptation, not a new full model.
- Test1376 and POP test900 were historically examined in earlier phases.
- val600 low-visibility recall is saturated and cannot resolve small gains.
- POP lacks compatible visibility/pose labels.
- No radiometric temperature data, raw pre-NMS export, or new environmental
  robustness analysis was introduced.
