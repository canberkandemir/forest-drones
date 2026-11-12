# Anomaly Detection Workplan Review

Date: 2026-10-31
Status: completed audit; no training, downloads or new inference.

## Davide's requirement

The local internship brief (`Internship_DINOv3_People_Under_Vegetation.pdf`) places **RX/EfficientAD anomaly detectors** in the baseline phase and asks for recall-oriented anomaly scores with frozen or LoRA-tuned backbones. It separately places DINOv3 heads and patch-kNN anomaly scores in the DINOv3-head phase. The purpose is to test context-aware anomaly evidence for people hidden under vegetation; anomaly scores are not automatically person detections.

## Historical executed results

| Method | Representation/reference | Split | AUROC | patch AP | Runtime | Status |
|---|---|---|---:|---:|---:|---|
| RX | 16x16 resized RGB patch mean/std, 6-D; 50,000 background patches from 500 train5000 images, 16px person margin; regularized Mahalanobis | val600, 1,917,636 patches | 0.5787 | 0.0314 | 55.25s total / 0.092s image | COMPLETED |
| DINOv3 patch-kNN | frozen ViT-S/16 patch features, 384-D; 5,000 background features from 500 train images, one-patch margin | val600, same patch-label protocol | 0.8037 | 0.1338 | saved historical run | COMPLETED |

RX visibility AUROC/AP: 20% 0.5499/0.0047, 40% 0.5871/0.0073, 70% 0.5723/0.0089, 100% 0.5942/0.0118. DINOv3 patch-kNN visibility AUROC: 20% 0.7770, 40% 0.7941 (full historical table is in the phase report). These are patch-discrimination metrics, not box AP, AR or detector recall.

RX artifacts include `summary.json`, `image_metrics.csv`, `rx_model.json`, `background_features.npy` and heatmaps under `outputs/rx_anomaly/val600_rgb6_bg50000_seed20261015/`. A 50-image RX pilot also exists under `outputs/rx_anomaly/pilot_val50_bg50000_seed20261015/`. No other RX configuration or trained RX checkpoint was found. The RX implementation is `src/forestpersons/rx_anomaly.py` and `scripts/run_rx_anomaly_baseline.py`.

The offline patch-kNN proposalization follow-up was also completed separately: calibrated connected-component proposals achieved recall 0.0041 on holdout1200, and adding them to the locked detector recovered no additional people while raising FP/image from 0.3933 to 0.6233. This is a NO-GO for that proposal rule and does not invalidate patch-level anomaly discrimination.

## EfficientAD status

EfficientAD has **not** been trained or evaluated. No student, autoencoder, pretrained component or ForestPersons EfficientAD checkpoint exists locally. The only artifacts are `scripts/analyze_efficientad_feasibility.py`, its summary and report under `outputs/efficientad_feasibility/forestpersons_20261013/`, and feasibility tests. Anomalib/Lightning are absent from `.venv-dinov3`.

The data audit found 0 annotation-free images in train5000, 13 in the 67,686-image official train split, 0 in official val and 7 in official test. Empty annotations do not establish absence of people, so standard EfficientAD normal-image training is not currently defensible. Above-canopy data are not a valid substitute without separately verified person-free scenes and compatible provenance.

## Fair comparison

RX and patch-kNN provide patch-level anomaly discrimination and heatmaps. Neither historical output was a bounding-box detector. The completed patch-kNN proposalization shows that naive connected components do not provide valid localization or complementarity at FP/image 0.425. EfficientAD has no numerical result and must not be reported as executed.

## One recommended next experiment: PREPARED, not executed

Run a **masked-background EfficientAD adaptation**, only if the supervisor accepts that it is not a standard normal-image EfficientAD baseline:

1. Use 200–500 train-only ForestPersons images; remove every annotated person region with a 16px resized safety margin and retain only sufficiently large background crops. Do not call these images person-free.
2. Use a separate train-derived calibration subset for score normalization and keep val600/holdout1200 untouched for final evaluation. Do not use the repeatedly examined holdout for selection.
3. Use an isolated Anomalib EfficientAD environment, float32 MPS/CPU, small image/crop resolution and a short bounded pilot. Record version, seed, memory and runtime.
4. Evaluate patch AUROC/AP using the existing patch labels and report visibility 20/40/70/100. Do not report detector AP unless a new, predeclared heatmap-to-box method is evaluated separately.

GO requires EfficientAD to exceed RX patch AUROC 0.5787 and AP 0.0314 on an untouched evaluation protocol without implausible crop leakage or instability, with a documented resource cost. NO-GO is failure to beat RX, inability to establish valid masked-background provenance, or evidence that scores are dominated by vegetation/illumination artifacts. A normal-image EfficientAD claim remains BLOCKED until verified person-free imagery is obtained.

Key source artifacts: `outputs/rx_anomaly/val600_rgb6_bg50000_seed20261015/summary.json`, `outputs/efficientad_feasibility/forestpersons_20261013/summary.json`, `docs/reports/anomaly_detection_complementarity_reassessment_2026-10-31.md`, and the local internship brief PDF.
