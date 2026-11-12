# Masked-background EfficientAD-S pilot results

Status: **COMPLETED — GO as an anomaly baseline; NO detector integration**

This is a **masked-background EfficientAD adaptation**, not standard
EfficientAD. Training crops exclude annotated people but are not guaranteed to
be person-free.

## Provenance and protocol

- User-reported supervisor approval covered the adaptation, isolated
  environment, official teacher weights, and later the ImageNette auxiliary
  data. Written approval was not independently verified.
- Environment: Python 3.11.18, Anomalib 2.7.0, PyTorch 2.10.0,
  torchvision 0.25.0, Lightning 2.6.6.
- Official EfficientAD-S teacher archive SHA-256:
  `c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a`.
- ImageNette source: `https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz`;
  1,557,161,267 bytes; SHA-256
  `6cbfac238434d89fe99e651496f0812ebc7a10fa62bd42d6874042bf01de4efd`.
  Extraction produced 9,469 train and 3,925 validation images (1.5 GiB).
  The fastai repository is Apache-2.0; underlying ImageNet imagery remains
  subject to its dataset terms and is treated as research data.
- ForestPersons source: 300 deterministic train5000 images, resized short-side
  672; one 128–336 px crop per image, wholly outside every annotation dilated
  by 32 resized pixels. Split: 240 training / 60 train-derived calibration.
- The 300 source images are disjoint by filename from calibration200, val600,
  and holdout1200. All 300 crop/box overlap checks passed.
- Model input: 256x256 FP32, batch size 1. Official teacher/student/autoencoder
  architecture, hard student-teacher loss, ImageNette penalty, AE loss, and
  student-AE consistency loss were retained. Adam used lr `1e-4`, weight decay
  `1e-5`, with the official 95%-step decay convention.
- Evaluation: locked val600, short-side 672, the same intersecting 16x16 patch
  labels as RX and patch-kNN. Scores are patch anomalies, not boxes.

## Execution

The 10-step MPS smoke test was finite with nonzero gradients, 0.486 s/step,
and 1.22 GiB peak observed MPS driver allocation. The bounded 20-epoch run
completed 4,800 steps in 1,186.1 s (19.8 min), averaging 0.223 s/step with the
same 1.22 GiB peak. Mean total loss fell from 27.94 over the first 100 steps to
9.62 over the last 100. Individual finite spikes occurred (maximum total loss
1,797.67; maximum recorded aggregate gradient norm 9,994.95), but no NaN/Inf,
crash, or loss substitution occurred.

Val600 inference averaged 0.530 s/image. Peak observed MPS driver allocation
was 5.12 GiB. Quantiles came only from the 60 training-derived calibration
crops.

## Patch anomaly results

| Method | Overall AUROC | Overall AP | R20 AUROC/AP | R40 AUROC/AP | R70 AUROC/AP | R100 AUROC/AP | s/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| RX RGB6 | 0.5787 | 0.0314 | 0.5499 / 0.0047 | 0.5871 / 0.0073 | 0.5723 / 0.0089 | 0.5942 / 0.0118 | 0.092 |
| EfficientAD-S adaptation | **0.6018** | **0.0339** | **0.5915 / 0.0057** | 0.5824 / 0.0069 | **0.5852 / 0.0088** | **0.6346 / 0.0149** | 0.530 |
| DINOv3 patch-kNN | **0.8037** | **0.1338** | 0.7770 / 0.0216 | 0.7941 / 0.0339 | 0.8036 / 0.0441 | 0.8248 / 0.0583 | 0.045 cached-feature scoring |

All three rows use 41,639 positive and 1,875,997 negative val600 patches. The
EfficientAD adaptation improves RX by +0.0231 AUROC and +0.0025 AP overall.
Visibility-20 improves, while visibility-40 decreases slightly (-0.0046 AUROC,
-0.0004 AP). It remains substantially behind patch-kNN at every visibility.
Patch-kNN latency excludes backbone feature extraction, so its timing is not an
end-to-end comparison.

## Decision

**GO under the predeclared anomaly-baseline criterion:** the adaptation exceeds
RX on both overall AUROC and AP, remains finite/reproducible, improves
visibility-20, and has only a small visibility-40 regression. This closes the
missing EfficientAD workplan item with a real, bounded result.

**NO-GO for FCOS integration, proposalization, or additional scaling:** the
gain over RX is small, the method is much weaker and slower than DINOv3
patch-kNN, and no bounding-box recall claim is supported. Standard EfficientAD
also remains scientifically blocked because the crops are not verified normal
images.

## Artifacts

- Code: `src/forestpersons/efficientad_masked.py`,
  `scripts/run_efficientad_masked_background.py`
- Tests: `tests/test_efficientad_masked.py` (5 passed)
- Outputs:
  `/Users/canberk/Desktop/LogXY/outputs/efficientad_masked_background/pilot_20261103/`
- Checkpoint SHA-256:
  `2813414b77bde59b65f8e23fb6079806cb79142ceb6c8ab676fc42472ceea6a6`
- Crop manifest SHA-256:
  `7259e1dd3849504d887aa2e08c94e3479fbd005ce5558862d612ae42cd68dc72`
