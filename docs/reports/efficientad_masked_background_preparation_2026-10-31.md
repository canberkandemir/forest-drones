# Masked-background EfficientAD pilot preparation

Status: **AUTHORIZED FOR CONTROLLED EXECUTION on 2026-11-03**. No EfficientAD
result is claimed until the staged smoke, training, and locked evaluation
complete.

## Authorization record

On 2026-11-03, the user reported that supervisor Davide approved: (1) the
masked-background adaptation and its residual contamination risk, (2) creation
of a separate Python environment and installation of required dependencies,
and (3) downloading the official EfficientAD teacher weights. This is a
**user-reported supervisor approval**; written approval was not independently
inspected or verified by this project audit.

## Scientific scope

Standard EfficientAD is a normal-image anomaly detector: a frozen ImageNet-pretrained teacher supplies features, a student learns to reproduce teacher features on normal data, and an autoencoder branch models global/low-frequency structure. It is not a person detector. ForestPersons cannot currently support the standard claim because train5000 has 0 annotation-free images, official train has only 13/67,686, official val has 0, and missing annotations do not prove that a frame is person-free.

The proposed experiment is therefore explicitly a **masked-background EfficientAD adaptation**, not standard EfficientAD. It asks whether EfficientAD-style feature discrepancies can discriminate person-overlapping patches after training on sampled background regions. It must not be compared as bounding-box detection unless a separately predeclared proposalizer is added.

## Deterministic data protocol

Use only the existing `forestpersons_train_5000_seed20261012_manifest_proposal.json`, with seed `20261031`, sorted manifest order followed by seeded selection. Select 300 images (acceptable bounded range: 200–500), disjoint from calibration200, val600 and holdout1200 by image ID and filename. For each selected image:

1. Resize with the existing short-side-672 preprocessing.
2. Convert every person COCO box to resized coordinates.
3. Dilate each box by 32 resized pixels (two 16px patches) in every direction and clip to the image.
4. Sample only rectangular background crops fully outside all dilated boxes, with minimum 128x128 resized pixels and deterministic seeded coordinates.
5. Reject images/crops with insufficient valid background rather than relaxing the margin.

The crop source remains ForestPersons train5000 and is never drawn from calibration or evaluation data. The protocol reduces but does not eliminate contamination: unlabeled or severely hidden people outside annotations may remain in crops, and the dilated boxes may not cover all visual context. These crops must be described as “annotation-excluded background regions,” never verified normal images.

Use 80% of the selected images for training and 20% for a train-derived calibration split, stratified by source folder where possible. The calibration split selects only score normalization parameters and a fixed operating threshold. Val600 is the primary locked evaluation; holdout1200 is not used for development and is reported only as a secondary, previously examined benchmark if later approved.

## Proposed configuration

Use an isolated EfficientAD/Anomalib environment, separate from `.venv-dinov3`. Start with the smallest EfficientAD variant supported by the installed implementation, float32, batch size 1, short-side 256 or 336 crop input, no AMP, deterministic seed `20261031`, and at most 20 epochs for the bounded pilot. Keep the teacher frozen. Train the student and autoencoder using the official EfficientAD objectives and normalization; do not replace them with RX or DINO losses. Use Adam/AdamW only if required by the selected official implementation and record the exact version/configuration.

The only adaptation is the input protocol: person regions are excluded from crop sampling, while the teacher/student/autoencoder architecture and official losses remain unchanged. If the local implementation requires unavailable pretrained teacher weights or CUDA-only operators, stop rather than substitute a different model.

## Local feasibility blockers and cost

Currently unavailable in `.venv-dinov3`: `anomalib`, `lightning`, and `pytorch_lightning`. No EfficientAD teacher/student/autoencoder checkpoint exists locally. Therefore the pilot is not executable without supervisor approval for a separate dependency environment and any required model-weight download.

Expected M4 feasibility after dependencies are approved: batch-1 float32 crops should fit within 16 GB unified memory, but training time is unverified. First run must be a 10-image/10-step smoke test measuring finite losses, gradients, peak memory and step time. A 300-image, 20-epoch pilot should proceed only if projected runtime is below two hours and peak memory remains below 12 GiB. No estimate is claimed as measured until that smoke test runs.

## Evaluation protocol

Use the existing patch-label definition: a 16x16 resized patch is positive when it intersects a visibility-annotated person box; a 32px safety margin is used only for training-crop exclusion. Score maps are evaluated on all val600 patches, not only sampled crops. Report overall and visibility-specific 20/40/70/100 AUROC and average precision, plus inference latency, peak memory and score distributions. Do not report recall, AP50, AR@100 or FP/image unless a separate fixed heatmap-to-box proposal method is specified before evaluation.

Reference thresholds: RX AUROC 0.5787/AP 0.0314; DINOv3 patch-kNN AUROC 0.8037/AP 0.1338. GO requires improvement over RX on both overall AUROC and patch AP, no severe degradation at visibility 20/40, finite/stable training, and a reproducible resource cost. NO-GO is failure to exceed RX, contamination/selection leakage, unstable training, or evidence that scores mainly detect vegetation/illumination artifacts. Beating patch-kNN is informative but not required because the training representations differ.

## Supervisor proposal

Davide's workplan explicitly requests RX/EfficientAD anomaly baselines for recall-oriented anomaly scoring. RX is complete, while standard EfficientAD is blocked by the lack of verified normal-only ForestPersons imagery. This bounded masked-background pilot is the smallest defensible alternative using existing data, but it is a domain adaptation with residual label contamination, not a published EfficientAD reproduction. Approval is required before installing dependencies or downloading any teacher weights.

## Final readiness audit

Local environments checked without modification:

| Environment | Python stack | EfficientAD dependencies |
|---|---|---|
| `.venv-dinov3` | torch 2.9.0, torchvision 0.24.0, transformers 5.19.0 | Anomalib, Lightning and PyTorch Lightning missing |
| `.venv-deimv2` | torch 2.9.0, torchvision 0.24.0, transformers 5.19.0 | Anomalib, Lightning and PyTorch Lightning missing |
| `.venv-yolo` | torch 2.9.0, torchvision 0.24.0 | Anomalib, Lightning and PyTorch Lightning missing |

The official current Anomalib EfficientAD interface specifies Python >=3.10, Lightning >=2.6 excluding 2.6.2/2.6.3, torchmetrics >=1.8.2, timm, einops, Pillow >=10.1, OpenCV, scikit-image, pandas and related runtime packages. Its current CPU extra requires torch >=2.10 and torchvision >=0.25, so it is not compatible with the existing 2.9.0 environments without changing their core stack. The recommended installation target is a new isolated environment pinned to one verified Anomalib release and its resolver-generated lockfile; no older release is asserted as compatible until installed in that new environment.

The official implementation uses EfficientAd-S by default (`teacher_out_channels=384`, `lr=1e-4`, `weight_decay=1e-5`, `padding=False`, `pad_maps=True`) and enforces batch size 1. It applies ImageNet normalization inside the model and computes training quantiles from normal validation data. The teacher is a pretrained EfficientNet, not DINOv3. The official code downloads `efficientad_pretrained_weights.zip` and loads `pretrained_teacher_s.pth` or the matching model-size file; this archive is not present locally. It also prepares ImageNette data for the auxiliary ImageNet loss, which must be disabled or replaced only if the selected implementation explicitly supports it; silently replacing it would no longer be the original training protocol.

### Approval checklist

- [x] User reports Davide approved the masked-background adaptation and residual contamination risk (2026-11-03; written approval not independently verified).
- [x] User reports supervisor approval for a separate environment and the official teacher archive (2026-11-03; written approval not independently verified).
- [x] New environment records Python, Anomalib, Lightning, Torch and torchvision versions.
- [x] Teacher checksum and provenance are recorded before loading.
- [x] A 10-step batch-1 FP32 MPS smoke test has finite losses and gradients; CPU fallback was not needed.
- [x] Crop manifest, source image IDs, margins and calibration split are saved.
- [x] After the smoke test passed, the bounded 300-image pilot and locked val600 patch evaluation completed.

### Precise next execution step

After authorization, create a new isolated environment; install one pinned Anomalib release with compatible Torch/torchvision/Lightning versions; obtain the official teacher archive; then run only the 10-step smoke test. Do not install into `.venv-dinov3`, and do not start the 300-image pilot until smoke-test, checksum and provenance checks pass.

## Controlled execution status - 2026-11-03

Stage 1 completed within the user-reported approval scope:

- Created isolated environment `/Users/canberk/Desktop/LogXY/.venv-efficientad`;
  existing DINOv3, YOLO, and DEIM environments were unchanged.
- Installed Python 3.11.18, Anomalib 2.7.0, PyTorch 2.10.0,
  torchvision 0.25.0, and Lightning 2.6.6. The environment freeze is stored
  outside Git under `models/efficientad/official/environment_freeze.txt`.
- Downloaded the official Anomalib release archive from
  `open-edge-platform/anomalib`; archive SHA-256 exactly matched the source-code
  value `c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a`.
- Extracted `pretrained_teacher_small.pth` (SHA-256
  `a16ded54719674435576aee641152616a640dfc6dc2b83115dab6e226610ae7d`).
  Its eight tensors loaded strictly into the official small teacher; all keys
  matched and the teacher has 2,694,144 parameters.
- A teacher-only MPS compatibility forward on a `[1,3,256,256]` FP32 tensor was
  finite, produced `[1,384,56,56]`, took 0.293 s including first-use overhead,
  and observed 1,141,620,736 bytes of MPS driver allocation.

Execution then stopped before the 10-step training smoke. Anomalib 2.7.0's
official `training_step` unconditionally draws an ImageNette batch for the
student penalty loss; `on_train_start` downloads `imagenette2.tgz` when absent.
The archive is 1,557,161,267 bytes and has published SHA-256
`6cbfac238434d89fe99e651496f0812ebc7a10fa62bd42d6874042bf01de4efd`.
The recorded approval explicitly covers dependencies and official teacher
weights, but not this additional training dataset. No ImageNette data were
downloaded, and the loss was not disabled or replaced. Explicit authorization
for the official ImageNette auxiliary data is required before Stage 2.

Machine-readable provenance is stored at
`outputs/efficientad_masked_background/stage1_environment_20261103/stage1_provenance.json`.

## Stages 2-4 completion - 2026-11-03

The user subsequently granted explicit ImageNette authorization. The official
archive was downloaded separately from ForestPersons, matched SHA-256
`6cbfac238434d89fe99e651496f0812ebc7a10fa62bd42d6874042bf01de4efd`,
and yielded exactly 9,469 train and 3,925 validation images. Sample decoding
checks passed. The fastai repository is Apache-2.0; underlying ImageNet image
terms still apply for research use.

The deterministic manifest contains 240 training and 60 train-derived
calibration crops from 300 unique train5000 images. All crops avoid the 32px
dilated annotation regions and are filename-disjoint from calibration200,
val600, and holdout1200. Residual unlabeled-person contamination remains
possible.

The 10-step FP32 MPS smoke passed with finite losses and gradients. The single
20-epoch pilot then completed 4,800 steps in 1,186.1 seconds with 1.22 GiB peak
observed MPS driver allocation. Locked val600 evaluation produced patch AUROC
0.6018 and AP 0.0339, versus RX 0.5787/0.0314 and DINOv3 patch-kNN
0.8037/0.1338. Visibility-20 improved over RX; visibility-40 was slightly
lower. The predeclared baseline criterion is met, but detector integration and
further scaling are NO-GO. Full results are in
`docs/reports/efficientad_masked_background_results_2026-11-03.md`.
