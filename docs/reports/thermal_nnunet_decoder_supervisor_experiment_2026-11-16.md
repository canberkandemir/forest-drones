# Thermal nnU-Net-inspired decoder supervisor experiment

Date: 2026-11-16
Status: **COMPLETED — NO-GO**

## Research question and scope

This experiment tested whether a bounded nnU-Net-inspired feature decoder can
reduce false negatives in the established thermal DINOv3 ViT-S/16 + Full-MVR
+ FCOS detector. It used ForestPersonsIR train400 (sequence 060), calibration100
(056), and val600 (052/073/077). Locked test sequences 055/076/084 were not
read or evaluated.

The implementation is **not nnU-Net**. nnU-Net is a self-configuring semantic
segmentation framework covering preprocessing, architecture, training and
postprocessing. The bounded adaptation transfers only relevant 2D design
principles from the [nnU-Net paper](https://doi.org/10.1038/s41592-020-01008-z)
and [official implementation](https://github.com/MIC-DKFZ/nnUNet): progressive
contraction/expansion, two-convolution blocks, InstanceNorm, LeakyReLU,
concatenative skips and configurable widths. It uses box detection supervision;
no masks, Dice loss, segmentation deep supervision, ensembling or automatic
dataset fingerprint configuration is claimed.

## Architecture and controlled protocol

The trained Full-MVR output enters a 384→96 stride-16 refinement stage, then
96→160 stride-32 and 160→256 stride-64 encoder stages. The decoder returns
through 256→160→96 learned upsampling, concatenating encoder features and a
block-9 semantic skip, then produces a stride-8 feature with two projected
block-3/6 skips. A 96→384 projection feeds the unchanged shared FCOS head.

All DINOv3 inputs still originate on the stride-16 patch lattice. The stride-8
map is therefore learned refinement, not genuine image-space detail. This is
the principal scientific limitation and prevents attributing the experiment to
a faithful nnU-Net pipeline.

The new arm and historical matched controls all use the same RGB Full-MVR
initial checkpoint (`6c12d9...`), seed 20261110, two epochs, 400 images/epoch,
AdamW 3e-4, weight decay 1e-4, SmoothL1 log-LTRB, all-cell assignment,
geometric centerness and identical cached thermal preprocessing. DINOv3 stays
frozen. Only the MVR readout, decoder and FCOS head are trained. Confidence is
selected on calibration100 for nominal FP/image ≤0.425 and applied unchanged
to val600.

## Validation and W&B

- 17 focused decoder, thermal-data and tracking tests passed; static compilation
  and Git whitespace checks passed.
- A real two-image MPS optimizer smoke had finite losses/gradients and 1.27 GiB
  peak MPS driver allocation.
- Two-epoch loss was 0.7733→0.7017 in 63.37 s.
- Checkpoint SHA-256:
  `5707caef48961a2918f890877a0614974814cc4b04a0da852bf41105318e037b`.
- Online W&B, group `supervisor_priority_thermal_nnunet_decoder`:
  [smoke `32tw4wyw`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/32tw4wyw),
  [training `pdaeb3a6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pdaeb3a6),
  [matched cached evaluation `lln402si`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/lln402si), and
  [end-to-end evaluation `l7bebiy3`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/l7bebiy3).
  All synced zero media and zero artifacts.

## Matched val600 results

The table uses cached FP16 DINOv3 features for an exactly matched head/readout
comparison. The independently measured end-to-end path reproduced the nnU-Net
metrics within numerical precision; its FP/image was 0.515 rather than 0.513.

| Metric | Thermal MVR | Lightweight thermal U-Net | nnU-Net-inspired |
|---|---:|---:|---:|
| AP | **0.4783** | 0.3732 | 0.3627 |
| AP50 | **0.9406** | 0.8366 | 0.8194 |
| AP75 | **0.3799** | 0.2122 | 0.2077 |
| AR@100 | **0.5813** | 0.4928 | 0.5020 |
| Calibration threshold | 0.60 | 0.67 | 0.63 |
| Precision | 0.7131 | 0.4539 | 0.6239 |
| Recall | **0.9817** | 0.8950 | 0.8517 |
| TP / FP / FN | **589 / 237 / 11** | 537 / 646 / 63 | 511 / 308 / 89 |
| False-negative rate | **0.0183** | 0.1050 | 0.1483 |
| R20 | **0.9953** | 0.9906 | 0.8451 |
| R40 | **0.9967** | 0.9241 | 0.9637 |
| FP/image | **0.3950** | 1.0767 | **0.5133** |
| Lying recall (231 GT) | **0.9913** | 0.9740 | 0.8355 |
| Standing recall (369 GT) | **0.9756** | 0.8455 | 0.8618 |

The new decoder found only 3 GT missed by the baseline, while losing 81 GT
that the baseline detected. It therefore does not reduce false negatives at a
comparable false-positive rate and also violates the FP budget.

## Localization and postprocessing

| Val600 GT coverage | Thermal MVR | Lightweight U-Net | nnU-Net-inspired |
|---|---:|---:|---:|
| Raw IoU≥0.50 | **600/600** | 584/600 | 577/600 |
| Raw IoU≥0.75 | **530/600** | 429/600 | 424/600 |
| Top-300 pre-NMS IoU≥0.50 | **599/600** | 584/600 | 573/600 |
| Top-300 pre-NMS IoU≥0.75 | **528/600** | 425/600 | 415/600 |
| Post-NMS IoU≥0.50 | **596/600** | 573/600 | 570/600 |
| Post-NMS IoU≥0.75 | **358/600** | 246/600 | 251/600 |

The primary regression occurs before thresholding and NMS: the new decoder
loses 23 IoU50 and 106 IoU75 raw-coverable GTs relative to the baseline. The
top-300 stage loses another 4/9 and NMS another 3/164 at IoU50/75. NMS is a
secondary problem, not the cause of the decoder failure.

## Cost

| Quantity | Thermal MVR | Lightweight U-Net | nnU-Net-inspired |
|---|---:|---:|---:|
| Trainable parameters | 0.924 M | 1.867 M | 4.733 M |
| Two-epoch training | 29.22 s | 64.24 s | 63.37 s |
| Cached head latency | 9.63 ms | 20.46 ms | 18.06 ms |
| End-to-end median | 264.10 ms | 268.10 ms | 266.75 ms |
| End-to-end p95 | 287.08 ms | 291.86 ms | 278.08 ms |
| End-to-end MPS driver allocation | 1.433 GiB | 1.434 GiB | 1.441 GiB |

## Decision

**NO-GO.** The nnU-Net-inspired arm increases false negatives eight-fold,
reduces AP/AP75/AR and R20/R40, and exceeds FP/image 0.425. Its progressive
decoder is not a viable substitute for missing image-space spatial detail.
Do not extend training, run ablations, or evaluate the locked test. The two
thermal decoder directions are closed as negative results unless new valid
pixel-level supervision or genuine high-resolution encoder features become
available.

Artifacts are under
`$LOGXY_ARTIFACT_ROOT/outputs/forestpersons_ir/thermal_nnunet_supervisor_20261116/`.
