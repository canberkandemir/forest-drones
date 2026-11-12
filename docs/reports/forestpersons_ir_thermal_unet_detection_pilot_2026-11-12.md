# ForestPersonsIR thermal U-Net detection pilot

Date: 2026-11-12
Status: **COMPLETED — NO-GO**

## Question and safeguards

This bounded experiment tested whether the existing lightweight U-Net-style
decoder improves the thermal-adapted frozen DINOv3 ViT-S/16 + Full-MVR + FCOS
detector. It used only the sequence-disjoint development protocol: train400
(sequence 060), calibration100 (056), and val600 (052/073/077). The previously
observed official test sequences 055/076/084 were not read, cached, evaluated,
or used for decisions.

Both arms started from the same preserved RGB Full-MVR checkpoint
(`6c12d9...`), used seed 20261110, two epochs, 400 images/epoch, AdamW LR
3e-4, weight decay 1e-4, SmoothL1 log-LTRB, all-cell assignment, geometric
centerness, and identical grayscale-intensity-to-RGB preprocessing. The
historical thermal baseline is the matched control; it already used this exact
budget and initialization.

## Architecture

The experimental arm keeps DINOv3 frozen and trains:

- the existing four-layer Full-MVR readout over blocks 3/6/9/12;
- a 384→128 bottleneck and three independent 384→32 semantic skip paths;
- learned 2× transposed-convolution upsampling to a stride-8 grid;
- 224→384 convolutional fusion plus depthwise refinement;
- the unchanged shared FCOS classification, regression and centerness head.

The decoder has no raw-image spatial-prior branch: every skip begins on the
same stride-16 DINOv3 patch lattice. It is therefore a lightweight detection
adaptation, not the segmentation-specific Dino U-Net architecture.

## Validation and execution

- 24 focused thermal/decoder/evaluation/W&B tests passed; 14 focused tests
  passed again after adding pre-NMS top-300 coverage diagnostics.
- A real two-image MPS optimizer smoke produced finite losses and gradients,
  with 1.157 GiB peak MPS driver memory.
- The full two-epoch run was finite: loss 0.7359→0.6702 in 64.24 s.
- Calibration100 and val600 frozen-feature extraction took 25.86 s and
  157.50 s. The strictly required evaluation cache occupies 4.7 GB.
- One initial cached evaluation (`3tg4ufrp`) stopped after inference because a
  report-only key still assumed `calibration200`. No model artifact changed.
  The bug was fixed, tested, and the authoritative rerun is `t836p8e9`.

W&B online runs (metrics/configuration only, zero media/artifacts):

- smoke: <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/476xn1qd>
- training: <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/5pjmlqus>
- authoritative cached evaluation: <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/t836p8e9>
- end-to-end evaluation: <https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/us0wzjg1>

Decoder checkpoint SHA-256:
`0c3bf8be0d0514fde7d86aaf73a74676c606f03c02dc2d4b76f5ff43de959a22`.

## Matched val600 results

Thresholds were selected independently on calibration100 under the nominal
FP/image ≤0.425 rule and applied unchanged to val600.

| Metric | Thermal MVR baseline | Thermal U-Net | Delta |
|---|---:|---:|---:|
| AP | 0.4783 | 0.3732 | -0.1051 |
| AP50 | 0.9406 | 0.8366 | -0.1040 |
| AP75 | 0.3799 | 0.2122 | -0.1676 |
| AR@100 | 0.5813 | 0.4928 | -0.0885 |
| Calibration threshold | 0.60 | 0.67 | — |
| Recall | 0.9817 | 0.8950 | -0.0867 |
| R20 | 0.9953 | 0.9906 | -0.0047 |
| R40 | 0.9967 | 0.9241 | -0.0726 |
| FP/image | 0.3950 | **1.0767** | +0.6817 |
| Lying recall | 0.9913 | 0.9740 | -0.0173 |
| Standing recall | 0.9756 | 0.8455 | -0.1301 |

The paired operating-point comparison found 533 people with both models,
4 decoder-only detections, and 56 baseline-only detections. The decoder fails
the FP budget and does not improve any primary metric.

## Proposal, ranking and NMS analysis

| Val600 stage (IoU50 / IoU75 GT coverage) | Baseline | Thermal U-Net |
|---|---:|---:|
| All decoded grid boxes | 600 / 530 | 584 / 429 |
| Score-ranked top-300 before NMS | 599 / 528 | 584 / 425 |
| Saved after NMS | 596 / 358 | 573 / 246 |

The dominant failure appears before postprocessing: relative to baseline, the
decoder loses 16 IoU50-covered and 101 IoU75-covered GTs on the raw grid.
Top-300 ranking removes only 0/4 additional decoder GTs at IoU50/75, so the
candidate limit is not the main cause. The final NMS path removes another
11/179 decoder GT coverages, versus 3/170 for the baseline. Thus NMS compounds
the problem but cannot explain the raw localization regression.

Pre-NMS top-300 score–IoU Spearman increases slightly from 0.2613 to 0.2860,
and post-NMS correlation from 0.1454 to 0.2045. This does not translate into a
usable operating point: at the calibration-selected threshold, decoder
TP/FP/FN is 537/646/63 versus 589/237/11 for baseline. The principal issues
are weaker box coverage and poor cross-sequence confidence calibration, not a
simple ranking-only defect.

## Cost

| Quantity | Baseline | Thermal U-Net |
|---|---:|---:|
| Trainable parameters | 923,622 | 1,867,494 |
| Two-epoch training | 29.22 s | 64.24 s |
| Cached head latency | 9.22 ms/image | 20.25 ms/image |
| End-to-end median latency | 264.10 ms/image | 268.10 ms/image |
| End-to-end p95 latency | 287.08 ms/image | 291.86 ms/image |
| Peak end-to-end MPS driver memory | 1.433 GiB | 1.434 GiB |

DINOv3 dominates end-to-end latency, so the 2.20× cached-head slowdown appears
as a smaller 1.5% end-to-end increase. It still provides no accuracy benefit.

## Decision and next step

**NO-GO.** The thermal decoder materially reduces AP75, AP, AR@100, recall,
R40 and raw/post-NMS localization coverage, while exceeding FP/image ≤0.425.
Do not extend epochs, seeds, architecture variants, or evaluate this candidate
on the already-observed official test set.

The next scheduled step should be an annotation-feasibility gate for thermal
U-Net segmentation, not training. The current official ForestPersonsIR JSONs
contain 79,990 annotations across train/val/test and **zero segmentation
fields or non-empty masks**. A valid segmentation experiment therefore needs
author-provided masks or a separately approved weak/pseudo-mask protocol.
Do not proceed directly to the advanced Dino U-Net architecture until that
supervision question is resolved and a genuinely new image-space spatial-prior
mechanism is justified.
