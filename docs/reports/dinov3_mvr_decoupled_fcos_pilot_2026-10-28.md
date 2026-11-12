# DINOv3 Full-MVR decoupled FCOS pilot

**Date:** 2026-10-28
**Status:** Completed two-epoch train5000 pilot
**Decision:** **NO-GO for a 20-epoch comparison**

## Question

Does splitting the existing shared FCOS tower into independent classification
and regression/centerness towers improve localization while preserving
low-visibility recall and the operating false-positive budget?

## Controlled design

Both arms started from the same trained Frozen DINOv3 Full-MVR-FCOS checkpoint:

`outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt`

The source checkpoint SHA-256 recorded by both runs is
`6c12d9b4d19eb42808ba2550065d5605f96901ad38b88abbf9e429b013e3b6d9`.
Both arms used the same train5000 manifest, cached layers 3/6/9/12, seed
20261012, AdamW settings, sample order, 5,000 optimizer steps per epoch,
FCOS targets and losses, top-300 decoding, NMS 0.50, and two additional epochs.

- **Shared control:** historical shared tower; 923,622 trainable parameters.
- **Decoupled:** classification uses the trained shared tower; a new regression
  tower was initialized as an exact clone of it; box and centerness predictors
  use regression features. Existing readout and predictor weights were reused.
  It has 1,385,702 trainable parameters (+462,080, +50.0%).

The default `tower_mode="shared"` keeps the historical module names, state dict,
forward computation, decoding, and checkpoints unchanged.

Calibration thresholds were selected independently for each arm on the disjoint
calibration200 split. They were applied unchanged to val600. Calibration200 and
val600 have zero image overlap. val600 is repeatedly inspected and is not an
independent final test.

## Training

| Arm | Epoch-1 loss | Epoch-2 loss | Runtime | Peak MPS driver memory |
|---|---:|---:|---:|---:|
| Shared | 0.6238 | 0.6211 | 822.7 s (13.7 min) | 1.099 GiB |
| Decoupled | 0.6238 | 0.6211 | 892.2 s (14.9 min) | 1.099 GiB |

Both runs completed 10,000 optimizer steps with finite losses. Each epoch used
all 5,000 unique images, 50,525 positive cells, 7 center fallbacks, and 121
multi-GT overwrites. Image and annotation visibility exposure was identical.

## Val600 ranked metrics

These metrics use all saved predictions above the fixed 0.001 candidate floor
and are independent of the selected operating threshold.

| Model | AP | AP50 | AP75 | AR@100 | IoU>=.50 GT | IoU>=.75 GT | Score/IoU Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 20-epoch source checkpoint | 0.3533 | 0.8082 | 0.2362 | 0.4846 | 704 | 323 | 0.205 |
| Shared +2 epochs | 0.3427 | 0.7842 | 0.2254 | 0.4810 | 702 | 316 | 0.196 |
| Decoupled +2 epochs | 0.3535 | 0.8085 | 0.2356 | 0.4776 | 702 | 319 | 0.229 |

Relative to the matched continued control, decoupling gained AP +0.0108, AP50
+0.0244, AP75 +0.0102, and three IoU>=0.75 GT, but lost AR@100 -0.0035. Relative
to the source checkpoint—the state both arms started from—AP/AP50/AP75 were
effectively unchanged, IoU>=0.75 coverage was four lower, and AR@100 fell 0.0071.
This is not evidence of a meaningful localization improvement.

## Calibration-locked operating points on val600

The budget column is the calibration200 target. Actual val600 FP/image is
reported explicitly; no threshold was selected using val600 labels.

| Arm | Calibration target | Threshold | Recall | R20 | R40 | Precision | Actual FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared | 0.15 | 0.68 | 0.6996 | 0.4598 | 0.6235 | 0.8438 | 0.1617 |
| Decoupled | 0.15 | 0.68 | 0.7463 | 0.4943 | 0.6824 | 0.8470 | 0.1683 |
| Shared | 0.25 | 0.63 | 0.7770 | 0.5517 | 0.7176 | 0.7618 | 0.3033 |
| Decoupled | 0.25 | 0.64 | 0.8104 | 0.5862 | 0.7706 | 0.8072 | 0.2417 |
| Shared | 0.35 | 0.61 | 0.7997 | 0.5805 | 0.7529 | 0.7278 | 0.3733 |
| Decoupled | 0.35 | 0.59 | 0.8465 | 0.6322 | 0.8235 | 0.7296 | 0.3917 |
| Shared | 0.425 | 0.59 | 0.8251 | 0.6034 | 0.7941 | 0.7087 | 0.4233 |
| Decoupled | 0.425 | 0.56 | 0.8558 | 0.6494 | 0.8471 | 0.6856 | **0.4900** |

At the predeclared calibration target 0.425, decoupling recovered 32 GT and lost
9 relative to the control, but its transferred operating point violated the
val600 FP limit. The calibration-0.35 point remains below 0.425 FP/image and is
promising for recall, but treating it as the preferred val600 point after seeing
these results would be test-set selection. It is reported only as a diagnostic.

## Latency and cost

Cached MVR readout/head latency was 15.2 ms/image for shared and 23.4 ms/image
for decoupled (+54%). This excludes frozen-backbone feature extraction and cache
I/O. Decoupled training was 8.5% slower and used 50% more head parameters; peak
reported MPS driver memory was unchanged at this scale.

## Decision

**NO-GO for a full 20-epoch decoupled-tower comparison.** The two-epoch pilot
improved confidence ranking and operating recall relative to a shared control
that itself regressed during continuation. It did not improve the primary
localization evidence relative to the original source model: AP75 was flat,
AR@100 fell, and IoU>=0.75 coverage fell. The nominal 0.425 calibration lock
also transferred to excessive val600 false positives.

Two epochs are preliminary, so this does not prove separate towers can never
help. It does show insufficient benefit to justify the requested 20-epoch cost
under the stated decision priority. Preserve the implementation as an optional
ablation and do not replace the historical shared head.

## Validation and artifacts

- Focused tests: 27 passed.
- Shared checkpoint:
  `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/decoupled_fcos_pilot/train5000_shared_cont_e2_seed20261012_20261028/`
- Decoupled checkpoint:
  `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/decoupled_fcos_pilot/train5000_decoupled_cont_e2_seed20261012_20261028/`
- Canonical evaluation:
  `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/decoupled_fcos_pilot/evaluation_calibration200_val600_20261028_rerun2/`
- Machine-readable outputs: `summary.json`, `val600_locked_metrics.csv`, and
  four COCO prediction files.

Two preserved preflight artifacts are non-canonical: the first smoke stopped
before an optimizer step because an obsolete cache directory was supplied, and
the first documentation-label evaluation rerun was interrupted by the command
wrapper. Neither contributes metrics to this report.
