# Phase 5 — ForestPersonsIR thermal data scaling

Date: 2026-11-16 to 2026-11-17
Status: **COMPLETED**

## Research questions

This controlled matrix tests whether more in-domain thermal training data
improves frozen DINOv3 Full-MVR FCOS and q/v LoRA adaptation, and whether LoRA's
Phase 4 localization gain can be retained with calibration-only false-positive
control. It does not use the locked test sequences and does not make a Phase 6
decision.

## Data eligibility and isolation

The accessible official revision
`19ae63eadbaabf83e72ac499be3f9fb554f287a1` contains 9,347 thermal images:
6,583 train, 1,388 validation, and 1,376 locked test. The Phase 5 training pool
excludes calibration sequence 056, development-validation sequences 052/073/077,
and locked-test sequences 055/076/084. Locked-test image payloads were not read
or materialized for this experiment. The verified eligible train pool contains
6,476 images from sequences 045, 046, 047, 048, 059, 060, 062, 063, 068, 069,
078, and 079.

All selected files are readable 640×480, 8-bit thermal-intensity images stored
as equal RGB channels. Five zero-area annotations in train3000 were excluded
with an explicit audit trail. There are no exact duplicate files within
train3000 or between training and development splits. Low-texture thermal images
made dHash≤2 non-specific: an independent pixel/SSIM check of the first 200
flagged pairs found maximum SSIM 0.7416, median SSIM 0.6509, maximum correlation
0.9004, and minimum MAE 8.35; none was near-identical. Sequence disjointness is
verified, but physical scene independence beyond directory sequence IDs is not.

The subsets are deterministic and strictly nested:

| Subset | Images | People | Sequences | Visibility 20/40/70/100 | Lying/standing | Manifest SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| train400 | 400 | 1,109 | 1 (060) | 326/656/67/60 | 338/771 | `4c2be72d9015761ca2784437e76fc63dec9a082e66bd547cbae7b13c2c6c7ce4` |
| train1000 | 1,000 | 2,338 | 12 | 536/1,356/181/265 | 577/1,761 | `80b805c11c8e0833497f441b67a0a7faf5e0665e30b63cb5cb30cf3e87e31d9f` |
| train3000 | 3,000 | 6,770 | 12 | 1,387/3,867/521/995 | 1,512/5,258 | `0095511048f2cd76857342290ce5af4c724eb4235036819d11874becd03a6063` |

train400→train1000 changes both image count and acquisition diversity;
train1000→train3000 holds the sequence set fixed and primarily increases sample
count within those sequences. Causal claims about data volume are therefore
restricted to the latter comparison. All eligible folders are labeled FPV,
summer, forest; diversity increases across acquisition sequences, not across
verified season or place categories.

## Matched protocol

Both arms start from the same preserved thermal-adapted Full-MVR FCOS head
(`2d96582c6cdb8876b3985d1e75b3e4a0d2de24c4b6b48a4c9d9a8ce8f0267d34`).
DINOv3 ViT-S/16 uses blocks 3/6/9/12, short side 672, the canonical final
layer, unchanged all-cell assignment, focal classification, SmoothL1(log-LTRB)
regression, and geometric centerness. The frozen arm trains only the 923,622
head parameters. The LoRA arm additionally trains 73,728 q/v adapter parameters
(rank 4, alpha 16, dropout 0.05); pretrained base weights remain frozen.

AdamW uses head LR 3e-4, LoRA LR 1e-4, weight decay 1e-4, gradient accumulation
4, and seed 20261116. Every matrix cell receives exactly 750 optimizer steps and
3,000 image exposures:

| Scale | Epoch realization |
|---|---|
| train400 | 7 full epochs + first 200 images of epoch 8 |
| train1000 | 3 full epochs |
| train3000 | 1 full epoch |

The final 750-step checkpoint is predeclared; validation does not select among
epochs. Calibration100 sequence056 selects each confidence threshold using the
existing highest-recall point at FP/image≤0.425. That threshold is frozen before
one val600 evaluation on sequences052/073/077. Validation-only matched-FP curves
are explicitly non-deployable diagnostics. Saved candidates are post-top300 and
post-NMS; pre-NMS attribution is unavailable.

## Training and W&B

| Scale | Arm | Final loss | Runtime | Peak MPS | Checkpoint SHA-256 | W&B |
|---|---|---:|---:|---:|---|---|
| 400 | Frozen | 0.6671 | 907.4 s | 1.46 GiB | `205b0fc727c5d2286fdb4cfa5112e8412b16b0109313c531c1103fe99a085e83` | `27063viq` |
| 400 | LoRA | 0.6698 | 1,856.1 s | 3.36 GiB | `39227efb2f4963d7491c0396011eaa975b65cdd23d8d04fc04d8603047660c06` | `49l1nke5` + resumed `70o2tdt0` |
| 1,000 | Frozen | 0.7026 | 849.8 s | 1.46 GiB | `62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650` | `p24knhnf` |
| 1,000 | LoRA | 0.7007 | 1,896.7 s | 3.36 GiB | `d1e7c46dc4a242f561b20383c5dac0b8ba9f5ed1af20c985e38b61ea5ffb5993` | `hcbqqqfx` |
| 3,000 | Frozen | 0.7242 | 876.1 s | 1.46 GiB | `78f64a49e3c10cec193465b0d8544f2a8767e6f2afe31f5c0ca7fb89eb8c09ed` | `dmxeolgt` |
| 3,000 | LoRA | 0.7205 | 1,821.0 s | 3.36 GiB | `1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383` | `7shv2ffj` |

The train400 LoRA process was interrupted after epoch 2. It resumed from the
preserved optimizer/model state and completed the same deterministic 750-step
budget; the interruption and both W&B run IDs are retained rather than hidden.

All actual runs required online W&B initialization and uploaded configuration
and scalar metrics only, with zero media or model artifacts.

Evaluation W&B IDs in table order are `wom4hpfl`, `0idp5cqk`, `habc9xr5`,
`dvhhmncv`, `ofwvyhan`, and `6lqisblp`. Smoke-test IDs were `am8ljmgk` and
`ory86vg8`. Every run used project `logxy`, group
`phase5_thermal_data_scaling`, and the CoreWeave-hosted W&B endpoint already
configured for the project account.

## Calibration-locked val600 results

| Scale | Arm | AP | AP50 | AP75 | AR@100 | Recall | Precision | FN | FP/img | R20 | R40 | Threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | Frozen | 0.4662 | 0.9053 | 0.4242 | 0.5910 | 0.9900 | 0.6520 | 6 | **0.5283** | 0.9953 | 0.9934 | 0.57 |
| 400 | LoRA | 0.4949 | 0.9176 | 0.4679 | 0.6148 | 0.9900 | 0.6117 | 6 | **0.6283** | 0.9906 | 1.0000 | 0.54 |
| 1,000 | Frozen | 0.5435 | 0.9698 | 0.5622 | 0.6372 | 0.9933 | 0.8153 | 4 | **0.2250** | 1.0000 | 1.0000 | 0.61 |
| 1,000 | LoRA | 0.5464 | 0.9688 | 0.5619 | 0.6382 | 0.9950 | 0.7280 | 3 | **0.3717** | 1.0000 | 1.0000 | 0.59 |
| 3,000 | Frozen | 0.5485 | 0.9808 | 0.5461 | 0.6352 | 0.9983 | 0.8117 | 1 | **0.2317** | 1.0000 | 1.0000 | 0.60 |
| 3,000 | LoRA | **0.5780** | **0.9809** | **0.6095** | **0.6605** | **0.9983** | 0.7323 | 1 | **0.3650** | **1.0000** | **1.0000** | 0.58 |

Bold FP/image values indicate the measured operating point; train400 values
exceed 0.425 despite satisfying the budget on calibration100. Both train1000
and train3000 arms satisfy the aggregate val600 budget.

## Visibility, pose, localization, and sequence analysis

Data scaling from 400 to 1,000 images produced the largest change, but it also
introduced eleven additional acquisition sequences. Frozen AP/AP75 rose
0.4662→0.5435/0.4242→0.5622 and LoRA rose
0.4949→0.5464/0.4679→0.5619. At train1000, LoRA and frozen localization were
effectively tied; LoRA gained one TP but used 0.1467 more FP/image.

With the sequence set held fixed, train1000→train3000 gave a smaller frozen AP
gain (+0.0050) and an AP75 decrease (-0.0161), while reducing FN 4→1. LoRA
benefited more: AP +0.0316, AP75 +0.0476, AR@100 +0.0223, and FN 3→1.
train3000 LoRA is the strongest ranking/localization model. train1000 frozen is
the most conservative practical operating point (0.225 FP/image with 0.9933
recall).

Saved post-NMS/top300 candidate IoU≥0.75 coverage was 386/408 (train400
frozen/LoRA), 442/444 (train1000), and 435/461 (train3000). Thus the train3000
LoRA AP75 gain is accompanied by 26 additional accurately localized GT
candidates over its frozen control, not only a threshold change. Best-candidate
score–IoU rank correlations remained weak (0.199/0.210, 0.099/0.060,
0.160/0.145), so ranking quality remains a limitation.

The saved-candidate diagnostic found 3/4 GT with no IoU50 candidate at
train400 frozen/LoRA, 0/1 at train1000, and 0/0 at train3000. The corresponding
counts with an IoU50 candidate below the locked threshold were 10/11, 7/5 and
6/3. These are candidate-level upper-bound categories, not a complete causal
decomposition of one-to-one operating-point false negatives.

Calibration transfer improved materially with larger data. At the locked
calibration thresholds, both train400 arms overshot the aggregate budget;
train1000 and train3000 did not. Validation-only matched-FP diagnostics (not
deployable selection) gave recall/FP-image of 0.9867/0.4017 and 0.9850/0.3967
at train400, 0.9967/0.3900 and 0.9950/0.4233 at train1000, and 1.0000/0.3917
and 0.9983/0.4100 at train3000, for frozen/LoRA respectively.

At train3000 both arms detect the same 599 GT and miss the same single
visibility70, lying, small-area person. R20 and R40 are 1.0 for all train1000
and train3000 arms. Per-sequence recall for train3000 LoRA is 1.0000/0.9950/
1.0000 on sequences052/073/077. Its FP/image is 0.680/0.270/0.145, showing that
the aggregate budget masks a remaining sequence052 calibration problem. Frozen
train3000 has the same recall pattern with 0.515/0.100/0.080 FP/image.

Pose recall at train3000 is identical for both arms: lying 0.9957 (230/231)
and standing 1.0000 (369/369). No unsupported pose category is inferred.

## Cost and limitations

Frozen training required 849.8–907.4 seconds and 1.46 GiB peak MPS driver
memory. LoRA required 1,821.0–1,896.7 seconds and 3.36 GiB, about 2.1× the
training time and 2.3× the peak memory for the matched budget. Median full
online validation inference was approximately 0.270 s/image for frozen and
0.263–0.285 s/image for LoRA; observed evaluation memory was 1.43 GiB for all
arms. The adapters therefore primarily add training cost, not a meaningful
inference-latency penalty in these measurements.

- The experiment uses one seed; differences may include seed variance.
- Equal exposure controls optimization compute, but smaller sets repeat images
  more often and larger sets see more unique examples.
- train400 versus larger sets also changes sequence diversity.
- val600 has been used throughout development and does not establish independent
  environmental generalization.
- The locked test was deliberately not accessed; no Phase 5 test claim is made.
- Candidate-localization diagnostics use saved post-NMS/top300 predictions and
  cannot quantify candidates removed before NMS.

## Conclusions and Phase 6 recommendation

Additional verified thermal data improves both variants, sharply from
train400 to train1000 and more selectively from train1000 to train3000. LoRA's
localization advantage reappears at train3000 and its aggregate calibrated
operating point now satisfies the 0.425 FP/image target. However, sequence052
still exceeds the budget and the experiment has one seed on a repeatedly used
development set, so this is not independent-generalization evidence.

For Phase 6, preserve both train3000 LoRA (best AP/AP75/AR) and train1000 frozen
(best efficiency/FP trade-off). The next scientifically useful action is a
predeclared, sequence-aware calibration robustness study or a genuinely fresh
authorized sequence evaluation—not another architecture search and not tuning
on the locked historical test.
