# Phase 6 — ForestPersonsIR thermal generalization and calibration transfer

Date: 2026-11-17
Status: **COMPLETED WITH PRIOR-EXPOSURE LIMITATION**

## Objective and frozen protocol

This phase compares the preselected train1000 frozen and train3000 q/v-LoRA
DINOv3 ViT-S/16 Full-MVR FCOS detectors without training, weight changes, or
threshold recalibration. The immutable protocol was written and hashed before
Phase 6 image inference:

- protocol: `configs/forestpersons_ir_phase6_generalization_protocol_20261117.json`
- protocol SHA-256: `bf0548263e3a165f62863f0fa7edb4dc872c378fbf910ac0e4056746b01a2bf0`
- frozen checkpoint: `62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650`, threshold 0.61
- LoRA checkpoint: `1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383`, threshold 0.58
- preprocessing: unchanged thermal intensity to three equal channels, native
  DINOv3 normalization, short side 672, no contrast enhancement
- inference: stride16, candidate floor 0.001, top300, NMS IoU0.50
- operating metrics: one-to-one matching at IoU0.50; FP/image budget 0.425
- threshold-independent metrics: pooled COCO AP/AP50/AP75 and AR@100

No evaluation-derived threshold may replace 0.61 or 0.58. Per-sequence
thresholds are prohibited. Any evaluation-set sweep is diagnostic only.

## Sequence eligibility audit

The accessible thermal release contains no genuinely untouched sequence after
the completed project phases:

| Role | Sequences |
|---|---|
| Phase 5 training | 045, 046, 047, 048, 059, 060, 062, 063, 068, 069, 078, 079 |
| Calibration | 056 |
| Development validation | 052, 073, 077 |
| Previously evaluated independent test | 055, 076, 084 |
| Genuinely untouched accessible sequence | **none** |

The test set has 1,376 images and 1,577 people. Its audit, manifest, and cleaned
annotations remain unchanged and sequence/path/image-ID/exact-byte disjoint
from the original development split. Physical scene independence beyond the
official sequence identifiers is not verifiable.

Sequences055/076/084 were evaluated previously with an earlier train400 model,
so they are not researcher-unseen. They were never used to train, calibrate,
validate, or select either Phase 5 checkpoint. Under the prompt's explicit
final-assessment provision, Phase 6 uses them once for the two already selected
models after protocol freezing. The result is labeled **previously exposed
locked final assessment**, not a genuinely untouched independent benchmark.

## Aggregate results

The two selected checkpoints were evaluated once on the pooled 1,376-image,
1,577-person test set. These are pooled COCO metrics, not averages of the
three sequence AP values. Operating metrics use the immutable
calibration100-selected thresholds.

| Model | AP | AP50 | AP75 | AR@100 | Precision | Recall | TP / FP / FN | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train1000 frozen, t=0.61 | 0.3678 | 0.8231 | 0.2813 | 0.4798 | 0.6938 | 0.8694 | 1371 / 605 / 206 | 0.9463 | 0.9323 | 0.4397 |
| train3000 LoRA, t=0.58 | 0.3769 | 0.8133 | 0.3335 | 0.4856 | 0.6330 | 0.8662 | 1366 / 792 / 211 | 0.9094 | 0.9611 | 0.5756 |

The frozen model exceeded the 0.425 FP/image target by 0.0147; LoRA exceeded
it by 0.1506. LoRA retained a +0.0091 AP and +0.0521 AP75 advantage, but it
did not retain an operating-recall advantage and produced 187 additional
false positives. Frozen retained the lower-FP operating characteristic.

Pose recalls (Wilson 95% interval) were 0.9346 [0.9021, 0.9568] lying and
0.8527 [0.8320, 0.8712] standing for frozen, versus 0.9003 [0.8627, 0.9285]
and 0.8575 [0.8371, 0.8757] for LoRA. Visibility denominators were
R20 298, R40 591, R70 237 and R100 451.

## Per-sequence results

| Model | Seq. | Images / GT | AP | AP75 | Recall | FN | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen | 055 | 168 / 360 | 0.4331 | 0.3795 | 0.8806 | 43 | 0.2500 |
| LoRA | 055 | 168 / 360 | 0.5163 | 0.5445 | 0.9278 | 26 | 0.3214 |
| frozen | 076 | 511 / 511 | 0.2258 | 0.1092 | 0.7534 | 126 | 0.9276 |
| LoRA | 076 | 511 / 511 | 0.2053 | 0.1132 | 0.6888 | 159 | 1.1194 |
| frozen | 084 | 697 / 706 | 0.4662 | 0.4008 | 0.9476 | 37 | 0.1277 |
| LoRA | 084 | 697 / 706 | 0.4713 | 0.4532 | 0.9632 | 26 | 0.2382 |

Micro recall is the pooled recall in the aggregate table. Unweighted macro
sequence recall/precision/FP-image was 0.8605/0.7379/0.4351 for frozen and
0.8599/0.6819/0.5597 for LoRA. Sequence076 is the dominant calibration
failure for both models and accounts for 474/605 frozen and 572/792 LoRA
false positives. Sequence AP values are retained as diagnostics and are not
averaged into aggregate AP.

## Calibration transfer

| Split | Model | AP | AP75 | Recall | FP/image |
|---|---|---:|---:|---:|---:|
| calibration100 / seq056 | frozen | 0.4051 | 0.2854 | 0.8429 | 0.3700 |
| calibration100 / seq056 | LoRA | 0.5003 | 0.6209 | 0.8482 | 0.4000 |
| val600 / seq052,073,077 | frozen | 0.5435 | 0.5622 | 0.9933 | 0.2250 |
| val600 / seq052,073,077 | LoRA | 0.5780 | 0.6095 | 0.9983 | 0.3650 |
| locked final / seq055,076,084 | frozen | 0.3678 | 0.2813 | 0.8694 | 0.4397 |
| locked final / seq055,076,084 | LoRA | 0.3769 | 0.3335 | 0.8662 | 0.5756 |

The calibration thresholds did not transfer uniformly across acquisition
sequences. Relative to val600, frozen lost 0.1239 recall and gained 0.2147
FP/image; LoRA lost 0.1321 recall and gained 0.2106 FP/image. Median TP scores
were stable-to-higher on the test set (frozen 0.8002, LoRA 0.8088), but median
FP scores also shifted upward from 0.6668/0.6319 on val600 to
0.6967/0.6948. The error is therefore sequence-dependent score calibration,
not a uniform reduction in all confidence scores.

Evaluation-derived sweeps are non-deployable diagnostics only. They show that
thresholds 0.62 frozen and 0.64 LoRA would produce 0.4033 and 0.4092 FP/image,
with recalls 0.8662 and 0.8567. These thresholds were not substituted for the
predeclared operating points and must not be used as test-calibrated settings.

## Error and localization analysis

At the locked thresholds, one-to-one pairing found 1,317 people detected by
both models, 54 frozen-only, 49 LoRA-only and 157 missed by both. The overlap
by visibility was:

| Visibility | GT | Both | Frozen only | LoRA only | Missed both |
|---:|---:|---:|---:|---:|---:|
| 20 | 298 | 263 | 19 | 8 | 8 |
| 40 | 591 | 550 | 1 | 18 | 22 |
| 70 | 237 | 194 | 14 | 6 | 23 |
| 100 | 451 | 310 | 20 | 17 | 104 |

The saved candidate files are post-top300 and post-NMS. Within that scope,
frozen had mean/median best IoU 0.7097/0.7401, 1,423 GT with a candidate at
IoU>=0.50 and 736 at IoU>=0.75. LoRA had 0.7132/0.7497, 1,403 and 788,
respectively. LoRA therefore improved strict localization coverage by 52 GT
and score-IoU Spearman correlation from 0.341 to 0.478, while losing 20
IoU>=0.50 candidate-covered GT.

Miss decomposition at the locked operating point attributes frozen's 206
misses to 154 lacking a saved candidate at IoU>=0.50, 49 confidence-below-
threshold cases and three one-to-one conflicts. LoRA's 211 comprise 174, 33
and four. This supports a mixed localization/coverage and calibration failure;
it does not support an NMS-specific causal claim because pre-NMS identities
were not retained. The 12 local gallery examples show difficult scale/extent
ambiguity and multiple nearby candidate boxes, but semantic labels for
background structures or thermal clutter are unavailable, so object-type FP
causes remain hypotheses rather than verified categories.

By size, both models missed 21/126 small, 88/1,336 medium and 48/115 large GT.
LoRA-only/frozen-only counts were 11/1 small, 36/39 medium and 2/14 large.
The unexpectedly high jointly missed large count is consistent with the
visibility/pose and sequence shift, not simply a tiny-object failure.

## Sequence052 development diagnostic

This section uses existing val600 predictions only and is not an independent
result. Sequence052 contains 200 images and 200 GT. Both models detect every
GT at the locked threshold, but frozen produces 87 FP (0.435/image) and LoRA
136 FP (0.680/image). Frozen/LoRA output 287/336 operating detections, or
1.435/1.680 per image.

LoRA improves median matched IoU from 0.8056 to 0.8124 and saved IoU>=0.75
coverage from 138 to 145 GT. Its FP boxes are smaller (median area 1,369 px²
versus 1,846 px²) and lower-scored (median 0.647 versus 0.674), but the lower
fixed threshold admits 49 more of them. Only 1 frozen and 3 LoRA false
positives have best GT IoU>=0.50; therefore most are not duplicate matches to
the annotated person. NMS behavior cannot be isolated from the preserved
post-NMS files. The evidence supports a sequence-specific background-score
sensitivity plus threshold-transfer issue; identifying exact background
object classes requires dedicated annotation rather than visual inference.

## Runtime, memory, and model size

| Model | Median / p95 latency | Peak MPS driver memory | Total params | Training-time trainable params | Checkpoint |
|---|---:|---:|---:|---:|---:|
| frozen | 254.53 / 262.15 ms | 1.43 GiB | 22,520,166 | 923,622 | 10.67 MiB |
| LoRA | 259.93 / 288.99 ms | 1.43 GiB | 22,593,894 | 997,350 incl. 73,728 LoRA | 11.61 MiB |

These are inference measurements; the trainable counts describe Phase 5
training and are not inference memory. LoRA added 2.1% median latency in this
run and did not change the observed peak MPS driver allocation.

Online W&B runs in project `logxy`, group `phase6_thermal_generalization`:

- frozen: `1tj2ilc4`
- LoRA: `sq4wjdo3`

Only metrics/configuration were logged; no images, datasets, predictions,
checkpoints, galleries or model artifacts were uploaded.

## Limitations and implications

- No genuinely untouched accessible thermal sequence exists. The result is a
  fixed-protocol, previously exposed locked final assessment, not a new
  researcher-unseen generalization benchmark.
- Official sequence IDs establish split separation and exact image/path checks
  found no overlap. Physical scene independence beyond those identifiers is
  not verifiable from available metadata.
- Both aggregate validation results concealed severe sequence dependence.
  Sequence076 alone breaks the FP budget for both selected models.
- LoRA's AP75/localization benefit transfers, especially on sequences055 and
  084, but its calibration and IoU>=0.50 coverage are less robust. Frozen is
  the more conservative operating model, though it narrowly exceeds the test
  FP budget.
- The next research priority should be acquisition-aware calibration assessed
  on newly acquired, genuinely untouched sequences, with a calibration split
  separate from the final test. A second priority is training-data coverage of
  sequence076-like thermal appearance. Neither should be tuned on the present
  055/076/084 results.

Local, uncommitted raw outputs are under
`$LOGXY_ARTIFACT_ROOT/outputs/forestpersons_ir/phase6_thermal_generalization_20261117`.
Repository benchmark summaries contain metrics and provenance only.
