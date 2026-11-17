# Phase 8 — Thermal NMS and localization-quality refinement

## Scope and status

Phase 8 tested inference-only candidate selection for the established
ForestPersonsIR thermal Full-MVR FCOS detectors. Neither detector was retrained
or modified. Sequence056 was split chronologically into fit50 (audit only) and
tune50 (threshold selection); val600 sequences052/073/077 were used for the
fixed exploratory comparison. Previously exposed locked sequences055/076/084
were not accessed. These are development findings, not independent
generalization evidence.

The immutable protocol is
`configs/forestpersons_ir_phase8_nms_protocol_20261117.json`, SHA-256
`0e6cd4be8a2f3f0126f75afae28d4bb810d4f8821b5f740cc145cc45498712c8`.

## Models

| Model | Checkpoint | SHA-256 |
|---|---|---|
| train1000 frozen | `phase5_thermal_scaling_20261116/train1000_frozen_steps750/final.pt` | `62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650` |
| train3000 q/v-LoRA | `phase5_thermal_scaling_20261116/train3000_lora_r4_steps750/final.pt` | `1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383` |

## Raw-candidate export and baseline reproduction

The optional export records every FCOS grid candidate, class and centerness
scores, original-image boxes, resized-coordinate NMS boxes, validity masks,
flat indices, canonical top-300 membership and post-NMS indices. Default
inference remains unchanged. Raw predictions are local-only.
The detector has one FCOS grid, so the flat grid index is the available level
identifier; there are no separate FPN level IDs to record.

Two discrepancies were found and corrected before any comparison was accepted:

1. valid-only export removed invalid boxes before canonical top-k selection;
2. the first all-grid export replayed NMS on clipped original-coordinate boxes,
   while canonical inference performs NMS in resized coordinates before
   scaling and clipping.

The final export reproduces canonical outputs on all 100 calibration and 600
validation images for both models: zero count/order mismatches, zero box delta,
and maximum score deltas of `1.19e-7` (frozen) and `1.79e-7` (LoRA). The failed
and superseded W&B runs remain preserved.

## Candidate coverage and NMS attribution

| Model | Raw/top-300 IoU50 | Raw/top-300 IoU75 | Hard-NMS IoU50 | Hard-NMS IoU75 | IoU75 GT lost at NMS |
|---|---:|---:|---:|---:|---:|
| Frozen | 600 | 547 | 600 | 442 | 105 |
| LoRA | 600 | 563 | 600 | 461 | 102 |

Top-300 selection loses no covered GT at either IoU level. The 105/102 strict
coverage losses therefore occur at NMS, while IoU50 coverage remains complete.
Tracing each GT's best raw candidate shows that hard NMS suppresses that best
candidate for 521 frozen and 539 LoRA GT. Among these, 295 and 283 respectively
are suppressed by a candidate whose GT IoU is more than 0.05 worse; the rest
are similarly localized duplicates. These lifecycle counts are larger than
the strict-coverage losses because another retained candidate often still
covers the same GT at IoU75.

For suppressed best candidates, the median suppressor-minus-suppressed score is
0.299 frozen and 0.283 LoRA, while the suppressed candidate is better localized
by median IoU 0.059 and 0.052. Median mutual box IoU is 0.877 and 0.891. The
best-candidate suppressions are concentrated in visibility40 (271/278) and
visibility20 (178/184), and mostly medium-size GT (446/464), but these counts
reflect dataset composition and are not normalized failure rates.

## Fixed postprocessing comparison on val600

All thresholds below were selected on tune50 only. AP/AR use complete ranked
outputs; precision, recall, FN and FP/image use the frozen threshold. The FP
budget is 0.425/image.

### Train1000 frozen

| Method | Thr. | AP | AP75 | AR@100 | Precision | Recall | FN | R20/R40 | FP/image | Post IoU75 | Median post ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard NMS 0.50 | 0.59 | 0.5435 | 0.5622 | 0.6372 | 0.7677 | 0.9967 | 2 | 1.000/1.000 | 0.3017 | 442 | 0.141 |
| Hard NMS 0.40 | 0.57 | 0.5441 | 0.5630 | 0.6355 | 0.7275 | 0.9967 | 2 | 1.000/1.000 | 0.3733 | 441 | 0.160 |
| Hard NMS 0.60 | 0.59 | 0.5431 | 0.5608 | 0.6392 | 0.7484 | 0.9967 | 2 | 1.000/1.000 | 0.3350 | 443 | 0.137 |
| Linear Soft-NMS 0.50 | 0.59 | 0.5437 | 0.5628 | 0.6555 | 0.7677 | 0.9967 | 2 | 1.000/1.000 | 0.3017 | 503 | 10.300 |
| Gaussian Soft-NMS 0.50 | 0.57 | 0.5460 | 0.5652 | 0.6627 | 0.7438 | 0.9967 | 2 | 1.000/1.000 | 0.3433 | 498 | 9.464 |
| Local consensus + hard NMS | 0.56 | 0.5454 | 0.5646 | 0.6372 | 0.7284 | 0.9967 | 2 | 1.000/1.000 | 0.3717 | 443 | 1.522 |

### Train3000 LoRA

| Method | Thr. | AP | AP75 | AR@100 | Precision | Recall | FN | R20/R40 | FP/image | Post IoU75 | Median post ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard NMS 0.50 | 0.54 | 0.5780 | 0.6095 | 0.6605 | 0.6550 | 1.0000 | 0 | 1.000/1.000 | 0.5267 | 461 | 0.145 |
| Hard NMS 0.40 | 0.52 | 0.5782 | 0.6096 | 0.6600 | 0.6276 | 1.0000 | 0 | 1.000/1.000 | 0.5933 | 461 | 0.150 |
| Hard NMS 0.60 | 0.56 | 0.5784 | 0.6153 | 0.6622 | 0.6597 | 0.9983 | 1 | 1.000/1.000 | 0.5150 | 465 | 0.149 |
| Linear Soft-NMS 0.50 | 0.54 | 0.5782 | 0.6101 | 0.6782 | 0.6550 | 1.0000 | 0 | 1.000/1.000 | 0.5267 | 514 | 9.259 |
| Gaussian Soft-NMS 0.50 | 0.51 | 0.5791 | 0.6176 | 0.6795 | 0.6309 | 1.0000 | 0 | 1.000/1.000 | 0.5850 | 508 | 8.088 |
| Local consensus + hard NMS | 0.53 | 0.5810 | 0.6146 | 0.6613 | 0.6659 | 1.0000 | 0 | 1.000/1.000 | 0.5017 | 461 | 1.521 |

Every frozen method satisfies the pooled FP budget. No LoRA method selected on
tune50 transfers below 0.425 FP/image on val600. This is calibration transfer
failure, not a threshold-retuning opportunity: val600 was not used to select a
replacement threshold.

Soft-NMS recovers 56–61 frozen and 47–53 LoRA GT with an IoU75 candidate after
postprocessing. This raises AR@100 by 0.018–0.026, but AP75 rises only
0.0006–0.0030 frozen and 0.0006–0.0081 LoRA. Retained duplicate candidates and
weak score ordering prevent candidate-level recovery from becoming a similar
AP gain. Soft-NMS adds about 7.9–10.2 ms/image over hard NMS.

The fixed local-consensus score is the bounded deployable quality-aware test.
It adds only 1–2 net strict-coverage candidates, with small AP/AP75 changes and
about 1.52 ms/image overhead. A learned quality predictor was not fit: 50 fit
images are insufficient for a defensible independent model and prior
quality-head evidence was inconclusive or negative.

For reference, the unchanged historical Phase 5 thresholds are 0.61 frozen and
0.58 LoRA; their Phase 7 val600 FP/image values are 0.225 and 0.365. They were
not reselected in Phase 8 and remain the recommended operating references.

## Oracle versus deployable selection

GT-IoU ordering followed by hard NMS is diagnostic only. It increases post-NMS
IoU75 coverage from 442 to 547 frozen and from 461 to 563 LoRA: the complete
raw strict-coverage ceiling. Gaussian Soft-NMS reaches 498 and 508, while the
local-consensus method reaches 443 and 461. The oracle therefore confirms a
large selection opportunity, but no tested inference-available score captures
it reliably.

## Sequence diagnostics

At the tune50-selected hard-NMS baseline, sequence052 remains the dominant FP
source: frozen/LoRA FP/image is 0.560/0.960, versus 0.225/0.370 on sequence073
and 0.120/0.250 on sequence077. Baseline AP75 varies from 0.4980/0.5252 on 052
to 0.6386/0.7424 on 077. Gaussian Soft-NMS improves AP75 in every sequence, but
only by 0.0014, 0.0073 and 0.0010 frozen and 0.0008, 0.0102 and 0.0016 LoRA.
Its sequence052 FP/image is 0.675 frozen and 1.080 LoRA. Improvements are small
and sequence-dependent; they do not resolve acquisition-specific FP variation.

## Runtime, memory and tracking

Inherited end-to-end detector medians are 265.35 ms/image frozen and 278.43
ms/image LoRA; p95 is 300.40 and 308.70 ms. Both raw exports observed 1.43 GiB
(`1,538,146,304` bytes) MPS driver allocation. Hard NMS is about 0.12 ms/image,
local consensus about 1.52 ms, and the Python Soft-NMS implementations about
8.09–10.30 ms. No detector inference was rerun during the final offline
comparisons.

Final accepted online W&B runs are:

- frozen corrected raw export `lwogxcjy`, final analysis `ch12vf6z`;
- LoRA corrected raw export `u7k32o0t`, final analysis `jkc0vb0e`.

Superseded/failure-diagnostic runs `dofgfyje`, `zxhjavwe`, `o0ziy5rj`,
`tj2y52iz`, `5imtyzky`, `k1q3nuxb`, and `3q01acsq` remain preserved. The last
two have identical metrics but a corrected runtime-provenance label in the
final runs. All runs uploaded metrics and configuration only: zero media and
zero artifacts.

## Limitations and recommendation

- Val600 is repeatedly examined development data; no independent
  generalization claim is made.
- Tune50 is one small chronological partition from one sequence. Its LoRA FP
  transfer failure is a direct warning against deployment threshold changes.
- Candidate coverage is not detection AP, and the GT-IoU oracle is
  non-deployable.
- The Python Soft-NMS timing is an implementation measurement, not an optimized
  kernel bound.

Practical inference-time NMS can recover much of the strict candidate coverage,
but the recovered boxes are not ranked well enough to deliver a comparable
AP75 gain. Retain canonical hard NMS and historical Phase 5 operating
thresholds as the reference. If localization-selection research resumes, the
next justified dependency is a larger, sequence-diverse, training-only quality
dataset and a genuinely untouched evaluation acquisition—not another NMS
parameter sweep on val600.

Phase 8 stops here. No detector training, fusion, ForestBelongings experiment,
or deployment optimization was started.
