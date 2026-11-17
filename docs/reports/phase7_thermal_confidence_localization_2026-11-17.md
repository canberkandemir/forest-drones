# Phase 7 — Thermal confidence calibration and localization

## Scope and status

Phase 7 evaluated post-hoc confidence calibration and score re-ranking for the
selected ForestPersonsIR thermal detectors. Detector weights, box coordinates,
candidate budgets, NMS, and the DINOv3 backbone were unchanged. The work is an
exploratory development analysis, not independent generalization evidence.

The previously exposed locked test sequences 055, 076, and 084 were neither
read nor evaluated during Phase 7. No backbone or detection-head training was
performed.

## Frozen model references

| Model | Checkpoint SHA256 | Historical threshold |
|---|---|---:|
| train1000 frozen | `62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650` | 0.61 |
| train3000 q/v-LoRA | `1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383` | 0.58 |

The immutable Phase 7 protocol is
`configs/forestpersons_ir_phase7_confidence_protocol_20261117.json`, SHA256
`3ec9c3d6815c6b189818f7d6b02086a5979897dd6e80eabc751a5d9793fc15cd`.

## Development protocol

Calibration sequence 056 was divided chronologically before fitting:

- fit50: the first 50 images, used only to fit score transformations;
- tune50: the final 50 images, used only to select an operating threshold under
  the predefined 0.425 FP/image policy;
- diagnostic evaluation: val600 sequences 052, 073, and 077.

The two sequence056 partitions have disjoint image IDs. Val600 is disjoint from
both partitions and the Phase 5 training manifests, but it has been examined in
earlier work. Consequently all val600 comparisons below are development-only.
The fit labels are candidate-level labels: a canonical pre-NMS top-300
candidate is positive when its maximum GT IoU is at least 0.50. These correlated
candidate labels are localization-valid evidence, not independent Bernoulli
person observations.

## Methods

Five fixed methods were compared:

1. **Historical baseline:** canonical `sqrt(class probability × centerness)`
   with the Phase 5 threshold.
2. **Recalibrated baseline:** the same canonical score with a tune50-selected
   threshold.
3. **Monotonic Platt:** positive-slope logistic calibration of the canonical
   score. It preserves ordering and NMS selection exactly.
4. **Class temperature:** one fitted temperature on class logits before the
   canonical centerness combination.
5. **Factorized Platt:** logistic re-ranking from class and centerness logits.

No ground-truth quantity is used at inference. The fitted factorized models
assigned a negative centerness coefficient (frozen -1.496; LoRA -1.468), which
is a warning that the small fit split does not support a robust learned quality
model.

## Val600 operating results

Thresholds for non-historical methods were selected only on tune50. AP and AR
use the complete ranked outputs; the other metrics use the listed fixed
threshold and one-to-one IoU=0.50 matching.

### Train1000 frozen

| Method | Threshold | AP | AP75 | AR@100 | Precision | Recall | FN | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical baseline | 0.61 | 0.5435 | 0.5622 | 0.6372 | 0.8153 | 0.9933 | 4 | 1.0000 | 1.0000 | 0.2250 |
| Recalibrated baseline | 0.59 | 0.5435 | 0.5622 | 0.6372 | 0.7677 | 0.9967 | 2 | 1.0000 | 1.0000 | 0.3017 |
| Monotonic Platt | 0.84 | 0.5435 | 0.5622 | 0.6372 | 0.7677 | 0.9967 | 2 | 1.0000 | 1.0000 | 0.3017 |
| Class temperature | 0.59 | 0.5409 | 0.5539 | 0.6367 | 0.7488 | 0.9983 | 1 | 1.0000 | 1.0000 | 0.3350 |
| Factorized Platt | 0.81 | 0.4884 | 0.4217 | 0.6018 | 0.6063 | 0.9883 | 7 | 1.0000 | 0.9901 | 0.6417 |

### Train3000 LoRA

| Method | Threshold | AP | AP75 | AR@100 | Precision | Recall | FN | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical baseline | 0.58 | 0.5780 | 0.6095 | 0.6605 | 0.7323 | 0.9983 | 1 | 1.0000 | 1.0000 | 0.3650 |
| Recalibrated baseline | 0.54 | 0.5780 | 0.6095 | 0.6605 | 0.6550 | 1.0000 | 0 | 1.0000 | 1.0000 | 0.5267 |
| Monotonic Platt | 0.78 | 0.5780 | 0.6095 | 0.6605 | 0.6515 | 1.0000 | 0 | 1.0000 | 1.0000 | 0.5350 |
| Class temperature | 0.56 | 0.5760 | 0.6048 | 0.6607 | 0.6818 | 1.0000 | 0 | 1.0000 | 1.0000 | 0.4667 |
| Factorized Platt | 0.77 | 0.5414 | 0.5624 | 0.6413 | 0.5746 | 0.9883 | 7 | 1.0000 | 0.9901 | 0.7317 |

Only the two historical operating points and the three non-factorized frozen
operating points satisfy 0.425 FP/image on val600. The tune50-selected LoRA
alternatives do not transfer the FP budget to val600. The historical thresholds
remain the strongest deployable development operating points among the tested
methods.

## Confidence reliability and matched-FP diagnostics

| Model / score | ECE | Brier | Score–IoU Spearman | Recall at development-only matched FP budget | Actual FP/image |
|---|---:|---:|---:|---:|---:|
| Frozen baseline | 0.1496 | 0.0637 | 0.2678 | 0.9967 | 0.3900 |
| Frozen monotonic Platt | 0.0332 | 0.0427 | 0.2678 | 0.9983 | 0.4233 |
| Frozen class temperature | 0.0825 | 0.0436 | 0.2944 | 0.9983 | 0.4100 |
| Frozen factorized Platt | 0.0248 | 0.0226 | 0.4162 | 0.9883 | 0.4217 |
| LoRA baseline | 0.1452 | 0.0630 | 0.2669 | 0.9983 | 0.4100 |
| LoRA monotonic Platt | 0.0229 | 0.0422 | 0.2669 | 0.9983 | 0.4133 |
| LoRA class temperature | 0.0748 | 0.0422 | 0.3095 | 1.0000 | 0.4083 |
| LoRA factorized Platt | 0.0148 | 0.0227 | 0.4409 | 0.9867 | 0.4200 |

The matched-FP rows use val600-derived oracle thresholds and are diagnostic,
not deployable. Monotonic Platt greatly improves candidate-label reliability
but cannot change ranking, AP, or NMS. Class temperature supplies a weak
exploratory ranking signal: the LoRA diagnostic recovers one additional GT at
a comparable budget, but its tune50-selected operating point exceeds the
budget and AP/AP75 decrease slightly. Factorized Platt improves correlation and
candidate calibration while materially worsening AP, NMS retention, and false
positives. Better candidate-level calibration is therefore not sufficient for
better detection.

## False-positive and sequence analysis

At historical thresholds, frozen produces 135 FP and 4 FN; LoRA produces 219 FP
and 1 FN. Median TP/FP confidence is 0.783/0.667 for frozen and 0.804/0.632 for
LoRA. Duplicate-like FP counts are 6 and 10. The large score overlap leaves
little room for a global threshold to reduce FP without eventually removing
valid candidates.

Sequence052 remains the dominant development warning. Both models recall all
200 GT, but frozen produces 87 FP (0.435/image) and LoRA 136 FP (0.680/image).
The same historical frozen threshold yields 0.150 and 0.090 FP/image on
sequences073 and 077; LoRA yields 0.270 and 0.145. A pooled global calibration
therefore hides substantial sequence variation.

## Localization and NMS

| Model / score | Raw IoU50 / IoU75 | Top-300 IoU50 / IoU75 | Post-NMS IoU50 / IoU75 | IoU75 lost after NMS |
|---|---:|---:|---:|---:|
| Frozen baseline | 600 / 547 | 600 / 547 | 600 / 442 | 105 |
| Frozen factorized Platt | 600 / 547 | 600 / 547 | 598 / 384 | 163 |
| LoRA baseline | 600 / 563 | 600 / 563 | 600 / 461 | 102 |
| LoRA factorized Platt | 600 / 563 | 600 / 563 | 599 / 446 | 117 |

Baseline NMS loses no IoU50-covered GT, but loses 105 frozen and 102 LoRA GT
with an available IoU75 candidate. Thus strict localization is limited by which
overlapping candidate survives NMS, not by raw proposal availability. Neither
tested re-ranking method improves this; factorized Platt makes it worse.
Median matched center error is approximately 2.01 pixels for both models.
Frozen median absolute log width/height error is 0.0948/0.0817; LoRA is
0.0924/0.0662.

## Acquisition-aware calibration feasibility

Sequence mean intensity / mean standard deviation / mean p95–p05 contrast are:

- 056: 113.75 / 14.70 / 45.22;
- 052: 110.86 / 17.44 / 55.57;
- 073: 96.80 / 28.96 / 92.44;
- 077: 104.53 / 22.45 / 70.72.

The darkest and highest-contrast sequence is not the sequence with the highest
FP rate. With one fitting sequence and three repeatedly examined diagnostics,
there is no valid basis for an acquisition-conditioned calibrator. Sequence IDs
were not used as model features and no target-sequence adaptation was applied.

## Runtime and tracking

Offline score transformation, top-300 selection, and NMS take approximately
0.11–0.15 ms/image; this excludes detector inference and is not an end-to-end
latency claim. Raw detector evaluations and final analyses were logged online:

- frozen raw export: W&B `7wef4j9d`;
- LoRA raw export: W&B `nzut3xni`;
- frozen final calibration analysis: W&B `p31x0oyg`;
- LoRA final calibration analysis: W&B `yqau8e4p`.

All runs logged configuration and metrics only. No datasets, images,
checkpoints, raw predictions, or galleries were uploaded.

## Conclusions and research directions

- Monotonic Platt is useful when calibrated candidate-quality probabilities are
  needed, but it does not improve detection ranking or AP.
- Class-temperature scoring is the only small positive ranking signal, but it
  is not robust enough to replace either historical operating point.
- Factorized class/centerness re-ranking is a preserved negative result.
- The principal actionable finding is the loss of accurately localized
  candidates during ordinary NMS. A future phase should validate a strictly
  training-derived localization-quality signal or an NMS-selection method on
  genuinely unseen sequences before changing deployed scoring.
- A new independent thermal acquisition is required to test calibration
  transfer. Val600 and the locked Phase 6 test are both already exposed.

Phase 7 stops here; it does not initiate a new architecture or backbone run.
