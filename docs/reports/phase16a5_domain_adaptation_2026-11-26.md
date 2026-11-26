# Phase 16A.5 — Cross-Dataset Domain Adaptation

## Scope and status

Phase 16A.5 tested whether a small, labeled target-domain subset can improve
the canonical DINOv3 ViT-S/16 + Full-MVR + FCOS detector without changing its
architecture. The RGB ForestPersons→SARD task is **BLOCKED**: the only local
official SARD set is the same 200-image mountain pilot already used for
evaluation, so no acquisition-independent target training partition exists.
Those images were not repurposed.

The thermal ForestPersonsIR→Song et al. POP task was eligible and completed as
a bounded, single-seed frozen-backbone head-adaptation pilot. Phase 16A.3
NOMAD and Phase 16A.4 hard-negative mining remain blocked and were not retried.

## Data isolation

The verified POP archive SHA-256 is
`14e7c4ddffe6555de1da9033217a7d95981fa1bc63f9cd6a514c348e593741cf`.
The official release provides train F1–F12 (5,548 images), validation F13–F16
(2,320) and test T1–T3 (900). Phase 16A.5 froze deterministic, nested training
subsets of 25/100/400 images; only train100 was executed. Calibration200 uses
F13/F14, development200 uses F15/F16 and protected test900 uses T1/T2/T3.
There is no scene overlap or exact duplicate across roles. Split-local COCO IDs
may repeat, so isolation is based on filename and scene, not ID alone.

The protected test scenes were evaluated in earlier phases. They remained
excluded from training, calibration and model selection, but the result is not
claimed as pristine unseen evidence. POP does not provide compatible
visibility labels; R20/R40 are unavailable rather than zero.

## Domain shift

| Property | ForestPersonsIR source train1000 | POP target train100 |
|---|---:|---:|
| Resolution | 640×480 | 1280×1024 |
| Images / people | 1,000 / 2,338 | 100 / 333 |
| Median box width / height | 41 / 71 px | 39 / 43 px |
| Median normalized area | 0.009154 | 0.001214 |
| Median aspect ratio | 0.531 | 0.854 |
| People/image | 2.338 | 3.330 |
| Median image luminance (100-image sample) | 101.08 | 111.08 |
| Median per-image contrast SD | 21.76 | 46.19 |

POP people occupy about 7.5× less normalized area and are less vertically
elongated. POP imagery is also larger and, in this deterministic sample,
higher contrast. These are measured differences, not proof of causality.
Feature PCA/MMD was not run because the bounded pixel/annotation and prediction
diagnostics already established a severe scale/background shift without
creating another feature cache.

## Model and execution

The source model is the preserved ForestPersonsIR train1000 Frozen Full-MVR
checkpoint (`62f8b89a…e6650`). The accepted adaptation initialized its head
exactly from this checkpoint, froze DINOv3, and trained only 923,622 FCOS/MVR
head parameters. It used two epochs, 50 AdamW optimizer steps, 200 image
exposures, learning rate 3e-4, seed 20261126, and the unchanged focal +
SmoothL1(log-LTRB) + centerness losses. Training took 55.23 s and peaked at
1.423 GiB MPS driver memory. The final checkpoint is
`4d1061b0…165d62`.

The real two-step MPS smoke passed with finite, nonzero gradients and 141
positive cells. An earlier smoke (`fqmu6k1d`) exposed that the shared online
dataset helper discarded valid POP boxes without visibility metadata. The
implementation was corrected with an explicit `allow_missing_visibility`
opt-in while retaining strict historical behavior by default; that run is
rejected, not a result. An earlier baseline run (`5jrdg6hm`) used whole
validation scenes rather than the exact 200/200 manifests and is also rejected.

## Target-domain results

AP/AR are ranking metrics over the fixed exported predictions. Operating
points use the threshold selected only on calibration200 to target
FP/image≤0.425.

| POP split / model | AP | AP50 | AP75 | AR@100 | Recall | Precision | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development200 zero-shot, t=0.61 | 0.0498 | 0.1631 | 0.0162 | 0.1166 | 0.1624 | 0.4681 | 0.500 |
| Development200 adapted, t=0.55 | 0.2694 | 0.6186 | 0.1724 | 0.4124 | 0.5590 | 0.6998 | 0.650 |
| Test900 zero-shot, t=0.61 | 0.0122 | 0.0208 | 0.0117 | 0.0339 | 0.0538 | 0.0856 | 1.176 |
| Test900 adapted, t=0.55 | 0.1145 | 0.3717 | 0.0338 | 0.2774 | 0.4299 | 0.4339 | 1.147 |
| Test900 adapted, source t=0.61 | 0.1145 | 0.3717 | 0.0338 | 0.2774 | 0.3125 | 0.5199 | 0.590 |

The adapted model improved test AP by +0.1023, AP75 by +0.0221 and AR@100 by
+0.2435 absolute. At the calibration-selected threshold it improved recall by +0.3761
while changing FP/image from 1.176 to 1.147. The 0.425 budget did not transfer:
development reached 0.650 and test 1.147 FP/image. Even the stricter source
threshold reached 0.590 on test. T1/T2/T3 recall at t=0.61 was
0.339/0.108/0.507, with T2 again the dominant failure scene (1.151 FP/image).

### Candidate, localization and size diagnostics

Saved predictions are after NMS=0.50 and top-300 selection at confidence
0.001. Therefore these are **saved post-NMS candidate** diagnostics; raw dense
head coverage and direct NMS loss cannot be reconstructed from the artifacts.

| Test900 model | post-NMS IoU≥0.50 coverage | post-NMS IoU≥0.75 coverage | best-IoU median |
|---|---:|---:|---:|
| Zero-shot | 0.1011 | 0.0207 | 0.2568 |
| Adapted train100 | 0.7418 | 0.1435 | 0.6060 |

| Adapted size group (max GT side) | GT | Recall @ t=0.55 | IoU≥0.50 coverage | IoU≥0.75 coverage |
|---|---:|---:|---:|---:|
| <32 px | 200 | 0.0350 | 0.2600 | 0.0050 |
| 32–64 px | 1,499 | 0.4423 | 0.7839 | 0.1428 |
| ≥64 px | 141 | 0.8582 | 0.9787 | 0.3475 |

At the adapted target threshold, 919/1,032 false positives had maximum GT IoU
below 0.10 and 113 were mislocalized with maximum IoU in [0.10, 0.50). No
post-NMS duplicate/competing FP remained at IoU≥0.50 under one-to-one matching.
Adaptation therefore produced a large candidate/localization gain, but residual
errors are dominated by background discrimination and tiny-person resolution.

## Source-domain retention

Source retention was evaluated at the unchanged ForestPersonsIR threshold
0.61 on the historically examined sequence-disjoint test1376. This diagnostic
was not used for target model selection.

| Model | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original source model | 0.3678 | 0.2813 | 0.4798 | 0.8694 | 0.9463 | 0.9323 | 0.4397 |
| POP-adapted head | 0.2637 | 0.1784 | 0.3814 | 0.7508 | 0.7416 | 0.9019 | 1.0378 |
| Delta | -0.1041 | -0.1029 | -0.0984 | -0.1186 | -0.2047 | -0.0305 | +0.5981 |

This is substantial catastrophic forgetting, especially for R20 and false
positive control. The result supports a future source-target mixed-training
comparison, not deployment of this target-only head adaptation.

## Tracking and artifacts

Accepted online W&B runs in group `phase16a5_domain_adaptation` are:

- exact-manifest zero-shot `16semk1p`;
- accepted smoke `pmtgyj9m`;
- train100 head adaptation `0krt4kw5`;
- POP target evaluation `syx5u8pr`;
- ForestPersonsIR source retention `7m4fcszc`.

No media, datasets, checkpoints or raw predictions were uploaded. Local raw
outputs and checkpoints remain under
`/Users/canberk/Desktop/LogXY/outputs/phase16a5_domain_adaptation_20261126/`.
Frozen manifests are under
`/Users/canberk/Desktop/LogXY/data/pop_song_2024/phase16a5_adaptation_20261126_v2/`.

## Interpretation and limits

The bounded train100 experiment demonstrates that supervised target head
adaptation can recover substantial POP ranking, proposal and localization
quality. It does not solve FP control, tiny people or source retention. The
evidence is single-seed and test900 is historically exposed. LoRA,
source-target mixed training, target-only initialization, 25/400 budgets,
scale-aware adaptation, YOLO/RT-DETR adaptation and SARD adaptation were not
executed. This deliberate scope follows the requirement not to launch every
combination automatically.

Focused validation passed 37 tests. The maintained `tests/` suite passed 555
tests with 3 skips. Unscoped root/third-party test discovery remains dependent
on optional `ultralytics` and `tensorboard`; those packages were not installed
or changed for this phase. Python compilation, JSON/CSV parsing, registry
column consistency and `git diff --check` passed.

The next scientifically informative experiment is a matched source-target
mixed head-adaptation arm at the same 100-target-image exposure, with a fixed
source sampling ratio and the same final-checkpoint rule. Its purpose would be
to test whether the target gains can be retained while preventing the measured
source collapse; it should not be inferred from the present single arm.
