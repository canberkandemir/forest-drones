# Phase 16A.16 — Few-shot and label-efficiency benchmark completion

## Scope and protocol

This phase completed one bounded, single-seed clean-B400 comparison. It is
limited-label training, not formal episodic few-shot learning. Historical Phase
13 results remain historical because their nested manifests overlap 396 images
now protected by Phase 16A.15 and other calibration/evaluation protocols.

The new manifest contains 400 images and 528 people. It was selected in stable
train5000 order after excluding every image in calibration200, val600,
holdout1200, scene216, Phase 16A.15 calibration100/evaluation200, and the
quality calibration100. Its SHA-256 is
`e67d9d599e90f2db4e8015ff34f4e0d31876104607679d22e279ca3fee1a9a5e` and
the verified protected overlap is zero. Calibration200 selected thresholds;
val600 (600 images, 749 canonical GT) was evaluation-only. This is image-level
isolation, not sequence- or scene-disjoint generalization.

## Historical inventory

| Model | Images | AP | AP75 | Recall | R20 | R40 | FP/image | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Frozen MVR | 100 | 0.0844 | 0.0151 | 0.3231 | 0.1264 | 0.2765 | 0.3967 | historical |
| Frozen MVR | 400 | 0.1735 | 0.0547 | 0.5461 | 0.2471 | 0.4471 | 0.3733 | historical |
| Frozen MVR | 1000 | 0.2673 | 0.1290 | 0.7423 | 0.4943 | 0.6529 | 0.4350 | historical |
| Frozen MVR | 3000 | 0.3349 | 0.2088 | 0.8438 | 0.6437 | 0.8118 | 0.5283 | historical |
| Frozen MVR | 5000 | 0.3353 | 0.2169 | 0.8358 | 0.6207 | 0.7941 | 0.4917 | historical |
| LoRA MVR | 100 | 0.1393 | 0.0259 | 0.5127 | 0.3276 | 0.4000 | 0.4700 | historical |
| YOLO11s | 100 | 0.2881 | 0.2395 | 0.6222 | 0.3736 | 0.5059 | 0.5100 | historical |
| YOLO11s | 1000 | 0.4604 | 0.4306 | 0.8785 | 0.7644 | 0.8588 | 0.5283 | historical |

All historical rows use their original final-epoch checkpoints, schedules and
manifests. Missing cells remain missing; no lines should be interpreted across
incompatible protocols. Fixed 20-epoch schedules confound unique labels with
optimizer steps/exposures. The apparent Frozen plateau from 3000 to 5000 is
measured in that historical protocol only.

## New clean-B400 comparison

| Arm | AP | AP50 | AP75 | AR@100 | Precision | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen MVR | 0.2088 | 0.6036 | 0.0633 | 0.3494 | 0.6605 | 0.6182 | 0.3103 | 0.5588 | **0.3967** |
| YOLO11s | **0.4171** | **0.7880** | **0.3829** | **0.5490** | **0.6978** | **0.7984** | **0.6092** | **0.7412** | 0.4317 |
| LoRA MVR | — | — | — | — | — | — | — | — | — |

Both completed arms used 400 unique images, 20 epochs and 8,000 image
exposures, but architecture-specific optimizer steps and compute are not
matched. Frozen used 2,000 accumulated optimizer steps; YOLO used about 1,000.
The same fresh canonical MVR/FCOS head initialization was verified for Frozen
and LoRA. YOLO used the preserved local pretrained YOLO11s initialization.

Frozen met the transferred FP budget. YOLO met exactly 0.425 FP/image on
calibration200 but transferred to 0.4317 on val600, so it is explicitly an
evaluation-budget overshoot rather than silently retuned. Nevertheless, its
ranked metrics and low-visibility recall are substantially higher.

## LoRA interruption

LoRA completed six of 20 epochs (600/2,000 optimizer steps; 2,400/8,000 image
exposures) with finite losses and correct q/v-adapter isolation. Runtime was
3,287.8 s and peak MPS driver allocation reached 12,756,680,704 bytes while
system swap approached exhaustion. Training was deliberately interrupted for
resource safety. The epoch-6 checkpoint is preserved, but it is not evaluated
or presented as a matched benchmark result. Verified checkpoint SHA-256 values
are Frozen `f98e84b38ccd630b7ade7048d70fcb104f2f04edb6c13aea6bafa35ddd666d71`,
YOLO final epoch `ec60fd0c0aeb357403b743ce34838de8813ad65375ed9b16f831cf7c96e6eeec`,
and interrupted LoRA epoch 6
`4787ce972834d215166976bac0c05b6d0186cc4f8abe3cbf55c0473cf4b69f46`.

## Localization, visibility and scale

Saved outputs begin after NMS at score 0.001 and top-300, so raw pre-NMS
coverage is unavailable. Post-NMS candidate coverage was:

| Model | IoU≥0.50 | IoU≥0.75 | Median best IoU |
|---|---:|---:|---:|
| Frozen MVR | 623/749 (0.8318) | 155/749 (0.2069) | 0.6564 |
| YOLO11s | 704/749 (0.9399) | 398/749 (0.5314) | 0.7642 |

At visibility 20 (174 GT), Frozen/YOLO operating matches were 54/106 and
post-NMS IoU≥0.75 candidates were 18/55. At visibility 40 (170 GT), they were
95/126 and 32/67. The AP75 gap is therefore supported by post-NMS localization
coverage, not only confidence thresholding. COCO-size analysis contains only
one small GT (medium 210, large 538); no small-person conclusion is supported.

Eight deterministic local examples cover both-model detections, YOLO-only and
Frozen-only low-visibility detections, and persistent misses. They are under
`$LOGXY_ARTIFACT_ROOT/outputs/phase16a16_few_shot_completion_20261208/summary/visualizations/`.
The current LoRA arm has no valid final prediction set, so Frozen-versus-LoRA
imagery remains limited to the clearly separate historical B100 artifacts.

## Thermal inventory

The existing ForestPersonsIR matrix already covers matched Frozen/LoRA B400,
B1000 and B3000 at 750 optimizer steps and 3,000 exposures. AP75 was
0.4242/0.4679, 0.5622/0.5619 and 0.5461/0.6095 respectively. B400 exceeded the
FP budget for both arms; B1000 and B3000 met it except no additional thermal
YOLO result exists. The interrupted thermal YOLO B3000 run remains unaccepted
and was not repeated.

## Compute and tracking

Frozen training took 4,162.1 s (69.4 min), 2.47 GB peak MPS driver memory and
0.4560 s/image online evaluation latency. YOLO training took 1,065.7 s
(17.8 min) and evaluation took 0.04055 s/image; its peak MPS allocation was not
captured by the historical wrapper and is unavailable. Trainable parameter
counts are 923,622 Frozen and 997,350 LoRA; the YOLO wrapper did not record a
verified trainable count.

Accepted online W&B runs are Frozen smoke `rfh1h0re`, LoRA smoke `hyrbbzwb`,
Frozen train `bn57l3yr`, interrupted LoRA train `3xlzs789`, YOLO train
`q3y7yock`, Frozen evaluation `r860njgn`, YOLO evaluation `2dx16zri`, and final
aggregate `77ej5kn1`. The aggregate contains seven explicit research tables
plus 13 native charts. Aggregate storage contains scalar tables/charts only;
images, datasets, predictions, features and checkpoints stayed local.

The refreshed cumulative export contains 306 catalogued W&B runs, 177
registry-accepted primary runs, 310 normalized rows and zero metric
discrepancies. The 24-sheet workbook adds a dedicated `Few Shot Completion`
sheet and passed formula-error scanning plus rendered visual inspection:
`$LOGXY_ARTIFACT_ROOT/experiment_tracking/exports/20261208T161942Z/LogXY_WandB_Benchmark_20261208.xlsx`
(SHA-256 `b3495a16ef95368707b33c4743a605896801bd1754c553a82531ef5851208e08`).

Focused Phase 16A.16/YOLO/LoRA/tracking validation passed 23 tests. The
maintained `tests/` suite passed 648 tests with three skips. An unrestricted
root-level collection is not the maintained suite: preserved DEIMv2 code needs
optional `tensorboard`, while two legacy root smoke files need `ultralytics` in
the YOLO environment. No dependency was installed or unrelated test weakened.

## Interpretation and limitations

YOLO retains a large measured label-efficiency advantage at clean B400, while
Frozen MVR alone satisfies the transferred FP constraint. The new clean Frozen
B400 result is stronger than historical Frozen B400, but the subset changed,
so this is not an incremental training claim. LoRA's low-budget benefit cannot
be established at B400 because the matched run did not complete. All values
are single-seed. Val600 is not scene-disjoint, and Phase 16A.15 already showed
that stronger folder isolation lowers performance. No unsupported benchmark
point is interpolated and no GO/NO-GO decision is assigned.

Local authoritative summary:
`$LOGXY_ARTIFACT_ROOT/outputs/phase16a16_few_shot_completion_20261208/summary/benchmark.json`.
