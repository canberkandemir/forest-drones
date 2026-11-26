# Phase 16A.2 — Thermal Multi-Scale TTA and Prediction Fusion

Date: 2026-11-25–26

Status: completed bounded inference/evaluation; no training or checkpoint changes

## Protocol and provenance

This experiment extends the Phase 16A.1 single-image scale/flip matrix to
ForestPersonsIR. It is not temporal or genuine multi-view fusion. Thermal
images use the established intensity-to-three-equal-channel preprocessing.
All boxes are restored to the original 640×480 frame before fusion.

Calibration100 (sequence 056) alone selected confidence and fusion parameters.
Val600 uses sequences 052/073/077. The final calibration-selected
configuration was then applied once to test1376 sequences 055/076/084. The
test sequences are disjoint from development, but they have been examined in
earlier phases and are not pristine researcher-unseen evidence.

The DINO arms are the preserved thermal train1000 Frozen and thermal train3000
q/v-LoRA Full-MVR FCOS checkpoints. No thermal-trained YOLO checkpoint exists;
the YOLO11s row is the RGB train5000 model evaluated zero-shot on thermal.

## Val600 results

### Frozen train1000 Full-MVR FCOS

| Config | AP | AP50 | AP75 | AR100 | Recall | R20 | R40 | FP/img | ms/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A baseline | 0.5436 | 0.9699 | 0.5623 | 0.6372 | 0.9967 | 1.0000 | 1.0000 | 0.2367 | 275.9 |
| B 0.75× | 0.4394 | 0.9451 | 0.2847 | 0.5463 | 0.9700 | 0.9671 | 0.9967 | 0.3333 | 111.7 |
| C 1.25× | 0.5349 | 0.9700 | 0.5206 | 0.6230 | 0.9883 | 0.9953 | 0.9967 | 0.3050 | 574.9 |
| D 1.0×+flip | 0.5221 | 0.9688 | 0.4707 | 0.6133 | 0.9917 | 0.9953 | 1.0000 | 0.2550 | 543.2 |
| E three-scale | 0.5468 | 0.9798 | 0.5407 | 0.6308 | 0.9950 | 0.9953 | 1.0000 | 0.2683 | 962.7 |
| F three-scale+flip | 0.5387 | 0.9773 | 0.5312 | 0.6202 | 0.9967 | 0.9953 | 1.0000 | 0.2633 | 1915.5 |
| G WBF | **0.5682** | 0.9788 | **0.6331** | 0.6453 | 0.9950 | 1.0000 | 1.0000 | 0.2650 | 971.8 |
| H Soft-NMS | 0.5475 | **0.9799** | 0.5423 | **0.6542** | 0.9950 | 0.9953 | 1.0000 | 0.2683 | 972.2 |

WBF raised AP/AP75 by +0.0246/+0.0708 and IoU75 coverage from 440 to 457
while remaining below the val FP budget. Calibration100 nevertheless selected
C (1.25×, threshold 0.645) because its calibration recall was highest. C
regressed every main val ranking/recall metric relative to A.

### LoRA train3000 Full-MVR FCOS

| Config | AP | AP50 | AP75 | AR100 | Recall | R20 | R40 | FP/img | ms/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A baseline | 0.5780 | 0.9809 | 0.6095 | 0.6605 | 0.9983 | 1.0000 | 1.0000 | 0.3650 | 286.2 |
| B 0.75× | 0.4807 | 0.9498 | 0.3966 | 0.5753 | 0.9867 | 0.9859 | 0.9967 | 0.3983 | 118.1 |
| C 1.25× | 0.5641 | 0.9727 | 0.6184 | 0.6443 | 0.9933 | 1.0000 | 0.9967 | 0.4600 | 586.7 |
| D 1.0×+flip | 0.5635 | 0.9720 | 0.6007 | 0.6432 | 0.9933 | 0.9953 | 1.0000 | 0.3750 | 562.5 |
| E three-scale | 0.5821 | 0.9855 | 0.6397 | 0.6598 | **1.0000** | 1.0000 | 1.0000 | 0.4867 | 991.2 |
| F three-scale+flip | 0.5807 | 0.9787 | 0.6544 | 0.6563 | 0.9950 | 1.0000 | 1.0000 | **0.3133** | 1985.1 |
| G WBF | **0.6007** | **0.9855** | **0.6738** | 0.6723 | 0.9983 | 1.0000 | 1.0000 | 0.4167 | 997.9 |
| H Soft-NMS | 0.5833 | **0.9855** | 0.6434 | **0.7015** | **1.0000** | 1.0000 | 1.0000 | 0.4867 | 998.2 |

LoRA WBF improved AP/AP75 by +0.0227/+0.0643 and IoU75 coverage 461→477
while meeting 0.4167 FP/image. Calibration100 selected F (threshold 0.69),
which improved AP75 by +0.0449 and reduced FP/image, but added 6.94× latency
and lost two operating-point matches.

### RGB-trained YOLO11s zero-shot thermal reference

| Config | AP | AP50 | AP75 | AR100 | Recall | R20 | R40 | FP/img | ms/img |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A baseline | 0.6266 | 0.9572 | 0.7775 | 0.6935 | 0.9750 | 0.9812 | 0.9901 | 0.7383 | 18.0 |
| C 1.25× | 0.6430 | 0.9482 | 0.7937 | 0.7117 | 0.9683 | 0.9812 | 0.9901 | 1.0583 | 24.8 |
| F three-scale+flip | 0.6528 | **0.9721** | 0.8217 | 0.7098 | **0.9883** | **0.9953** | 0.9934 | 1.0933 | 116.8 |
| G WBF | 0.6358 | 0.9665 | 0.7699 | 0.7068 | 0.9833 | 0.9906 | **0.9967** | 0.9767 | 57.6 |
| H Soft-NMS | **0.6604** | 0.9631 | **0.8245** | **0.7552** | 0.9733 | 0.9859 | 0.9934 | 0.7783 | 57.8 |

The omitted B/D/E rows are retained in the benchmark artifacts. Calibration
selected F, but every YOLO row exceeded the val FP target; this remains a
zero-shot ranking reference rather than a deployable thermal operating point.

## Historically examined test1376

| Model | Config | AP | AP75 | AR100 | Recall | R20 | R40 | FP/img | IoU75 GT | ms/img |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | A | 0.3678 | 0.2813 | 0.4798 | 0.8694 | 0.9463 | 0.9323 | 0.4542 | 732 | 275.3 |
| Frozen | C selected | 0.2654 | 0.1575 | 0.3852 | 0.7590 | 0.7718 | 0.9171 | 0.7195 | 514 | 574.6 |
| LoRA | A | 0.3769 | 0.3335 | 0.4856 | 0.8662 | 0.9094 | 0.9611 | 0.5756 | 786 | 278.7 |
| LoRA | F selected | **0.4146** | **0.3576** | **0.5228** | **0.9068** | **0.9530** | 0.9594 | **0.7820** | **807** | 1939.7 |
| YOLO zero-shot | A | 0.4224 | 0.4961 | 0.5800 | 0.7724 | 0.7886 | 0.8206 | 0.7602 | 967 | 21.9 |
| YOLO zero-shot | F selected | **0.4720** | **0.5587** | **0.6361** | **0.8523** | **0.8591** | **0.8951** | **1.0327** | **1105** | 120.9 |

LoRA F generalized in ranking and recall but failed the FP budget badly. Its
largest recall recovery was sequence 076 (0.6888→0.8297), where FP/image also
rose 1.119→1.434. Frozen C collapsed on sequence 076 (0.7534→0.4736). LoRA F
improved standing/lying recall 0.8575/0.9003→0.8973/0.9439. No sitting GT is
available. These are descriptive results on an already examined test set.

## Thermal-specific and RGB comparison

At the operating thresholds, canonical thermal DINO detections matched a
0.75×/1.25× detection at 86.8%/89.3% Frozen and 88.1%/89.5% LoRA. This is
higher than Phase 16A.1 RGB Frozen/LoRA agreement (about 81–82%), so thermal
DINO predictions were more scale-consistent in this bounded comparison. The
thermal YOLO zero-shot agreement was 74.9%/87.8%.

WBF produced substantially larger DINO AP75 gains on thermal (+0.0708 Frozen,
+0.0643 LoRA) than on RGB (+0.0788 Frozen but only +0.0303 LoRA); however the
datasets/checkpoints/training protocols differ, so absolute modality claims
are unsupported. Thermal LoRA WBF met the val budget, unlike RGB LoRA WBF.
The additional cost remained large: about 3.52× Frozen, 3.49× LoRA and 3.20×
YOLO for three-scale WBF. Six-view F cost about 6.94×/6.94×/6.49×.

Observed process-level peak MPS driver allocation was 1.99 GiB Frozen, 2.01
GiB LoRA and 1.18 GiB YOLO. Fusion itself was CPU-side and small relative to
backbone inference.

## W&B, validation and conclusion

Accepted online runs: Frozen `7p723mj9`, LoRA `vo9g6fjd`, YOLO11s `z50regid`.
Successful smoke runs were Frozen `ipzcujd6`, LoRA `kh65whob`, and YOLO
`gf90m14f`. An initial YOLO smoke in the DINO environment (`gkvqzav1`) stopped
before inference because `ultralytics` was absent; the existing isolated YOLO
environment was then used. Every accepted run synced scalar/config metadata
only, with zero media or artifacts.

Thermal multi-scale fusion can improve localization/ranking, especially LoRA
WBF on val600 and six-view LoRA on test1376. It does not establish a robust
replacement operating pipeline: calibration choices were unstable across
sequences, all selected test configurations exceeded 0.425 FP/image, and cost
rose 2–7×. The canonical single-scale models remain the reference. No model
was retrained or modified, and no temporal/multi-view claim is made.

Focused validation passed 23 tests. The maintained `tests/` suite passed 539
tests with 3 skips. A repository-root pytest invocation additionally collected
vendored DEIMv2 and exploratory root scripts and stopped on their pre-existing
optional `tensorboard`/`ultralytics` dependencies; those are not maintained
Phase 16A.2 tests and no package was installed.
