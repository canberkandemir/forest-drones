# Phase 11 pose, season and visibility robustness analysis

Date: 2026-11-19
Status: **COMPLETED — saved-prediction robustness analysis**

## Scope and protocol

Phase 11 reused immutable predictions and evaluation summaries; no model was
trained, retuned or rerun. The original internship work-plan PDF was not found
in the repository or local attachment inventory, so this report follows the
verified project records and the supervisor requirements in the task.

RGB uses the established holdout1200: 1,200 images, 1,461 people, one-to-one
IoU-0.50 matching and calibration-only thresholds 0.04 YOLO11s and 0.59 for
both MVR models. It is image-disjoint from train5000/calibration200/val600 but
all 50 sequence folders overlap protected manifests; it is not scene-disjoint
and has been examined previously. Thermal uses the Phase 6 locked test1376:
1,376 images and 1,577 people in sequences 055/076/084. Those sequences are
disjoint from thermal train/calibration/validation, but were exposed in prior
project phases. Thresholds 0.61 Frozen and 0.58 LoRA remained unchanged.

Dataset-wide AP/AR is reported only for the complete partitions. Pose and
visibility can coexist within an image, so subgroup AP would assign unrelated
predictions ambiguously; subgroup results are therefore recall with exact GT
denominators and Wilson 95% intervals. The local machine-readable output also
contains weather, place, camera and all 50 RGB sequence recall rows.

## Verified metadata

| Dataset/split | Pose | Visibility | Season | Acquisition metadata |
|---|---|---|---|---|
| RGB holdout1200 | lying 247, sitting 986, standing 228 | 20/40/70/100 = 341/330/343/447 | fall/summer/winter = 186/1,063/212 GT | 50 sequence folders; See3CAM/GoPro/Sony; clear/rain; forest/road/valley |
| Thermal test1376 | lying 321, standing 1,256 | 20/40/70/100 = 298/591/237/451 | all 1,376 images are summer | sequences 055/076/084; weather blank; no usable camera field |

Neither release provides a `walking` class. The selected thermal test has no
sitting examples and no season variation, so thermal sitting, walking,
camera, weather and season comparisons are unsupported. Sequence IDs prove
split separation but not physical scene independence beyond released metadata.

## Matched RGB results

| Model | AP | AP50 | AP75 | AR@100 | Recall | FP/image |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11s | **0.5710** | **0.9027** | **0.6247** | **0.6373** | **0.9062** | **0.3367** |
| Frozen Full-MVR FCOS | 0.3628 | 0.8133 | 0.2741 | 0.4823 | 0.8371 | 0.3750 |
| LoRA Full-MVR FCOS | 0.3660 | 0.8199 | 0.2657 | 0.4838 | 0.8392 | 0.3933 |

### Recall by visibility

| Visibility | GT | YOLO11s | Frozen MVR | LoRA MVR |
|---:|---:|---:|---:|---:|
| 20 | 341 | 0.7859 [0.7393, 0.8261] | 0.6305 [0.5781, 0.6800] | 0.6452 [0.5930, 0.6941] |
| 40 | 330 | 0.8818 [0.8425, 0.9123] | 0.7758 [0.7277, 0.8174] | 0.7818 [0.7342, 0.8230] |
| 70 | 343 | 0.9475 [0.9186, 0.9666] | 0.9067 [0.8713, 0.9331] | 0.9038 [0.8680, 0.9307] |
| 100 | 447 | 0.9843 [0.9680, 0.9924] | **0.9866** [0.9710, 0.9938] | 0.9799 [0.9622, 0.9894] |

Visibility is the clearest monotonic weakness. Relative to visibility100,
R20 falls 0.1984 YOLO, 0.3561 Frozen and 0.3347 LoRA. LoRA recovers five
additional visibility20 and two visibility40 people over Frozen, but the
intervals overlap and its aggregate FP rate is higher.

### Recall by pose and season

| Group | GT | YOLO11s | Frozen MVR | LoRA MVR |
|---|---:|---:|---:|---:|
| lying | 247 | 0.8745 | 0.8543 | 0.8543 |
| sitting | 986 | 0.9189 | 0.8408 | 0.8438 |
| standing | 228 | 0.8860 | 0.8026 | 0.8026 |
| fall | 186 | 0.7688 | 0.8333 | 0.8441 |
| summer | 1,063 | 0.9219 | 0.8175 | 0.8166 |
| winter | 212 | 0.9481 | 0.9387 | 0.9481 |

Pose differences are smaller and non-monotonic compared with visibility.
YOLO is weakest on lying, whereas both MVR models are weakest on standing.
Season must not be interpreted causally: season is coupled to sequence,
camera, place, pose and visibility. The fall aggregate is especially unstable:
YOLO recall is 0.4255 on sequence049 but 1.0 on sequence261, both fall forest
sequences. Across all models, sequence-level recall varies much more than the
pooled season label.

## Thermal locked-test results

| Model | AP | AP50 | AP75 | AR@100 | Recall | FP/image |
|---|---:|---:|---:|---:|---:|---:|
| Frozen train1000 | 0.3678 | **0.8231** | 0.2813 | 0.4798 | **0.8694** | **0.4397** |
| LoRA train3000 | **0.3769** | 0.8133 | **0.3335** | **0.4856** | 0.8662 | 0.5756 |

No matching YOLO11s predictions exist for test sequences055/076/084; the
earlier YOLO thermal result is val600 and is not substituted into this table.
Both MVR operating points exceed 0.425 FP/image.

| Attribute | Group (GT) | Frozen recall | LoRA recall |
|---|---|---:|---:|
| pose | lying (321) | 0.9346 [0.9021, 0.9568] | 0.9003 [0.8627, 0.9285] |
| pose | standing (1,256) | 0.8527 [0.8320, 0.8712] | 0.8575 [0.8371, 0.8757] |
| visibility | 20 (298) | 0.9463 | 0.9094 |
| visibility | 40 (591) | 0.9323 | 0.9611 |
| visibility | 70 (237) | 0.8776 | 0.8439 |
| visibility | 100 (451) | 0.7317 | 0.7251 |

Thermal visibility behaves opposite to RGB because visibility is confounded
with sequence, pose, scale and acquisition appearance in this selected test;
it does not imply that occlusion improves detection. Sequence076 is the clear
acquisition failure: Frozen/LoRA recall is 0.7534/0.6888 and FP/image
0.9276/1.1194, versus recall at least 0.8806 and FP/image at most 0.3214 on
055/084. Sequence shift, not pose alone, explains the dominant thermal loss.

## Findings and remaining gaps

1. RGB low visibility is the strongest consistent robustness weakness and
   explains more loss than pooled pose labels.
2. YOLO remains substantially stronger than both MVR models at visibility20
   and 40 as well as overall AP75.
3. LoRA gives only small RGB low-visibility gains over Frozen and does not
   resolve localization. On thermal it improves AP75 but worsens FP/image and
   sequence076 recall.
4. Pooled season labels are observational and sequence-confounded. Thermal
   season robustness cannot be estimated at all from the available locked
   split.
5. No walking annotations, no thermal sitting examples, no thermal camera
   metadata, no fresh untouched thermal sequence and no verified RGB
   scene-disjoint three-model benchmark remain available. These are data
   limitations for subsequent phases, not missing metrics to infer.

## Tracking and artifacts

Online W&B run `0uynr5k9`:
<https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/0uynr5k9>.
It synced scalar metrics/configuration only: zero media and zero artifacts.
Local outputs are under
`$LOGXY_ARTIFACT_ROOT/outputs/phase11_pose_season_visibility_20261119/analysis_v1`.

## Validation

Seven focused robustness/tracking tests passed. The maintained `tests/` suite
passed 487 tests with 3 skips. Python compilation, 60-field benchmark
transcription, JSON/CSV parsing and `git diff --check` also passed. A broader
unscoped pytest discovery was not treated as the maintained suite: it attempts
to collect vendored DEIMv2 tests and top-level environment probes requiring
optional TensorBoard/Ultralytics packages absent from the DINOv3 environment.
