# Phase 10B ForestBelongings experimental evaluation

Date: 2026-11-18 (execution completed 2026-11-19 Europe/Rome)

Status: **VALIDATION ACQUIRED / THREE BASELINES EVALUATED / MITIGATION NOT ADOPTED**

## Authorization and data integrity

The 2026-11-18 task records user-reported supervisor authorization to use
ForestBelongings for LogXY research. This is not independently verified written
permission from the publisher and does not authorize redistribution. The
dataset remains subject to CC BY-NC-SA 4.0 and repository terms.

Authenticated acquisition used `etri/ForestBelongings` revision
`380f4c82be633135bd73dcc477efa928d5738842`. Only the 35 validation sequence
directories were downloaded. All 4,486 expected JPEGs are present and readable,
with zero missing, extra, symlinked or dimension-mismatched files. Their exact
sum is 1,379,813,213 bytes. Images remain outside Git.

The frozen manifest was not regenerated. Its SHA-256 is
`3f5852b7a5caf95714e23b7b44856a7d28db269f51e2879f6b76a002fae1935a`.
The primary evaluation uses its 1,179 train-acquisition-group-excluded images;
the excluded 3,307 images were not inferred. This grouping is conservative
metadata isolation, not proof of physical scene independence.

## Fixed protocol

All detectors used unchanged historical checkpoints, preprocessing, NMS 0.50,
top-300 detections and predeclared ForestPersons operating thresholds. Released
person boxes were matched one-to-one at IoU 0.50; crowd regions were ignored at
IoU 0.50; remaining predictions were attributed to their maximum-overlap
belonging at IoU 0.30. Attribution is a review candidate, not a confirmed false
positive. The primary slice contains only 29 scored person boxes, so person
recall has high sampling uncertainty and does not measure label completeness.

Checkpoint SHA-256 values were reverified before inference: YOLO11s
`cf30fae2b6fc08c84a26c9310114fb15fe60e844b6e510d09003372f785cf896`,
Frozen MVR `6843d1d519adb2fc26fd13827774c3b8c5c06a3ac6516ac4b394e1edc3f46796`
and LoRA MVR
`67cca34f29ae99d11a6b945203a4820d33e942442aa4502d961875a211807400`.

## Baseline results

| Model | Threshold | Released-person TP/29 | Recall | Predictions | Belonging candidates | Ambiguous/other | Candidates/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | 0.04 | 4 | 0.1379 | 1,637 | 817 | 815 | 0.6930 |
| Frozen Full-MVR FCOS | 0.59 | 10 | 0.3448 | 1,651 | 1,114 | 527 | 0.9449 |
| LoRA Full-MVR FCOS | 0.59 | 10 | 0.3448 | 1,720 | 1,154 | 556 | 0.9788 |

These values are cross-dataset confusion diagnostics, not ForestPersons AP
comparisons. No confirmed belonging false-positive count is reported.

### Candidate overlaps for all released classes

| Model | Person TP | Clothes | Hat | Gloves | Bag | Shoes | Etc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Released scored objects | 29 | 1,058 | 261 | 155 | 378 | 462 | 19 |
| YOLO11s | 4 | 479 | 100 | 36 | 102 | 95 | 5 |
| Frozen MVR | 10 | 663 | 106 | 50 | 142 | 144 | 9 |
| LoRA MVR | 10 | 688 | 107 | 57 | 142 | 151 | 9 |

Clothes is the dominant review category in absolute count and unique-object
coverage: 448/1,058 objects for YOLO, 601/1,058 Frozen and 610/1,058 LoRA.
Hats are next-highest for YOLO by unique-object fraction (97/261), while the
MVR models also cover 8/19 `etc` objects. Candidate confidence is high for MVR
(roughly 0.71 mean across major categories), so its historical threshold does
not isolate these cases. Large and medium objects dominate; the effect is not
primarily a tiny-object artifact.

## Manual review

A local-only 60-case package was generated at
`outputs/forestbelongings/phase10b_evaluation_20261118/manual_review_v2`.
It includes released person/belonging boxes, detector boxes/scores and blank
review fields; 56 cases prioritize cross-model disagreements. No image was
uploaded to W&B or GitHub. The package intentionally leaves every status
unresolved. Therefore no candidate became a hard-negative label.

## Confidence-threshold mitigation and recall preservation

Saved-prediction sensitivity was diagnostic only; no threshold was selected on
the 1,179-image evaluation partition. Raising thresholds substantially reduces
candidate overlaps, but materially suppresses genuine ForestPersons people:

| Model | Threshold | Belonging candidates | ForestPersons val600 recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|
| YOLO | 0.04 | 817 | 0.9092 | 0.7701 | 0.8941 | 0.3950 |
| YOLO | 0.10 | 703 | 0.8945 | 0.7471 | 0.8647 | 0.2633 |
| YOLO | 0.50 | 392 | 0.8024 | 0.5690 | 0.7765 | 0.0967 |
| Frozen MVR | 0.59 | 1,114 | 0.8411 | 0.6149 | 0.8235 | 0.3833 |
| Frozen MVR | 0.65 | 866 | 0.7770 | 0.5402 | 0.7235 | 0.2200 |
| LoRA MVR | 0.59 | 1,154 | 0.8531 | 0.6552 | 0.8235 | 0.4000 |
| LoRA MVR | 0.65 | 879 | 0.7864 | 0.5575 | 0.7353 | 0.2483 |

AP/AP50/AP75/AR@100 remain those of the unchanged ranked-box val600
predictions: YOLO 0.5541/0.8941/0.5687/0.6339; Frozen
0.3533/0.8082/0.2362/0.4846; LoRA 0.3652/0.8144/0.2722/0.4873.
Thresholding changes fixed operating metrics, not ranked AP. Because the first
threshold increment already causes substantial recall and R20/R40 loss, no
global threshold mitigation is adopted.

Hard-negative filtering and FCOS adaptation were not run. The validation
partition cannot train or select mitigation, released person annotation
completeness is unverified, and the local review has not yet produced confirmed
negative labels. Training now would violate the Phase 10B evidence gate.

## Runtime, memory and W&B

| Model | End-to-end seconds/image | Peak MPS | Inference run | Evaluation run | Sensitivity run |
|---|---:|---:|---|---|---|
| YOLO11s | 0.0255 | 0.158 GiB | `6d73oq7h` | `5522ffbl` | `zokiz1pf` |
| Frozen MVR | 0.4717 | 1.628 GiB | `yfez80ir` | `fmki6fk3` | `9sg4l6fj` |
| LoRA MVR | 0.4665 | 1.628 GiB | `z3x3nija` | `os39mhs1` | `wfq3dkyu` |

All nine runs used online W&B project `logxy` on the configured Forge server.
Only scalar/config metadata was logged; no dataset, image, prediction,
checkpoint or artifact was uploaded.

## Limitations and next steps

- Only 29 released persons occur in the primary slice, and annotation
  exhaustiveness is undocumented. Person recall and ambiguous counts therefore
  need cautious interpretation.
- Candidate overlap is geometric evidence, not semantic confirmation.
- The primary grouping removes known acquisition overlap but cannot establish
  scene identity from imagery alone.
- The complete official validation set is locally verified but was not used as
  a second, leakage-limited inference benchmark, avoiding unnecessary compute.

The next defensible action is human review of the frozen 60-case package. If it
produces enough confirmed belonging-only cases, construct separate
train-derived fit/calibration groups and test a frozen-detector secondary
filter. Until then, preserve the three detector baselines and do not adapt the
FCOS head or promote overlaps to hard negatives.
