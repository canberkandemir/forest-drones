# Phase 16A.7 — Occlusion-aware data augmentation

Date: 2026-11-27
Status: **COMPLETED BOUNDED SINGLE-SEED RGB STUDY**

## Scope and prior work

The canonical Frozen DINOv3 ViT-S/16 + Full-MVR + shared FCOS architecture was
not changed. The study first audited prior work and did not repeat equivalent
experiments:

- the October 27 train1000 controlled rectangle experiment already implements
  object-aware cutout (20–40% bbox coverage) and regressed AP/recall/R40;
- vegetation occlusion was tested on train1000 and then in a matched three-seed
  confirmation on scene-disjoint216. Its R20 effect was seed-dependent, R40 and
  R100 declined, and train5000 scaling was rejected;
- hard-example/visibility sampling, TTA, domain adaptation and thermal YOLO are
  separate completed studies and were not mixed into this phase.

The genuinely untested methods were global Random Erasing and a controlled
mixture of original, random-erased and moderate object-aware examples.

## Annotation and augmentation protocol

ForestPersons supplies boxes and categorical visibility but no pixel-level
visible-body masks. A synthetic bbox coverage is therefore not a new
visibility label and cannot prove the percentage of visible human pixels.
Original boxes and visibility metadata remain unchanged.

- **Control:** matched Phase 13 Frozen-MVR B400 checkpoint, verified identical
  manifest, seed, initialization, optimizer and 20-epoch budget.
- **Random Erasing:** 0.50 image probability; one deterministic rectangle with
  2–8% image area; local-ring median RGB fill; every GT overlap capped below
  30% bbox area.
- **Mixed:** 0.50 initial image gate, then equal-probability random erasing or
  object-aware cutout. Object-aware masks target only original V70/V100 people,
  use 10–30% bbox coverage and preserve at least 60% bbox area. Invalid/no-
  eligible transformations remain original.

The frozen train400 manifest has zero image overlap with calibration200 and
val600. Augmentation occurs before the real frozen DINOv3 backbone; original
feature caches are never reused for modified pixels. Calibration/evaluation
images are unmodified.

Actual exposure was 194 augmented/206 original images for Random Erasing. Only
18 person boxes intersected a random mask (V20/V40/V70/V100: 4/5/4/5), with
mean/max synthetic bbox coverage 10.74%/29.68%. Mixed retained 271 originals
and produced 96 random-erased plus 33 object-aware images (138 mask operations,
50 box overlaps). Its V20/V40 overlaps were only 2/1 and came from the global
random component; object-aware masks remained restricted to V70/V100. No
synthetic visibility relabeling was performed.

## Matched val600 results

Thresholds were selected on calibration200 only and transferred unchanged.

| Arm | Threshold | AP | AP50 | AP75 | AR100 | Precision | Recall | R20 | R40 | R70 | R100 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard control | .60 | .1735 | .5280 | .0547 | .3387 | .6461 | .5461 | .2471 | .4471 | .6425 | .7830 | .3733 |
| Random Erasing | .58 | .1830 | .5475 | .0569 | .3431 | .6035 | .5567 | .2931 | .4706 | .6580 | .7500 | **.4567** |
| Mixed occlusion | .64 | **.1935** | **.5750** | **.0651** | **.3442** | .6366 | **.5754** | .2816 | **.4882** | **.6943** | .7783 | .4100 |

All arms met the calibration budget (control/random/mixed FP/image
.390/.400/.425). Random Erasing did not transfer the budget to val600. Mixed
did, while changing AP/AP75/recall/R20/R40 by
+.0201/+.0105/+.0294/+.0345/+.0412 relative to control. R70 improved +.0518;
R100 changed only -.0047. The study is single-seed exploratory evidence, not a
statistically established augmentation advantage.

## Localization, confidence and error analysis

| Arm | Raw GT IoU≥.75 | Post-NMS GT IoU≥.75 | Raw IoU≥.50 | Score–IoU Spearman |
|---|---:|---:|---:|---:|
| Control | 400/749 (53.40%) | 149/749 (19.89%) | 698/749 | .3777 |
| Random | 421/749 (56.21%) | 156/749 (20.83%) | 696/749 | .3379 |
| Mixed | 423/749 (56.48%) | 159/749 (21.23%) | 700/749 | .3389 |

Mixed adds localization coverage, but weaker score–IoU correlation means much
of the raw gain is still lost during ranking/top-300/NMS. At the locked point,
mixed recovered/lost 59/37 control detections (net +22). Recovery/loss by
visibility was V20 14/8, V40 14/7, V70 14/4 and V100 17/18. Duplicate false
positives declined 20→17, while other background/localization false positives
rose 204→229.

COCO-area recall for control→mixed was medium .3143→.3238 and large
.6375→.6747; the split has only one small GT and neither model detects it, so
small-object conclusions are unsupported. Mixed recall improved in 27 of 55
scenes, declined in 9 and tied in 19. Scene gains are therefore broad but not
uniform; winter scenes 037 and 065 show the largest regressions. Pose recall
for lying/sitting/standing changed .4882/.5676/.5385 →
.5235/.6066/.5055, showing a standing trade-off.

## Cost and tracking

Feature extraction took 196.9 s Random and 200.8 s mixed; each cache is about
3.4 GiB. Training took 907.8/654.5 s with 8,000 image exposures, 923,622
trainable head parameters and 1.10 GiB peak MPS driver memory. Cached-head
latency was 12.30/11.06 ms/image versus 12.34 ms control, a noise-level
difference because inference architecture is identical. End-to-end DINOv3
latency was not re-profiled.

Accepted online W&B runs (all zero media/artifact uploads): feature extraction
[`34k6jvhd`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/34k6jvhd),
[`elwezcqw`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/elwezcqw);
training [`f7vdmqbe`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/f7vdmqbe),
[`0v8aiklp`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/0v8aiklp);
evaluation [`0z6svbbu`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/0z6svbbu);
corrected analysis [`a514lgmf`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/a514lgmf).
Smoke runs are `n9hadow8`, `fltlctd9`, `aio459m8`, and `40kcazp6`.

The holdout run `anfovh7j` failed before target inference because cleanup had
removed all 1,200 final/MVR caches. Regenerating roughly 10.2 GiB of persistent
cache with only 17 GiB free was rejected as unsafe and unnecessary. The first
error-analysis run `kdz3beto` is invalid because it included the one canonical-
excluded missing-visibility annotation; corrected run `a514lgmf` uses 749 GT.

## Boundaries and remaining limitations

- No holdout1200, LoRA, YOLO or thermal extension result was produced.
- val600 is development data and shares scenes with calibration; no fresh
  scene-disjoint confirmation exists for the new mixed arm.
- The one-seed train400 result cannot establish robustness across training
  randomness or train5000 scaling.
- Rectangle coverage does not identify visible body pixels; the few random
  overlaps with original V20/V40 boxes retain residual target-validity risk.
- Historical object-aware and vegetation results used train1000 and are context,
  not rows in the matched train400 table.

## Validation

The maintained repository suite passes with **564 passed, 3 skipped**. Focused
augmentation/analysis tests pass 13/13 and cover deterministic random/mixed
masking, target-coverage bounds, unchanged visibility metadata, bbox validity,
thermal equal-channel compatibility, train-only donors, size grouping,
duplicates and background false positives. Python compilation, JSON/CSV
parsing, manifest hashes/partition isolation, registry width, credential scan
and `git diff --check` also pass.

Local checkpoints: `outputs/phase16a7_occlusion_augmentation_20261127/`
under the artifact root. Random/mixed SHA-256 are
`d7338e91...d74bd37` and `603fa387...9457df`.
