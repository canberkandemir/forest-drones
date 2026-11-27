# Phase 16A.8 — Visibility-aware training

Date: 2026-11-27
Status: **COMPLETED BOUNDED SINGLE-SEED RGB STUDY**

## Scope and historical audit

The canonical Frozen DINOv3 ViT-S/16 + Full-MVR + shared FCOS model, target
assignment, Smooth L1 regression, centerness, preprocessing and evaluation
were preserved. The matched Phase 13/16A.7 train400 control was reused after
verifying the same manifest, seed, initialization hashes, optimizer, 20 epochs,
8,000 exposures and caches.

Sampling-only configuration B was not repeated. The October 26 train5000 study
already used image weight = maximum person weight with V20/V40/V70/V100
weights 2.0/1.5/1.0/1.0. Its locked holdout result was AP 0.3474, AR100
0.4700, recall 0.8207, R20 0.6334 and FP/image 0.3450, versus a differently
budgeted train5000 control. It is a historical reference, not a matched
train400 row. No previous visibility-weighted FCOS classification-loss run was
found, so C and the new sampling/loss interaction D were executed.

## Implementation and controls

Each positive FCOS location receives the visibility of its final owning GT.
Competing GTs still use the production smallest-area ownership rule. Only the
positive focal-classification term is weighted; background classification,
regression and centerness are unchanged. Raw weights are 2.0/1.5/1.0/1.0.
They are divided by the expected positive-cell weight under the arm's sampling
plan (C 1.31433067; D 1.43608988), preserving expected mean positive weight
1.0 without cancelling weights in batch-size-one images. Weighted and
unweighted classification losses are logged.

D uses replacement sampling and assigns an image the maximum configured weight
among its people. Total exposure remains 400 images/epoch, but unique images
average 247.15/epoch. Over 20 epochs, C exposures by annotated person were
V20/V40/V70/V100 = 2,320/2,360/2,520/3,180; D changed these to
3,367/2,605/1,830/2,344. Thus D increased V20/V40 exposure 45.1%/10.4% while
reducing high-visibility diversity. No labels were missing in train400.

The frozen train400 contains 519 people: V20/V40/V70/V100 counts
116/118/126/159; standing/sitting/lying counts 101/298/120; COCO-style
small/medium/large counts 2/169/348; and 222 scene folders. None of these 400
images mixes visibility categories (multi-person images share one visibility),
although mixed-category behavior is covered by focused synthetic tests. The
train400, calibration200 and val600 manifests have zero filename overlap.

An initial three-epoch C attempt exposed an invalid image-wise normalization
that cancelled weights in single-visibility images; it was interrupted and is
excluded. A first two-epoch D attempt used C's normalizer, was interrupted when
the changed sampling distribution inflated mean loss scale, and is also
excluded. Corrected v2 runs are the only reported models.

## Matched val600 results

Thresholds were selected on calibration200 only and transferred unchanged.

| Arm | AP | AP50 | AP75 | AR100 | Precision | Recall | R20 | R40 | R70 | R100 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A standard control | .1735 | .5280 | .0547 | .3387 | .6461 | .5461 | .2471 | .4471 | .6425 | .7830 | .3733 |
| C visibility loss | .1926 | .5599 | .0562 | .3503 | .6265 | **.5754** | **.2931** | **.4882** | **.6891** | .7736 | **.4283** |
| D sampling + loss | **.2002** | .5573 | **.0858** | .3477 | .6341 | .5207 | .2529 | .4059 | .6477 | .7170 | .3750 |
| Phase 16A.7 mixed occlusion | .1935 | **.5750** | .0651 | .3442 | .6366 | **.5754** | .2816 | **.4882** | **.6943** | **.7783** | .4100 |

C changes AP/AP75/recall/R20/R40 by +.0191/+.0016/+.0294/+.0460/+.0412.
Its calibration point met the budget at .415 FP/image, but transferred to
.4283 on val600, exceeding the target by .0033. This is explicitly a budget
overshoot and was not repaired using val labels. D changes AP/AP75 by
+.0268/+.0312 and meets the budget, but recall/R40/R100 decline
-.0254/-.0412/-.0660. It therefore improves localization while sacrificing
detection coverage. Phase 16A.7 mixed occlusion retains the strongest balanced
budget-compliant train400 result; C matches its overall recall and R40 but has
lower AP50/AP75 and misses the FP target narrowly.

Raw IoU>=.75 GT coverage is 400/749 A, 422/749 C and 420/749 D; top-300
pre-NMS coverage is 370/392/391 and saved post-NMS coverage 149/155/161.
Pre-NMS score-IoU Spearman weakens .3777→.3464/.3347, so improved box geometry
does not improve ranking alignment.

## Error analysis

C recovered/lost 51/29 baseline GT (net +22). By visibility, recovered versus
lost is V20 13/5, V40 11/4, V70 13/4 and V100 14/16. D recovered/lost 53/72
(net -19): V20 12/11, V40 12/19, V70 15/14, V100 14/28. C improves 25 of 55
scenes, declines in 13 and ties in 17; D improves 15, declines in 24 and ties
in 16.

Large-object recall A/C/D is .6375/.6784/.5874; medium recall
.3143/.3143/.3524. Only one small GT exists and none is detected. Pose recall
for lying/sitting/standing is A .4882/.5676/.5385, C .4824/.6004/.6154 and D
.4294/.5512/.5275. C's gains concentrate in sitting/standing and large people,
not lying or medium people. Background/localization FP count rises 204→240 for
C; duplicate FP falls 20→17. D has 211 background/localization and 14 duplicate
FPs.

## Cost, tracking and boundaries

C/D train for 446.2/433.6 s, peak at 1.180 GiB MPS, and retain 923,622
trainable parameters. Cached-head latency is 12.55/11.70 ms/image versus 12.49
ms control; architecture is unchanged and differences are timing noise.

Accepted online W&B runs (zero media/artifact uploads): C `u9up7xgj`, D
`sfkyyjvw`, matched evaluation `8j3aaiwz`, saved-prediction analysis
`6bcenxib`, corrected smoke `ksz2ouk6`. Earlier diagnostic smoke runs and the
two interrupted normalization checks are not reported as experiments.

The study is single-seed and val600 is development data, not a fresh
scene-disjoint test. holdout1200 was not run because cleanup removed its
roughly 10.2 GiB feature caches and only about 15 GiB was free. The optional
thermal extension and configuration E were not executed. No result here
supports generalization beyond val600.

Focused tests passed 16/16. The maintained suite passed 571 tests with 3
skips; Python compilation, JSON/CSV shape checks, secret scan and
`git diff --check` passed. An unscoped repository-root pytest invocation also
collected vendored DEIMv2 and legacy root Ultralytics smoke files and stopped
on their absent optional `tensorboard`/`ultralytics` dependencies; these are
outside the maintained `tests/` suite and were not altered.
