# Frozen DINOv3 Full-MVR FCOS occlusion augmentation pilot

Date: 2026-10-27
Status: **TRAIN1000 PILOT COMPLETED**
Decision: **controlled masking NO-GO; vegetation occlusion GO for confirmation**

## Scope and resource decision

This experiment tests whether image-space occlusion before frozen DINOv3
feature extraction helps low-visibility detection. Masking cached features was
explicitly rejected because it is not equivalent to image occlusion through
the backbone. A train5000 Full-MVR cache occupies about 43 GiB; two arms would
need about 86 GiB while only 57 GiB was free. A sequential train5000 execution
would also take roughly six hours and require discarding newly generated
caches. The attempted full controlled cache was therefore stopped at 600/5000
and its incomplete 5.1 GiB temporary cache moved to Trash.

The bounded experiment uses the existing nested train1000 manifest and its
existing matched uniform Full-MVR checkpoint. All three arms use the same 1,000
images, 20 epochs, seed 20261012, initial model state, architecture, AdamW
settings, losses, short side 672, and uniform sampling. Calibration200 selects
operating thresholds; they are applied unchanged to holdout1200.

## Augmentations

- **Controlled:** a deterministic rectangle covering 20--40% of the GT box,
  filled with the median color of a surrounding ring.
- **Vegetation:** the same deterministic target selection and occluder geometry,
  filled by an irregular softly blended crop from another train-manifest forest
  background. Donor crops do not overlap annotated people and must pass a
  fixed green-content heuristic. This is a color heuristic, not semantic
  vegetation segmentation.
- Only visibility-70/100 annotations are synthetically occluded. Real 20/40
  examples are preserved because bounding boxes do not reveal which pixels are
  the remaining visible evidence.

Both arms augmented the same 501 annotations in 384/1000 images. Vegetation
used 603 accepted donors from 1,822 geometrically valid candidates. Bounding
boxes and image geometry were unchanged. Example pairs are stored under
`$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/occlusion_augmentation/train1000_*_examples_20261027/`.

## Locked holdout1200 results

The table uses each model's threshold selected only on calibration200 for the
nominal 0.425 FP/image budget. All transferred operating points remained under
the limit.

| Arm | Threshold | AP | AP50 | AP75 | AR@100 | Recall | Precision | FP/image | R20 | R40 | R70 | R100 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform baseline | 0.61 | 0.2716 | 0.7152 | 0.1123 | 0.4012 | 0.7290 | 0.7138 | 0.3558 | 0.3812 | 0.6576 | 0.8542 | 0.9508 | 1065/427/396 |
| Controlled | 0.60 | 0.2657 | 0.6952 | 0.1387 | 0.4060 | 0.7221 | 0.7281 | 0.3283 | 0.4692 | 0.6212 | 0.7813 | 0.9441 | 1055/394/406 |
| Vegetation | 0.58 | 0.2805 | 0.7230 | 0.1342 | 0.4025 | 0.7399 | 0.7061 | 0.3750 | 0.4399 | 0.6727 | 0.8397 | 0.9418 | 1081/450/380 |

Relative to baseline, controlled masking recovered/lost 97/107 GT: the net
visibility changes were +30/-12/-25/-3 for visibility 20/40/70/100.
Vegetation recovered/lost 96/80 GT, with net changes +20/+5/-5/-4. Thus the
vegetation arm's overall gain is concentrated in the intended 20/40 strata,
although it loses a small number of clearer people.

At the lower calibration-locked 0.35 target, baseline/controlled/vegetation
recall was 0.6995/0.6940/0.7310, R20 was 0.3578/0.4399/0.4223, and actual
FP/image was 0.2683/0.2708/0.3358. The vegetation improvement is therefore not
limited to one threshold, while controlled masking consistently trades clearer
person recall for R20.

## Cost

| Arm | Feature extraction | Cache | Training | Peak MPS driver memory | Cached-head inference |
|---|---:|---:|---:|---:|---:|
| Controlled | 456.0 s | 8.5 GiB | 1699.1 s | 1.10 GiB | 13.98 ms/image |
| Vegetation | 463.2 s | 8.5 GiB | 1669.8 s | 1.10 GiB | 14.39 ms/image |

Inference architecture is unchanged; small latency differences are measurement
noise. Augmentation adds feature-extraction/cache cost only during training.

## Decision and limitations

- **Controlled masking: NO-GO.** R20 and AP75 rise, but R40, R70, overall
  recall, AP, and net detections decline. It should not replace the baseline.
- **Vegetation occlusion: GO for a larger confirmation experiment.** It improves
  overall recall by 1.10 points, R20 by 5.87 points, R40 by 1.52 points, AP by
  0.89 points, and AP75 by 2.19 points while remaining below 0.425 FP/image.

This is one seed and train1000 rather than the requested train5000 scale.
holdout1200 has been inspected repeatedly and is not an untouched final test.
The donor heuristic does not prove semantic vegetation, and one deterministic
augmented view per image provides less diversity than online augmentation.
Before a publication claim, confirm the locked vegetation configuration on a
fresh scene-disjoint set. Train5000 scaling also requires about 43 GiB of
temporary cache space per arm; only the vegetation arm is justified for it.

Canonical metrics, prediction dumps, paired diagnostics, and the recall/FP
plot are under
`$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/occlusion_augmentation/evaluation_train1000_calibration200_holdout1200_20261027/`.
