# Vegetation-occlusion augmentation confirmation

Date: 2026-10-28
Status: **COMPLETED**
Decision: **NO-GO for train5000 scaling**

## Protocol

This experiment tested whether the promising one-seed train1000 pilot was
reproducible. Three matched seed pairs (20261012, 20261013, and 20261014) used
the same nested train1000 images, Full-MVR FCOS architecture, initialization,
20-epoch budget, and uniform sampling. Controls used the original cached
features; vegetation arms regenerated features from deterministic image-space
occlusions. Only augmentation randomness and the matched training seed varied.

Operating thresholds were selected independently for every checkpoint on
calibration200 at the nominal 0.425 FP/image target and then transferred
unchanged. The primary test contains all 216 validation images from the only
two scenes unused by train1000, val600, calibration200, and holdout1200. It has
586 GT people (visibility 20/40/70/100: 186/38/167/195). Selection used scene
identity before reading annotations. The old holdout1200 is secondary because
it has already informed repeated development decisions.

## Fresh scene-disjoint test

| Seed | Arm | AP | AP75 | AR@100 | Recall | FP/image | R20 | R40 | R70 | R100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261012 | Control | .3485 | .1717 | .4352 | .7184 | .2130 | .2473 | .6316 | .9461 | .9897 |
| 20261012 | Vegetation | .3670 | .1985 | .4553 | .7440 | .2269 | .3333 | .5789 | .9641 | .9795 |
| 20261013 | Control | .3335 | .1631 | .4454 | .7321 | .4722 | .3065 | .6579 | .9222 | .9897 |
| 20261013 | Vegetation | .3495 | .1490 | .4503 | .7730 | .2778 | .4570 | .7105 | .9222 | .9590 |
| 20261014 | Control | .3445 | .1350 | .4466 | .7457 | .2407 | .3495 | .6579 | .9281 | .9846 |
| 20261014 | Vegetation | .3380 | .1396 | .4213 | .7082 | .1481 | .3280 | .5789 | .8802 | .9487 |

Mean vegetation-minus-control deltas across seeds were: AP +.0094 (SD .0138),
AP75 +.0057 (.0205), AR@100 -.0001 (.0231), recall +.0097 (.0416), R20
+.0717 (.0869), R40 -.0263 (.0696), R70 -.0100 (.0340), and R100 -.0256
(.0136). The paired image-bootstrap 95% interval for recall was [-.0046,
+.0245]; it crosses zero. R20's interval was positive [.0390, .1075], but the
effect was seed-dependent and seed 20261014 regressed by .0215. The test has
only two scenes and 38 visibility-40 instances, so the apparently positive R20
interval is not strong independent evidence across environments.

The paired GT outcomes (vegetation-only/control-only) were 31/16, 49/25, and
25/47 for seeds 20261012/13/14. The corresponding visibility-20 outcomes were
25/9, 34/6, and 19/23. Thus the third seed reverses the apparent benefit rather
than merely producing fewer total detections. One transferred control operating
point also exceeded the target (0.4722 FP/image), demonstrating calibration
drift on the new scenes.

## Secondary holdout1200

Mean deltas were AP -.0072, AP75 -.0096, AR@100 -.0145, recall -.0084, R20
+.0098, R40 -.0232, and R100 -.0231. Recall's paired 95% interval was
[-.0193, .0025], and R20's was [-.0143, .0341]. Seed 20261014 again regressed
in recall (-.0390) and R20 (-.0499). The seed-20261013 vegetation point reached
0.4292 FP/image, above the nominal budget. This previously inspected benchmark
does not confirm the original pilot gain.

## Cost and validity

- New seed-13/14 training took 1,578--1,682 seconds per arm; all runs completed
  20 epochs with finite losses, 1,000 unique images/epoch, and 10,252 positive
  locations/epoch.
- Vegetation feature extraction took 449.5 and 451.7 seconds and produced about
  8.5 GiB per seed. Seed 13/14 augmented 505/502 annotations in 396/391 images.
- The confirmation directory occupies about 18 GiB. Fresh test caches add
  about 1.9 GiB. Peak memory was not persisted by these four new trainer runs;
  the matched seed-12 pilot recorded 1.10 GiB MPS driver memory.
- The primary test is scene-disjoint from all development sets, but only two
  scenes are available. holdout1200 is larger but repeatedly examined.

## Conclusion

Vegetation occlusion can increase R20 for some seeds, but it does not provide a
stable overall, R40, AR, or AP75 improvement. It also consistently reduces
R100 on both evaluations. The confirmation therefore fails the stated success
criterion. **Do not scale this augmentation to train5000.** Preserve it as a
negative/mixed result; a future revisit would require more independent scenes
and either online augmentation diversity or a better validated vegetation
compositing model.

Machine-readable results are under
`$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/occlusion_augmentation/confirmation_3seed_20261027/`.
