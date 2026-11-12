# RGBTDronePerson RGB–Thermal Registration Pilot

**Date:** 2026-11-05
**Decision:** **NO-GO for registration-dependent Fusion**

## Protocol

The pilot selected 24 filenames uniformly over the sorted 1,013 official-train
pairs that have modality-specific labels. Selection used filenames only—no
boxes, detections, or registration outcomes. Even positions formed a 12-pair
development partition and odd positions a 12-pair held-out diagnostic
partition. Dataset scene independence remains unverifiable because the release
contains no scene, flight, video, or timestamp identifiers.

Every transform was fitted independently from RGB and thermal pixels at 0.5
scale and lifted to native 640x512 coordinates. Candidate methods were bounded
phase-correlation translation, normalized-mutual-information translation,
gradient-patch translation, gradient-patch RANSAC affine/homography, and local
patch displacement. Degenerate transforms and transforms that failed to
improve the image-content score were rejected. No person annotation entered
fitting or method selection.

The predeclared lock required at least 80% development success. A locked
method additionally required held-out median/p95 center residuals <=4/8 px,
improvement over identity, and therefore stride-8-compatible residual error.

## Development result

| Image-content method | Successful pairs | Median content gain among successes |
|---|---:|---:|
| Phase translation | 7/12 (58.3%) | +0.0276 |
| Mutual-information translation | 8/12 (66.7%) | +0.0055 |
| Patch-feature translation | 1/12 (8.3%) | +0.0499 |
| Patch RANSAC affine | 0/12 | — |
| Patch RANSAC homography | 0/12 | — |
| Local patch displacement | 6/12 (50.0%) | +0.0339 |

No method met the 80% lock criterion. Affine and homography failed because
cross-modal patch correspondences never provided sufficient RANSAC support,
not because a transform was forced through weak matches. Successful estimated
translations were also unstable: mutual-information shifts ranged from -12
to +32 px horizontally and -28 to +32 px vertically.

## Held-out annotation diagnostic

Annotations were loaded only after the content-only development decision.
They are a diagnostic proxy rather than independent landmarks: RGB and thermal
boxes can represent modality-specific extents, object motion, and parallax.

| Method (successful pairs only) | Pair success | Matched regions | Median center error before -> after | P95 after | Median IoU before -> after |
|---|---:|---:|---:|---:|---:|
| Identity | 12/12 | 114 | 10.41 -> 10.41 px | 19.58 px | 0.0438 -> 0.0438 |
| Phase translation | 6/12 | 63 | 11.31 -> 9.85 px | 23.54 px | 0.0204 -> 0.0566 |
| Mutual information | 4/12 | 39 | 11.40 -> 15.62 px | 30.20 px | 0.0425 -> 0.0000 |
| Patch translation | 1/12 | 5 | 8.94 -> 8.94 px | 13.13 px | 0.1475 -> 0.0913 |
| Local patch displacement | 7/12 | 64 | 12.06 -> 17.94 px | 48.49 px | 0.0000 -> 0.0000 |

Phase translation gave a small median improvement only on half the pairs, but
its p95 error worsened and remained almost three stride-8 cells. Mutual
information and local alignment improved their own content objectives on some
images while worsening the independent box diagnostic. This demonstrates why
similarity-objective gain alone is not evidence of geometric registration.

## Feasibility and decision

Global affine/homography is not supported by stable cross-modal matches.
Translation is scene-dependent and fails frequently. The tested local method
is also unstable and substantially worsens held-out residuals. No method is
reliable enough to warp RGB features into the thermal stride-8 frame or to
make thermal labels valid for RGB predictions.

**NO-GO:** do not resume registration-dependent RGB–thermal Fusion on this
release. Thermal-reference detection remains scientifically valid by itself.
Fusion would require camera calibration/rectification supplied by the dataset
authors, verified per-pair landmarks, or another paired dataset with documented
registration (for example WiSARD/RGBTDronePerson metadata not present here).
A learned registration network is not justified by this bounded pilot and
would also require trustworthy geometric supervision.

## Cost and artifacts

The CPU-only run took 64.8 s for 24 pairs (median 2.74 s/pair for all six
candidate estimators); no detector inference, model training, or feature cache
was used. Four synthetic coordinate/warp tests passed.

- Implementation: `src/forestpersons/rgbt_registration.py`
- Runner: `scripts/run_rgbtdroneperson_registration_pilot.py`
- Tests: `tests/test_rgbt_registration.py`
- Canonical output: `outputs/rgbtdroneperson/registration_pilot_20261105_rerun2`
- Machine-readable results: `summary.json`, `pair_method_results.csv`,
  `heldout_annotation_diagnostics.csv`, `manifest.json`
- Visuals: `before_after_gallery.jpg`

The earlier unsuffixed run stopped only at JSON serialization, and `rerun1`
completed before the final visualization/decision-label correction. Both are
preserved; `rerun2` is canonical.
