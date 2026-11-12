# Frozen Full-MVR FCOS Positive-Assignment Audit

Date: 2026-10-28
Status: completed analysis; no training or inference

## Conclusion

No positive-assignment correctness bug explains the Full-MVR FCOS high-IoU
gap. The production stride-16 rule gives exact L/T/R/B targets and abundant
positives to nearly every person. Overlap ambiguity, fallback targets, and
zero-positive GT are too rare to be dominant. Assignment is nevertheless a
plausible **secondary supervision imbalance**: small and low-visibility people
receive fewer, less-centered locations, and each location contributes equally
to regression.

The one supported minimal follow-up is a two-epoch **regression-only central
top-4 positive selection** pilot. Classification assignment should remain
unchanged; box and centerness losses should use at most the four final-owned
locations nearest each GT center. This isolates localization supervision and
avoids repeating unsuccessful denser-grid/FPN experiments.

## Production assignment

Verified in `src/forestpersons/dinov3_detector.py::build_fcos_targets`:

- one patch grid at stride 16 after short-side-672 resize;
- cell centers at `(index + 0.5) * 16`;
- candidate center strictly inside the resized GT and within a 1.5-stride
  (24-pixel) center-sampling radius;
- nearest-center fallback when no grid center lies inside the box;
- smallest resized-area GT owns a contested cell;
- L/T/R/B distances divided by stride 16;
- centerness `sqrt(min(l,r)/max(l,r) * min(t,b)/max(t,b))`.

Every non-fallback positive target decodes exactly to its resized GT. A fallback
whose cell center lies outside a tiny GT must clamp a negative side distance to
`1e-3`; its target is therefore geometrically imperfect. This occurs for only
7/6,415 train GT and for no val600 GT.

## Corrected train5000 audit

This audit resolves samples by `image_id` and verifies `file_name`, matching the
corrected trainer and its history: **6,415 GT and 50,525 positive cells**. The
older 6,431-GT audit used the pre-fix filename lookup and should not be used as
the current training count.

| Visibility | GT | Mean positives | Median | <=4 positives | Fallbacks | Max-centerness median | Median target distance (stride units) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1,423 | 7.082 | 9 | 297 | 4 | 0.756 | 1.844 |
| 40 | 1,440 | 7.787 | 9 | 160 | 1 | 0.796 | 2.281 |
| 70 | 1,595 | 8.194 | 9 | 95 | 0 | 0.824 | 2.700 |
| 100 | 1,957 | 8.261 | 9 | 111 | 2 | 0.830 | 2.703 |
| All | 6,415 | 7.876 | 9 | 663 | 7 | 0.807 | 2.391 |

Visibility-20 GT receive 14.3% fewer positives than visibility-100 GT and have
lower best centerness. This is measured imbalance, but not assignment collapse:
all visibility-20/40 GT retain at least one final positive.

### Resized object size

| Maximum resized side | GT | Mean positives | <=4 positives | Fallbacks | Max-centerness median |
|---|---:|---:|---:|---:|---:|
| <1 stride | 1 | 1.000 | 1 | 1 | 0.0019 |
| 1-2 strides | 145 | 2.338 | 145 | 4 | 0.512 |
| 2-4 strides | 1,525 | 6.210 | 430 | 1 | 0.670 |
| >=4 strides | 4,744 | 8.582 | 87 | 1 | 0.841 |

Small-object supervision is sparse and less centered. However, only 146/6,415
train GT are below two resized strides, so it cannot alone explain the global
AP75 gap.

## Ambiguous and multiple-GT assignment

- 204/50,525 candidate cells (0.40%) are contested.
- 175/6,415 GT (2.73%) touch at least one contested cell.
- Production records 121 smaller-GT overwrites.
- One visibility-70 GT ends with zero final-owned cells after overlap resolution.
- Val600 has zero contested cells, zero fallbacks, and zero zero-positive GT.

Therefore overlap ownership is a real edge case but cannot explain val600's
systematic localization weakness.

## Assignment geometry versus saved val600 localization

All 749 GT were joined to the existing Frozen MVR post-NMS diagnostics.

| Final positives/GT | GT | Mean best IoU | IoU>=0.50 | IoU>=0.75 rate |
|---|---:|---:|---:|---:|
| 1 | 5 | 0.404 | 1 | 0.0% |
| 2-4 | 41 | 0.650 | 37 | 19.5% |
| 5-8 | 94 | 0.676 | 84 | 30.9% |
| >=9 | 609 | 0.726 | 582 | 47.0% |

Positive count and best IoU have Spearman correlation 0.216. The relationship
persists weakly within large (0.099), medium (0.201), and visibility groups
(0.104-0.251), but object scale and occlusion remain major confounders. The
small 1-2-stride group has correlation 0.583 but only 18 val GT.

| Val group | GT | Mean positives | IoU>=0.75 rate |
|---|---:|---:|---:|
| Visibility 20 | 174 | 7.724 | 23.6% |
| Visibility 40 | 170 | 8.076 | 31.8% |
| Visibility 70 | 193 | 8.508 | 52.8% |
| Visibility 100 | 212 | 8.646 | 59.4% |
| 1-2 resized strides | 18 | 2.500 | 5.6% |
| 2-4 resized strides | 116 | 6.724 | 31.0% |
| >=4 resized strides | 615 | 8.727 | 46.5% |

### Interpretation

**Observed:** fewer positives accompany worse localization, especially for
small and visibility-20 GT. Yet 609 GT already receive at least nine exact box
targets, and fewer than half reach IoU 0.75. Assignment quantity is therefore
not the dominant bottleneck.

**Hypothesis:** equal per-location regression reduction overweights large and
clear GT and includes less-central features that may carry weaker localization
evidence. The paired data do not prove that central filtering will improve the
learned regressor.

## Existing alternatives

- Stride-8 increased positives by 13.5% but reduced AP75 from 0.2421 to 0.0576
  and matched-budget R20 from 0.6724 to 0.4598. More grid positives alone is
  explicitly unsupported.
- The train400 FPN pilot reduced AP75 from 0.2379 to 0.1622 and R20 from 0.6667
  to 0.6149. Multi-level scale assignment is not ready for scaling.
- The YOLO-style task-aligned head reached AP75 0.0171, but changed head, loss,
  initialization, and assignment together; it cannot isolate assignment.
- ATSS is not implemented in the active MVR-FCOS path. Introducing it would be
  a larger, multi-factor change than the evidence supports.

## One minimal controlled assignment experiment

**Regression-only central top-4 selection:** preserve the current classification
positive mask and smallest-area ownership. For each GT with final-owned cells,
use only the four cells nearest its geometric center for SmoothL1 box and
centerness BCE; keep all other architecture, losses, decoding, and classification
targets unchanged. Preserve the existing fallback for GT with fewer cells.

A post-ownership geometry projection retains 25,010 regression locations versus
50,525 currently and narrows mean locations/GT from 7.08-8.26 across visibility
groups to 3.77-3.95. It preserves the existing single zero-positive GT and
creates no new one. It does not add spatial detail or improve labels; it tests
only whether concentrated, better-balanced regression supervision helps.

Protocol:

1. Initialize control and experimental arms from the same completed 20-epoch
   shared Frozen Full-MVR checkpoint; reuse the verified two-epoch SmoothL1
   control if all hashes/settings match.
2. Train two train5000 epochs with identical cached features, ordering, seed,
   AdamW, LR, clipping, SmoothL1, classification assignment, and inference.
3. Select thresholds on calibration200 only and apply unchanged to val600.
4. Report AP75, AR@100, IoU>=0.75 coverage, R20/R40, and actual FP/image.

Predeclared **GO** criteria for 20 epochs:

- AP75 improves by at least 0.015;
- IoU>=0.75 coverage improves by at least 0.02 absolute (at least 15/749 GT);
- AR@100 does not decrease by more than 0.003;
- R20 and R40 each do not decrease by more than 0.01 at the calibration-locked
  operating point;
- actual val600 FP/image remains <=0.425;
- no additional GT loses all regression supervision.

Failure of any guardrail is **NO-GO**. Estimated cost is one new cached-feature
arm, about 14-16 minutes and 1.1 GiB peak MPS memory, because the identical
control already exists. This recommendation is lower confidence than the prior
loss audit and should not be interpreted as evidence that assignment is the
primary defect.

## Artifacts and validation

- Script: `scripts/audit_mvr_fcos_positive_assignment.py`
- Focused tests: `tests/test_mvr_fcos_assignment_audit.py`
- Output: `$LOGXY_ARTIFACT_ROOT/outputs/error_analysis/mvr_fcos_positive_assignment_audit_20261028_rerun4/`
- Tests: **30 passed** across assignment, stride-8, LoRA scaling, and MVR paths.
