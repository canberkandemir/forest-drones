# Frozen Full-MVR FCOS size, stride, and visibility localization audit

Date: 2026-10-29
Status: **COMPLETED — AUDIT ONLY**

## Scope

This report reuses the existing ForestPersons val600 diagnostics: 600 images,
749 GT people, original shared Frozen Full-MVR FCOS reference, saved raw/post-NMS
predictions, and the completed stride-8/FPN pilots. No inference or training was
run. The IoU-supervised-centerness result is reported separately as ranking
evidence, not as a replacement localization baseline.

## Localization by visibility and size

| Group | GT | Mean best IoU | IoU>=0.50 | IoU>=0.75 |
|---|---:|---:|---:|---:|
| All | 749 | 0.7132 | 704 (94.0%) | 323 (43.1%) |
| Visibility 20 | 174 | 0.6481 | 146 (83.9%) | 41 (23.6%) |
| Visibility 40 | 170 | 0.6875 | 159 (93.5%) | 54 (31.8%) |
| Visibility 70 | 193 | 0.7384 | 190 (98.4%) | 102 (52.8%) |
| Visibility 100 | 212 | 0.7644 | 209 (98.6%) | 126 (59.4%) |
| Max side <96 px | 120 | 0.6698 | 110 (91.7%) | 35 (29.2%) |
| Max side 96–192 px | 339 | 0.7285 | 319 (94.1%) | 162 (47.8%) |
| Max side >=192 px | 290 | 0.7134 | 275 (94.8%) | 126 (43.4%) |

The 45 strict IoU<0.50 failures are predominantly scale-related: 22 scale
dominant, 21 mixed center/scale, and only 2 center dominant. Thirty-seven are
visibility 20/40. Median center error is 0.0561 GT diagonals, median absolute
log-width error 0.1287, and height error 0.0976. This supports a localization
problem, not a confirmed coordinate-transform bug.

## Raw versus post-processing coverage

For the matched two-epoch shared control, every decoded raw grid box gives
734/749 GT with IoU>=0.50 and 527/749 with IoU>=0.75. After the canonical
top-300/NMS path, coverage is 704/749 and 323/749. Thus ranking/top-k/NMS
removes 30 IoU>=0.50 opportunities and 204 IoU>=0.75 opportunities, while
raw boxes still show a substantial high-IoU deficit. Both localization and
ranking matter; ranking alone cannot recover all errors.

The IoU-centerness arm improved pre-NMS top-300 score-IoU Spearman from 0.4095
to 0.4676 and raw IoU>=0.75 coverage from 527 to 533, but its locked FP/image
rose from 0.4233 to 0.4550. These are ranking results with only a small box
coverage change, not evidence that the localization bottleneck is solved.

Representative existing examples remain in:

`outputs/error_analysis/dinov3_mvr_paper_alignment_localization_20261028_rerun1/`

including `best_candidate_iou_cdf.png`, `high_iou_coverage_by_visibility.png`,
and per-GT diagnostics.

## Stride and multiscale audit

The active detector uses stride-16 patch centers and short-side 672. Train5000
assignment statistics show visibility-20 GT receive 7.08 positives on average
versus 8.26 for visibility-100; 146/6,415 training GT have maximum resized side
below two strides. Val600 has only 18 GT in that 1–2-stride range, so stride is
a plausible small-object contributor but not a complete explanation.

Existing implementations and outcomes:

| Variant | New parameters | Result | Decision |
|---|---:|---|---|
| Learned stride-8 adapter | 26,400 | AP75 0.0576, AR@100 0.3943, R20 0.4598 at matched FP | NO-GO |
| FPN strides 16/32/64 | 461,760 adapter/pyramid parameters in the pilot head | AP75 0.1622, AR@100 0.4579, R20 0.6149 | NO-GO |
| Central-top4 assignment | no model parameters | AP75 0.2012, AR@100 0.4650, R20 0.5690 | NO-GO |

Stride-8 increased positives by 13.5% but lost 155 detections and reduced
matched-budget recall. FPN also reduced AP75 and R20. These failures make another
multiscale architecture unjustified without a new hypothesis.

## Decision and recommended next experiment

**NO-GO for another stride-8 or FPN experiment.** The evidence supports a
resolution/representation limitation for the smallest and most occluded people,
but the existing denser-grid and pyramid implementations did not improve it and
introduced substantial calibration/localization losses.

The one justified follow-up is a **resolution-only pilot**: keep the original
shared stride-16 Full-MVR FCOS, assignment, Smooth L1, centerness, optimizer and
inference unchanged, but extract matched features at short-side **1008**. Use
train400 for a two-epoch feasibility run before any train5000 scaling. This
isolates patch/image resolution from multiscale architecture. It requires a new
feature cache and should be judged by AP75, AR@100, raw/post IoU>=0.75 coverage,
R20/R40, actual FP/image<=0.425, latency and peak memory.

GO requires AP75 and IoU>=0.75 coverage improvement without AR@100 or R20/R40
loss above 0.01, actual FP/image<=0.425, and acceptable memory/latency. Otherwise
NO-GO and stop local resolution experimentation.

## Sources

- `docs/reports/dinov3_mvr_paper_alignment_localization_audit_2026-10-28.md`
- `docs/reports/dinov3_mvr_fcos_positive_assignment_audit_2026-10-28.md`
- `docs/reports/dinov3_lora_stride8_fcos_train400_comparison_2026-10-14.md`
- `docs/reports/dinov3_lora_fpn_fcos_train400_pilot_2026-10-13.md`
- `docs/reports/dinov3_mvr_fcos_quality_scoring_preparation_2026-10-29.md`
