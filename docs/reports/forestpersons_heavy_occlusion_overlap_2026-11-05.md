# ForestPersons heavy-occlusion overlap study

**Date:** 2026-11-05
**Status:** **COMPLETED — targeted-fusion opportunity identified; no fusion implemented**

## Protocol

This analysis reuses the final matched holdout1200 consolidation without model
inference or threshold tuning. The split contains 1,200 images and 1,461 GT
people and is exact-image-disjoint from train5000, calibration200 and val600,
but not scene-disjoint. YOLO11s uses its calibration-locked threshold 0.04;
Frozen Full-MVR FCOS uses the previously published conservative threshold 0.59.
Matching is greedy one-to-one at IoU 0.50.

The candidate-failure diagnostic uses each GT's best **saved post-NMS** box.
It therefore distinguishes saved-candidate localization/selection failures but
must not be interpreted as proof that a raw pre-NMS proposal was absent. YOLO
saved predictions have a 0.001 floor; Frozen MVR retains top-300 post-NMS
candidates with an effective score floor near 0.098.

## Visibility-specific overlap

| Visibility | GT | Both | YOLO only | Frozen only | Neither | YOLO recall | Frozen recall | Oracle union |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 341 | 186 | 82 | **29** | 44 | 0.7859 | 0.6305 | **0.8710** |
| 40 | 330 | 243 | 48 | **13** | 26 | 0.8818 | 0.7758 | **0.9212** |
| 70 | 343 | 305 | 20 | 6 | 12 | 0.9475 | 0.9067 | 0.9650 |
| 100 | 447 | 434 | 6 | 7 | 0 | 0.9843 | 0.9866 | 1.0000 |
| **All** | **1,461** | **1,168** | **156** | **55** | **82** | **0.9062** | **0.8371** | **0.9439** |

Frozen MVR uniquely detects 55 YOLO misses; **42/55 are visibility 20 or 40**.
The non-deployable oracle gain over YOLO is +3.76 recall points overall,
+8.50 R20 points, and +3.94 R40 points. This is meaningful complementary
evidence, but it assumes GT can choose between model outputs and is not a
fusion result. Conversely, YOLO uniquely detects 130 low-visibility people and
70 low-visibility people are missed by both models.

## Miss decomposition from saved candidates

| Visibility/model | FN | Saved IoU>=.50 candidate not an operating TP | Saved IoU .10–.50 | Saved IoU<.10 |
|---|---:|---:|---:|---:|
| 20 / YOLO | 73 | 24 | 31 | 18 |
| 20 / Frozen MVR | 126 | 78 | 46 | 2 |
| 40 / YOLO | 39 | 20 | 8 | 11 |
| 40 / Frozen MVR | 74 | 37 | 37 | 0 |
| All / YOLO | 137 | 58 | 45 | 34 |
| All / Frozen MVR | 238 | 133 | 103 | 2 |

Frozen MVR almost always has some saved spatial overlap, but many candidates
are mislocalized or fail score/one-to-one operating selection. This agrees with
the raw-candidate post-processing audit: at the calibration-locked 0.57 point,
Frozen misses included 115 NMS losses, 40 top-k losses, 34 retained candidates
below threshold and 33 raw localization failures. The exact counts are not
transferred to threshold 0.59; they are supporting mechanism evidence only.

## Historical fusion findings

1. **Raw union/NMS and weighted-box fusion were NO-GO.** On val600 their best
   recall under 0.425 FP/image was 0.8838 and 0.8652, both below YOLO alone.
   Mixed score scales and the large DINO candidate volume admitted background
   boxes before useful complements could be isolated.
2. **Selective A/B initially failed transfer of the FP budget.** Calibration-
   locked val600 FP/image was 0.4633/0.4383. Their AP and AR were below YOLO,
   so the gains were operating-point recall rather than ranking dominance.
3. **Independent Selective B was a limited success, not a failed experiment.**
   Using the older LoRA-FCOS detector, it improved holdout recall 0.9062 ->
   0.9185 and R20 0.7859 -> 0.8035 at 0.3533 FP/image, rescuing 23 and losing
   five GT. However AP/AR fell 0.5710/0.6373 -> 0.5510/0.6260 and the paired
   R20 confidence interval included zero. It remains an optional recall mode.
4. **Calibrated support ranking did not solve selection.** It failed the val600
   FP budget and recovered none of the reference DINO-only GT. Duplicate
   suppression alone is therefore not the dominant unresolved problem.

These studies used the earlier LoRA-FCOS branch, not the current Frozen
Full-MVR detector. Repeating their score unions under a different name is not
justified.

## Representative examples

The gallery contains two examples each of both-model detections, YOLO-only,
Frozen-only, both-miss and inaccurate-box cases. Green is GT, red is the best
saved YOLO candidate and cyan the best saved Frozen-MVR candidate. Displayed
candidates are diagnostic and are not necessarily operating-point TPs.

- HTML: `outputs/error_analysis/forestpersons_heavy_occlusion_holdout1200_20261105_v3/gallery/index.html`
- Contact sheet: `outputs/error_analysis/forestpersons_heavy_occlusion_holdout1200_20261105_v3/gallery/contact_sheet.jpg`

## One next hypothesis and decision

**GO for a separately approved, bounded targeted complementary-candidate
verification pilot; NO-GO for another raw union, WBF, threshold sweep or broad
architecture experiment.**

The proposed pilot would keep YOLO unchanged and consider only Frozen-MVR
candidates in YOLO-missed regions. A lightweight verifier would be fitted on
train5000-derived proposals and calibration200 only, using inference-available
evidence such as both detector scores, cross-model overlap/area agreement,
raw MVR class/centerness and pooled local Frozen-MVR features. It would not
alter boxes, checkpoints or YOLO detections. This differs from previous
hand-coded score/gating fusion by learning whether a complementary candidate
is person-like rather than merely combining incompatible scores.

Predeclared GO criteria should be: FP/image <=0.425; at least ten net
visibility-20/40 recoveries on a predeclared evaluation split; overall recall
gain >=0.005; no AP or AR@100 loss greater than 0.01; and no loss of more than
three YOLO low-visibility TPs. Holdout1200 is already examined and must not be
used for verifier selection. If no untouched scene-grouped evaluation can be
formed from preserved images, the pilot may remain exploratory but must not be
claimed as independent confirmation.

## Artifacts

- Script: `scripts/analyze_forestpersons_heavy_occlusion_overlap.py`
- Tests: `tests/test_forestpersons_heavy_occlusion_overlap.py`
- Machine-readable summary, per-GT table and gallery:
  `outputs/error_analysis/forestpersons_heavy_occlusion_holdout1200_20261105_v3/`
