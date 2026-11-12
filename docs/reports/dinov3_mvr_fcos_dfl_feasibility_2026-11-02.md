# DFL feasibility for Frozen DINOv3 Full-MVR FCOS

Date: 2026-11-02
Status: **COMPLETED FEASIBILITY AUDIT — pilot subsequently completed NO-GO**

> Follow-up: the matched two-epoch pilot was executed on 2026-11-02. DFL
> reduced AP75 from 0.2724 to 0.2269 and post-NMS IoU>=0.75 coverage from
> 45.53% to 42.06%, while its calibration-locked point reached 0.505 FP/image.
> See `docs/reports/dinov3_mvr_fcos_dfl_pilot_2026-11-02.md`.

## Verdict

Distribution Focal Loss (DFL) is technically feasible in the existing shared
Frozen Full-MVR FCOS head, but a fixed 16-bin `0..15` range is not recommended.
It would clip a small but systematic subset of current train5000 targets,
especially visibility-40 people. Use 33 support points (`reg_max=32`, values
`0..32` stride units) for a bounded pilot. This covers every measured target
without changing stride, MVR, classification, centerness or assignment.

**Recommendation: GO for one matched two-epoch implementation pilot, not for
full training.** DFL has not been tested in canonical MVR-FCOS. The previous
DFL experiment was a separate YOLO-style head with task-aligned assignment,
separate towers, IoU loss and class-only scoring; its poor result does not
isolate DFL in FCOS.

## Current canonical regression path

The shared `DINOv3MVRFCOSHead` passes the Full-MVR readout into the historical
`DINOv3FCOSHead`. The shared tower produces:

- one classification logit per stride-16 cell;
- four unconstrained box values converted by `softplus` to L/T/R/B distances;
- one centerness logit.

Targets are resized-image L/T/R/B distances from stride-16 cell centers,
divided by 16. Assignment uses inside-box plus a 1.5-stride center region,
smallest-area ownership for overlaps and nearest-center fallback. The box loss
is mean `SmoothL1(log1p(pred), log1p(target), beta=0.25)` over all positive
L/T/R/B scalars, weighted by 2. It is not centerness weighted. Decoding
multiplies `softplus(raw)` by stride, clips to the resized image, performs
score filtering/top-300/NMS, then uses independent x/y scales to map boxes to
the original image.

No coordinate, decode or target bug was found in the prior regression and
localization audits.

## Prior DFL work: not the same experiment

The registry contains a completed DINOv3 LoRA **YOLO-style** DFL/IoU head. It
used `reg_max=32`, task-aligned assignment, separate towers, an additional IoU
loss, no centerness and class-only inference ranking. Its train400 pilot reached
AP75 0.0171. Diagnostics found no DFL encoding, scaling or clipping bug; ranking
and NMS removed many well-localized boxes. Because architecture, assignment,
loss and scoring all differed, that result cannot answer whether replacing only
the canonical FCOS distance loss with DFL helps MVR-FCOS.

No canonical single-scale or Full-MVR FCOS checkpoint has used distributional
box outputs or DFL.

## Train5000 target-distance analysis

The analysis reproduced the active short-side-672 resize, stride-16 grid,
center sampling, smallest-area overwrite and fallback rules over all 5,000
manifest images and 6,415 GT annotations. It produced the expected 50,525 final
positive cells (202,100 side-distance targets), 121 ownership overwrites and
seven center fallbacks.

Distances below are in stride units; multiply by 16 for resized pixels.

| Visibility | GT | Positive cells | Median side | P95 | P99 | Maximum | Scalar sides >15 | Cells with any side >15 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1,423 | 10,077 | 2.217 | 6.122 | 9.889 | 22.500 | 60/40,308 (0.15%) | 30 (0.30%) |
| 40 | 1,440 | 11,213 | 2.528 | 8.008 | 16.234 | 30.461 | 573/44,852 (1.28%) | 222 (1.98%) |
| 70 | 1,595 | 13,069 | 2.844 | 7.969 | 12.516 | 21.438 | 249/52,276 (0.48%) | 132 (1.01%) |
| 100 | 1,957 | 16,166 | 2.856 | 7.367 | 10.656 | 17.727 | 51/64,664 (0.08%) | 39 (0.24%) |
| **All** | **6,415** | **50,525** | **2.648** | **7.433** | **12.233** | **30.461** | **933/202,100 (0.46%)** | **423 (0.84%)** |

For a convention with 16 support points indexed `0..15`, 423 positive cells
would have at least one clipped side. Even support through 16 would still affect
311 cells (0.62%). No target exceeded 32.

Median resized GT width/height was 3.28/4.16 stride cells at visibility 20 and
3.98/4.98 at visibility 40. DFL can represent sub-bin expectations through
interpolation, but it does not create finer spatial features or new cell
centers. A normalized 16-bin range stretched over `0..32` would avoid clipping
at the cost of 2.13-stride (34-pixel) support spacing, poorly matched to these
small boxes. Log-spaced/nonuniform bins would require a custom interpolation
rule and would no longer be the smallest controlled DFL test.

Therefore `0..32` at one-stride spacing is the defensible minimal choice.

## Minimal implementation design

The historical path must remain byte-for-byte unchanged by default.

1. Add an optional FCOS regression mode, default `smooth_l1_log`.
2. In `dfl` mode, replace only the four-channel box predictor with
   `4 * (reg_max + 1)` logits; use `reg_max=32`.
3. Reshape output to `[H,W,4,33]`. Decode each side as the softmax expectation
   over fixed support `0..32`, then use the existing FCOS decoder, clipping,
   top-300 and NMS unchanged.
4. Build the standard two-bin DFL target using floor/ceil interpolation. Clamp
   only to `[0, 32-epsilon]` and log the clipped-target count; the audit predicts
   zero clipping.
5. Use pure positive-location DFL as the box objective. Do not add GIoU/CIoU or
   change centerness: those effects have already been tested and would confound
   the distributional ablation.
6. Retain classification supervision, geometric centerness, all-cell ownership,
   Full-MVR readout and every post-processing setting.

This adds 20,608 parameters: the box predictor grows from `4*161=644` to
`132*161=21,252`. The complete head grows from 923,622 to approximately
944,230 trainable parameters (+2.23%). A typical 42x75 grid adds about 1.54 MiB
of forward box logits before autograd storage.

### Fair initialization constraint

The trained four-channel box predictor cannot strict-load into a 132-channel
distribution predictor. Silently retaining the trained Smooth L1 predictor only
in the control would bias a short continuation.

For the pilot, copy the same trained Full-MVR readout, projection/shared tower,
classification and centerness tensors into both arms, but deterministically
reinitialize the regression output predictor in **both** arms. Initialize from
the same seed and standard fan-in rule. This makes the comparison a matched
regression-parameterization ablation, although neither arm is the historical
best checkpoint at step zero. Report the historical checkpoint separately.

Set the DFL box coefficient once from a fixed training-only batch so its initial
box-predictor gradient norm matches the control's existing box weight 2.0. Save
that coefficient and never tune it on calibration or validation data.

## Bounded matched pilot

| Setting | Smooth L1 control | DFL arm |
|---|---|---|
| Initialization | Same 20-epoch Frozen Full-MVR checkpoint; regression predictor reset | Same checkpoint; distribution predictor reset |
| Data | train5000 cached features | Identical |
| Epochs | 2 | 2 |
| Seed/order | 20261012 | Identical |
| Optimizer | AdamW, LR 3e-4, weight decay 1e-4 | Identical |
| Architecture | Shared Full-MVR FCOS | Same except 132-channel box output |
| Assignment/scoring | Existing all-cell/geometric centerness | Identical |
| Box loss | Historical Smooth L1 log-distance, weight 2 | Pure DFL, training-only gradient-scale matched |

Select confidence thresholds on calibration200 only, with a conservative target
that transfers below 0.425 FP/image. Evaluate both locked arms on identical
val600 images. Do not inspect holdout1200 or scene216 during development.

Report AP, AP50, AP75, AR@100, recall, R20/R40/R70/R100, actual FP/image,
raw/top-300/post-NMS IoU>=0.50/0.75 coverage, center and width/height errors,
score-IoU correlation, clipping counts, predicted distribution entropy, latency,
peak memory and training time. Ranking gains and box-IoU gains must be separated.

### Predeclared GO criteria

Proceed beyond the bounded pilot only if DFL achieves all of:

- AP75 improvement >=0.015;
- post-NMS IoU>=0.75 coverage improvement >=2 percentage points;
- AR@100 not worse by more than 0.003;
- AP, recall, R20 and R40 not worse by more than 0.01;
- actual FP/image <=0.425 at the calibration-locked threshold; and
- zero unexpected target clipping or numerical instability.

Otherwise the result is **NO-GO** and DFL should not be scaled or combined with
another localization change.

## Cost estimate

Cached frozen features eliminate backbone execution. The existing matched
two-epoch Smooth L1 continuation required about 823 seconds and 1.10 GiB peak
MPS memory. Estimated DFL overhead is 5-15%, giving approximately 14-17 minutes
for the DFL arm and 28-32 minutes for both arms, plus lightweight calibration
and evaluation. Expected peak MPS memory is below 1.3 GiB. New checkpoints and
metrics should remain well below 1 GiB; existing caches are reused.

These are estimates, not executed measurements.

## Final recommendation

**GO for implementation of the isolated two-epoch `reg_max=32` DFL pilot.**
Do not implement a 16-bin clipped or stretched-range variant, do not add an IoU
loss, and do not start full/LoRA training. DFL is a plausible but bounded test:
it may improve distance uncertainty and gradients, but it cannot by itself fix
stride-16 feature resolution, visibility ambiguity or score/NMS losses.
