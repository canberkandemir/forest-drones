# DINOv3 visibility-conditioned patch-contrastive recommendation

**Date:** 2026-11-05
**Status:** **FEASIBILITY / RECOMMENDATION — not implemented or trained**

## Evidence and exclusions

The strongest Frozen Full-MVR FCOS reference has holdout1200 AP/AP75/recall
0.3628/0.2741/0.8371, R20/R40 0.6305/0.7758 and 0.375 FP/image. Existing
diagnostics show that localization is the main quality gap: on val600, 704/749
GT have a saved candidate at IoU 0.50 but only 323/749 at IoU 0.75; median
absolute log width/height errors are 0.1287/0.0976, and score-IoU Spearman is
about 0.21. Visibility-20/40 account for 37/45 strict localization failures.

The remaining candidate directions were screened against completed work:

- Native intermediate-layer readout was already tested. It added only +0.0060
  AP75; Full-MVR's multi-resolution context supplied the useful gain.
- FPN, stride-8/high-resolution, DFL, GIoU/CIoU, central-cell assignment,
  decoupled/TOOD heads, RoI refinement, global scale correction and ranking
  variants failed their acceptance criteria.
- Visibility sampling and hard mining changed exposure but did not improve
  locked low-visibility performance. Vegetation augmentation was unstable
  across three seeds and reduced R40/R100.
- ForestPersons multi-view correspondences are not sufficiently reliable for a
  new person-level aggregation experiment.
- True part/visible-region supervision is unavailable. All 145,816 official
  train annotations contain a bounding box, pose and visibility metadata, but
  **zero contain segmentation masks or keypoints**. A method using inferred
  parts must therefore be described as weak box supervision, not part GT.

## Recommended mechanism

Test **Visibility-Conditioned Patch-Contrastive LoRA (VCPC-LoRA)** as one
bounded standalone-DINOv3 experiment.

Use the existing rank-4 q/v LoRA Full-MVR FCOS continuation, but add one
training-only patch objective:

1. Build three frozen DINOv3 person prototypes from train5000 visibility-100
   boxes, grouped by the existing standing/sitting/lying pose labels.
2. For every train GT, treat layer-12 patch tokens whose centers fall inside
   its box as a positive multiple-instance bag. Treat tokens in a conservative
   annulus outside all annotated boxes as background negatives.
3. Use a log-sum-exp/MIL contrastive objective so at least one token in each
   occluded box is pulled toward the corresponding pose prototype and away
   from nearby background. Do not interpret visibility percentage as an exact
   visible-pixel fraction and do not label every box-interior patch foreground.
4. Jointly optimize the unchanged FCOS losses. The auxiliary projection MLP is
   discarded after training; deployable inference remains DINOv3 q/v LoRA ->
   Full-MVR -> unchanged shared FCOS.

This directly targets the measured failure mechanism: low-visibility boxes
contain many vegetation tokens, while the detector currently receives only
box-level FCOS supervision. The inside-versus-annulus contrast sharpens the
spatial representation available to both classification and LTRB regression.
It differs from prior work because it adds no synthetic occlusion, sampling
weight, score reranker, box correction, new detector head or extra inference
branch. Existing LoRA used detection losses only and did not explicitly align
visible person patches across visibility levels.

## Bounded experiment

| Item | Predeclared setting |
|---|---|
| Control | Existing matched rank-4 q/v LoRA Full-MVR continuation |
| Candidate | Same initialization/order/optimizer plus VCPC auxiliary loss |
| Data | unchanged train5000; no YOLO signal or external data |
| Backbone | original DINOv3 frozen except q/v LoRA; layers 3/6/9/12 |
| Detector | unchanged Full-MVR, Smooth-L1 shared FCOS, all-cell assignment |
| Budget | one seed, two online epochs; maximum 2,500 optimizer steps |
| Calibration | calibration200 only; select operating threshold at <=0.425 FP/image |
| Development | val600; report scene-folder grouped uncertainty |
| Robustness | scene216 only after a development GO; disclose its two-scene limitation |
| Held-out use | do not select losses, prototypes or thresholds on holdout1200 |

The historical standard-LoRA two-epoch checkpoint can serve as control only if
the candidate exactly reproduces its seed 20261012, image order, initialization
and FCOS schedule. Before full training, a 20-image overfit/sanity run must show
finite gradients, non-collapsed person/background similarities and unchanged
FCOS decoding. This is a correctness gate, not a tunable pilot.

Report AP/AP50/AP75, AR@100, recall, R20/R40/R70/R100, FP/image, IoU>=0.75
coverage, center and width/height errors, and score-IoU correlation. Also report
prototype/negative similarity separation by visibility to verify that the
auxiliary objective actually changes the intended representation.

### GO criteria

- AP >= +0.015 and AP75 >= +0.020 versus the matched LoRA control, or IoU>=.75
  coverage >= +2 percentage points;
- R20 >= +0.020, with R40 and overall recall not worse by more than 0.010;
- actual FP/image <=0.425;
- no AP50 or AR@100 regression greater than 0.010; and
- improvements are not confined to one scene folder.

Failure to separate positive bags from background, or a gain limited to score
calibration without IoU/recall improvement, is NO-GO.

## Cost and risks

The deleted train5000 feature caches cannot be reused because LoRA changes the
backbone. The existing two-epoch LoRA run measured 3.68 hours and 11.89 GiB
peak MPS allocation. The candidate is estimated at 4–5 hours plus 1–2 hours of
calibration/evaluation on the M4 16 GB; the auxiliary MLP should add negligible
inference cost because it is removed after training. These costs are estimates,
not measurements.

Main risks are weak-label contamination inside boxes, background annuli that
contain unannotated people, prototype bias toward visibility-100 appearances,
and improved classification without better box extent. Conservative annotation
margins, multi-person exclusion and per-scene diagnostics are mandatory.

## Recommendation

**Prepare VCPC-LoRA as the next bounded DINOv3 experiment.** It is the only
reviewed direction that adds explicit real-occlusion spatial supervision while
preserving the established detector at inference. Do not implement true
part-aware claims without masks/keypoints, and do not reopen completed head,
resolution, regression, assignment, ranking or multi-view experiments.
