# ForestPersons VCPC-LoRA bounded pilot

Status: **COMPLETED — NO-GO**.

## Feasibility gate

The experiment uses the existing train5000 manifest, pretrained DINOv3
ViT-S/16, rank-4 q/v LoRA, Full-MVR layers 3/6/9/12, and the unchanged shared
FCOS head. The historical standard-LoRA two-epoch checkpoint is the matched
control. VCPC is training-only; inference architecture, scores, boxes, NMS, and
candidate limits are unchanged.

| Visibility | Lying | Sitting | Standing |
|---:|---:|---:|---:|
| 20 | 326 | 856 | 241 |
| 40 | 327 | 866 | 247 |
| 70 | 398 | 909 | 288 |
| 100 | 636 | 1,003 | 318 |

Fixed prototypes use 64 deterministic visibility-100 references per pose from
train5000. Each reference is a normalized, center-weighted mean of frozen
DINOv3 final-layer tokens whose centers lie inside the person box. This reduces
but cannot eliminate rectangular-box background contamination.

Low-visibility boxes define MIL bags rather than labeling every interior token
as foreground. Negatives are patch centers outside every annotated box expanded
by 32 resized pixels. Unannotated people remain a residual contamination risk.
The predeclared loss uses temperature 0.10, margin 0.10, at most 64 hard
background tokens per bag, and weight 0.05. No validation-driven sweep is used.

Focused tests: **9 passed**. They cover patch mapping, tiny-box fallback, safe
negative exclusion, pose/visibility filtering, finite loss, gradients, and
existing matched-LoRA utilities.

The real two-optimizer-step MPS smoke processed eight images and nine usable
bags. Mean VCPC loss was 0.10937 (weighted contribution 0.00547), all gradients
were finite, q/v LoRA gradients were nonzero, no clipping occurred, runtime was
12.39 s, and peak MPS driver allocation was 5.56 GiB. A contrastive-only
backward pass produced 24 nonzero LoRA gradient tensors with L2 norm 0.05865.

## Matched protocol

- Control: existing standard q/v LoRA + Full-MVR + FCOS, two epochs, seed
  20261012.
- Candidate: identical initialization, sample order, optimizer, train5000
  exposure, and losses, plus VCPC weight 0.05.
- Threshold selection: calibration200 only, maximizing recall while requiring
  FP/image <= 0.425.
- Locked development evaluation: val600; holdout1200 is not used.
- Metrics: AP/AP50/AP75, AR@100, recall, R20/R40, FP/image, paired GT changes,
  pre/post-NMS IoU>=0.75 coverage, score-IoU correlation, runtime, and memory.

## Results

Training matched exactly: manifest, initial Full-MVR head, optimizer settings,
2,500 steps, and both epoch sample-order hashes were identical. The candidate
used 2,863 contrastive bags per epoch. Detection loss changed from 0.62214 to
0.61591, while VCPC changed from 0.06459 to 0.06405. Weighted VCPC contribution
was 0.00323/0.00320. No gradients were clipped. Total candidate training time
was 12,782.1 s (3.55 h); peak MPS driver allocation was 12,769,525,760 bytes
(11.89 GiB).

Calibration200 selected threshold 0.57 independently for both arms. Calibration
FP/image was 0.405 for control and 0.410 for VCPC, satisfying the selection
budget. Applied unchanged to val600, both overshot the target: 0.4800 and
0.4733 FP/image respectively.

| Model | AP | AP50 | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard LoRA | 0.3652 | 0.8144 | 0.2722 | 0.4873 | 0.8718 | 0.6954 | 0.8471 | 0.4800 |
| VCPC-LoRA | 0.3623 | 0.8106 | 0.2635 | 0.4854 | 0.8705 | 0.7069 | 0.8471 | 0.4733 |

VCPC recovered four val600 GT and lost five at IoU 0.50. It increased R20 by
0.0115, but reduced AP by 0.0029, AP75 by 0.0087, AR@100 by 0.0019, and overall
recall by 0.0013. Pre-NMS IoU>=0.75 GT coverage changed 540 to 539; post-NMS
coverage fell 340 to 331. Pre-NMS score-IoU Spearman changed 0.4357 to 0.4380,
and post-NMS correlation 0.2088 to 0.2099. This is not evidence of better
localization or ranking. End-to-end online inference remained effectively
unchanged at 0.4621 versus 0.4629 s/image and 2.26 GiB peak MPS.

## Decision

**NO-GO.** The small val600 R20 gain is not accompanied by AP/AP75, AR, overall
recall, accurate-box coverage, or FP-budget success. No additional seeds,
weights, or longer training are justified by this bounded result. The result is
development evidence on val600, not an independent final-test conclusion.

Artifacts:

- `outputs/dinov3_mvr/vcpc_lora/prototypes_train5000_seed20261012_v1/`
- `outputs/dinov3_mvr/vcpc_lora/smoke_e2steps_seed20261012_v1/`
- `outputs/dinov3_mvr/vcpc_lora/train5000_vcpc_r4_qv_mvr_e2_seed20261012/`
- `outputs/dinov3_mvr/vcpc_lora/evaluation/calibration200_val600_locked/`
