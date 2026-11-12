# Frozen Full-MVR FCOS: short-side 672 versus 1008 train400 pilot

Date: 2026-10-30
Status: **COMPLETED — NO-GO for scaling**

## Protocol

The original shared Frozen DINOv3 ViT-S/16 Full-MVR FCOS head was trained for
two epochs on the existing 400-image manifest at short-side 672 and 1008.
Both arms used the same source checkpoint, seed 20261012, AdamW settings,
Smooth L1 log-distance regression, all-cell assignment, geometric centerness,
and 400 images. Only input resolution and its feature caches differed.
Thresholds were selected from calibration200 and evaluated on the same val600
manifest. These are pilot results, not a full-dataset benchmark.

Source checkpoint: `outputs/dinov3_mvr/train5000_mvr_fcos_e20_20261021_213321/dinov3_head.pt`

## Results

| Metric | short 672 | short 1008 | Change (1008 - 672) |
|---|---:|---:|---:|
| AP | 0.3631 | 0.2761 | -0.0870 |
| AP50 | 0.8094 | 0.7182 | -0.0912 |
| AP75 | 0.2656 | 0.1346 | -0.1311 |
| AR@100 | 0.4834 | 0.4308 | -0.0526 |
| raw IoU>=0.50 coverage | 733/749 | 734/749 | +1 |
| raw IoU>=0.75 coverage | 534/749 | 503/749 | -31 |
| post-NMS IoU>=0.50 coverage | 703/749 | 695/749 | -8 |
| post-NMS IoU>=0.75 coverage | 334/749 | 240/749 | -94 |

At the highest calibration-selected operating point that stayed below the
0.425 FP/image ceiling on val600 (the 0.35 budget row), 672 achieved recall
0.8358, R20 0.6207, R40 0.8235 and FP/image 0.3783. The 1008 arm achieved
recall 0.7103, R20 0.4655, R40 0.6824 and FP/image 0.3283.

The nominal calibration 0.425 rows slightly exceeded the ceiling: 0.4417
FP/image at 672 and 0.4350 at 1008. They are budget-overshooting diagnostics.
At those rows, recall/R20 were 0.8491/0.6552 for 672 and 0.7450/0.5402 for
1008.

| Resolution | R20 | R40 | R70 | R100 |
|---|---:|---:|---:|---:|
| 672 | 0.6207 | 0.8235 | 0.9067 | 0.9575 |
| 1008 | 0.4655 | 0.6824 | 0.7979 | 0.8538 |

Post-NMS best-candidate scale diagnostics were similar rather than improved:
median absolute log width/height error was 0.121/0.099 at 672 versus
0.119/0.124 at 1008; median predicted/GT area ratio was 0.897 versus 0.925.

## Cost and stability

Both runs were finite and saved checkpoints. Training runtime was 75.6 s at
672 and 125.0 s at 1008. Peak recorded MPS driver memory was approximately
1.10 GiB for both cached-feature head-training runs. New 1008 final and MVR
feature extraction for train/calibration/val took approximately 95 minutes in
total. Cached-feature evaluation head latency was 0.0162 s/image at 672 and
0.0244 s/image at 1008; this excludes backbone extraction.

## Decision

**NO-GO.** Short-side 1008 did not improve AP75, AR@100, raw or post-NMS
IoU>=0.75 coverage, recall, or R20/R40 under the matched two-epoch train400
budget. Do not scale this arm to train5000 without a new hypothesis. The
existing short-side 672 Full-MVR FCOS remains the reference.

Artifacts:

- 672: `outputs/dinov3_mvr/resolution1008_pilot/train400_672_seed20261012_e2/` and `evaluation_672_calibration200_val600_20261030_rerun1/`
- 1008: `outputs/dinov3_mvr/resolution1008_pilot/train400_1008_seed20261012_e2/` and `evaluation_1008_calibration200_val600_20261030/`
