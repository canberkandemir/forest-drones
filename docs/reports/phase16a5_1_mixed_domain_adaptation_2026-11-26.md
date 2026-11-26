# Phase 16A.5.1 — Mixed Source–Target Domain Adaptation

## Experiment

This bounded experiment tested whether ForestPersonsIR replay prevents the
catastrophic forgetting measured after POP-only head adaptation. It preserved
the frozen DINOv3 ViT-S/16, Full-MVR, FCOS head design, losses, source
initialization, learning rate and seed from Phase 16A.5.

The deterministic replay set contains 100 eligible ForestPersonsIR training
images across all 12 train1000 sequences. Its 212 people cover visibility
20/40/70/100 counts 39/118/25/30 and lying/standing counts 52/160. Protected
source sequences 052/055/056/073/076/077/084 and all POP calibration,
development and test scenes are absent. No protected error was used for replay
selection.

The only new full arm was 1:1 source:target replay. Each of two epochs saw the
same POP train100 and replay100 once: 200 target and 200 source exposures total.
Gradient accumulation increased from 4 to 8 so both target-only and mixed arms
used exactly 50 optimizer steps. Thus target exposure and optimizer steps are
matched, while mixed training processes twice the total images and has a larger
effective accumulated batch. Source-only, 1:2, 2:1, regularized and LoRA arms
were not executed.

The smoke test passed two MPS optimizer steps with finite/nonzero gradients and
zero trainable backbone parameters. Full training took 115.80 seconds, peaked
at 1.677 GiB MPS memory, and trained 923,622 parameters. The final checkpoint
SHA-256 is `0dd192ab…db5a94`.

## POP target results

Thresholds were selected only on F13/F14 calibration200. F15/F16 development200
and historically exposed T1–T3 test900 did not affect model or threshold
selection.

| Test900 model | AP | AP50 | AP75 | AR@100 | Recall | Precision | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot, t=0.61 | 0.0122 | 0.0208 | 0.0117 | 0.0339 | 0.0538 | 0.0856 | 1.1756 |
| Target-only train100, t=0.55 | 0.1145 | 0.3717 | 0.0338 | 0.2774 | 0.4299 | 0.4339 | 1.1467 |
| Mixed 1:1, target t=0.52 | **0.1193** | 0.3667 | **0.0374** | **0.2807** | **0.4495** | 0.4294 | 1.2211 |
| Mixed 1:1, source/shared t=0.61 | 0.1193 | 0.3667 | 0.0374 | 0.2807 | 0.2685 | 0.5393 | **0.4689** |

Relative to target-only, mixed replay changed AP +0.0048, AP75 +0.0036,
AR@100 +0.0032 and target-threshold recall +0.0196, but FP/image worsened by
+0.0744. At t=0.61 it reduced FP/image from target-only's 0.5900 to 0.4689,
while recall fell from 0.3125 to 0.2685. Neither test operating point met 0.425.

Saved post-NMS IoU≥0.50/0.75 coverage was 0.7310/0.1440, versus
0.7418/0.1435 for target-only. The gain is therefore not a new broad candidate
coverage gain. At the target threshold, 978/1,099 FP were background
(maximum GT IoU<0.10), 121 were mislocalized, and no competing IoU≥0.50
duplicate survived one-to-one matching.

| POP size group | GT | Mixed recall | IoU≥0.50 coverage | IoU≥0.75 coverage |
|---|---:|---:|---:|---:|
| <32 px | 200 | 0.0350 | 0.2500 | 0.0200 |
| 32–64 px | 1,499 | 0.4656 | 0.7718 | 0.1368 |
| ≥64 px | 141 | 0.8652 | 0.9787 | 0.3972 |

Tiny-person recall did not improve over target-only (both 0.035). POP has no
compatible visibility labels, so R20/R40 are unavailable.

## Source retention

ForestPersonsIR calibration100 independently selected t=0.61 at recall 0.9215
and FP/image 0.39. The historically exposed sequence-disjoint test1376 was
then evaluated once at this fixed threshold.

| Test1376 model | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original source | 0.3678 | 0.2813 | 0.4798 | 0.8694 | 0.9463 | 0.9323 | 0.4397 |
| Target-only train100 | 0.2637 | 0.1784 | 0.3814 | 0.7508 | 0.7416 | 0.9019 | 1.0378 |
| Mixed 1:1 | **0.3710** | **0.3141** | 0.4797 | 0.8681 | 0.9262 | 0.9323 | 0.5342 |

Replay recovered +0.1073 AP, +0.1357 AP75, +0.1173 recall and +0.1846 R20
relative to target-only, while reducing FP/image by 0.5036. Relative to the
original source model, AP was +0.0032, AP75 +0.0328, recall -0.0013, R20
-0.0201, R40 unchanged, and FP/image +0.0945. Catastrophic accuracy forgetting
was therefore almost eliminated, but source false-positive control was not
fully retained. Sequence076 remained the hardest source condition at recall
0.7123 and 1.0509 FP/image.

## Shared threshold and trade-off

A shared threshold was selected using only both calibration sets: maximize mean
source/target recall subject to FP/image≤0.425 in each. It selected 0.61, with
source/target calibration FP/image 0.390/0.125. On protected evaluations this
transferred to 0.534/0.469, so no shared threshold met the evaluation budget.

Mixed replay is Pareto-superior to target-only for source retention and gives a
small target AP/AP75 gain, but it does not dominate target-only target recall
at comparable FP and does not solve calibration transfer. The bounded evidence
supports replay as an anti-forgetting mechanism, not as a deployment-ready
cross-domain detector.

## W&B and limitations

Accepted online W&B runs in group `phase16a5_1_mixed_domain_adaptation` are
smoke `0vdzsfv4`, training `8tfxw0qo`, POP evaluation `ifsabst2`, source
calibration `vzswluwe`, and source retention `4fd7jffu`. No media, datasets,
predictions or checkpoints were uploaded.

This is a single-seed exploratory comparison. Both protected evaluations have
been examined historically. Raw pre-NMS target candidates were unavailable,
and the effective accumulated batch differs from target-only. Other ratios and
regularization remain unexecuted rather than negative results.

Focused mixed-domain validation passed 24 tests. The maintained suite passed
557 tests with 3 skips. Python compilation, JSON/CSV parsing, registry column
consistency, secret scanning and whitespace checks passed.
