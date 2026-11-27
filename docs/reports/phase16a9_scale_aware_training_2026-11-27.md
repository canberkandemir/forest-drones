# Phase 16A.9 — Scale-Aware Training and Small-Person Detection

## Scope and prior evidence

This bounded single-seed study preserved Frozen DINOv3 ViT-S/16 + Full-MVR +
FCOS and tested genuinely new **training-time** scale interventions. It did not
repeat inference-time multi-scale TTA, tiled/SAHI inference, interpolated
stride-8/FPN experiments, Phase 16A.8 visibility sampling, or earlier
ForestPersons object-aware occlusion. POP was selected as the primary target
because ForestPersons RGB val600 contains only one COCO-small GT under its
historical area definition.

The historical size bins use maximum original GT side: `<32`, `32–64`, and
`>=64` pixels. For POP train100 the 333 people split 52/186/95; medians are
39×43 px, area 1,591 px², normalized area 0.001214, and approximately
25.6×28.2 px after the canonical short-side-672 preprocessing. POP
calibration200 has 79/371/203, development200 31/332/179, and test900
200/1,499/141 tiny/small/large GT. POP has no compatible visibility labels,
so R20/R40 are unavailable rather than zero.

## Design and implementation

Arm A reused the exact Phase 16A.5.1 mixed replay control. B applied a
deterministic target-only schedule of patch-compatible short sides
512/672/832 (0.75/1.00/1.25), while source replay stayed at 672. C applied a
deterministic target-only crop around `<32` px GT, using an 8× context extent,
minimum crop side 256, all intersecting annotations, clipping, and rejection
when any intersecting person retained less than 50% of its box. Source replay
was unchanged. Every epoch retained all 100 target and all 100 source images;
there was no replacement sampling or diversity reduction.

All arms use the same source initialization SHA `62f8b89a…e6650`, 2 epochs,
50 AdamW optimizer steps, 200 target and 200 source exposures, learning rate
0.0003, seed 20261126 and 923,622 trainable head parameters. B exposed target
images 74/67/59 times at 512/672/832. C applied 66 crops and retained 134 full
target images. Feature extraction ran online through the frozen backbone; no
new persistent feature cache was created.

Both two-step MPS smoke tests had finite nonzero gradients and zero trainable
backbone parameters. B/C training took 127.3/117.0 seconds and peaked at
2.28/1.82 GiB MPS driver memory. Scale transforms and crop geometry are
configurable and baseline defaults remain unchanged.

## POP target benchmark

F13/F14 calibration200 alone selected thresholds; F15/F16 development200 and
the historically exposed T1–T3 test900 did not tune models or thresholds.
Calibration FP/image was A/B/C 0.420/0.400/0.420. None transferred near the
0.425 target on test900.

| Arm | AP | AP50 | AP75 | AR@100 | Recall | FP/image | Tiny | 32–64 | >=64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A mixed control | 0.1193 | 0.3667 | 0.0374 | 0.2807 | 0.4495 | 1.2211 | 0.0350 | 0.4656 | 0.8652 |
| B multi-scale | 0.1137 | 0.3505 | 0.0335 | 0.2752 | 0.4293 | 1.1656 | 0.0350 | 0.4403 | 0.8723 |
| C object crop | 0.0972 | 0.3079 | 0.0317 | 0.2551 | 0.3810 | 1.1489 | 0.0250 | 0.3863 | 0.8298 |

B recovered 14 and lost 51 A detections; C recovered 7 and lost 133. B did not
change tiny recall, while C reduced it. Saved post-NMS/top-300 IoU50 coverage
was 0.7310/0.7228/0.6832 and IoU75 coverage 0.1440/0.1359/0.1293 for A/B/C.
Tiny IoU75 coverage was 0.020/0.015/0.000. Thus the regressions precede the
operating threshold and are not explained solely by FP calibration. B slightly
improved large recall but degraded AP, AP75, overall/small recall and candidate
coverage. C degraded every POP size group.

Raw dense-head/pre-NMS candidates were not saved, so raw proposal coverage and
direct NMS loss cannot be reconstructed. AP by size is not implemented in the
canonical evaluator; size-specific recall and candidate coverage are reported
with exact denominators instead.

## ForestPersonsIR source retention

Sequence056 calibration100 independently selected B/C thresholds 0.61/0.58 at
0.420/0.410 FP/image. The historically examined sequence-disjoint test1376 was
then evaluated unchanged.

| Arm | AP | AP75 | AR@100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| A mixed control | 0.3710 | 0.3141 | 0.4797 | 0.8681 | 0.9262 | 0.9323 | 0.5342 |
| B multi-scale | 0.3678 | 0.3049 | 0.4785 | 0.8605 | 0.9262 | 0.9255 | 0.5814 |
| C object crop | 0.3763 | 0.3048 | 0.4818 | 0.8802 | 0.9295 | 0.9306 | 0.5283 |

B mildly worsened source retention and FP control. C improved AP, AR and
recall slightly, but AP75 fell and the evaluation FP budget remained exceeded.
Neither target-only transformation improved POP small-person detection, so the
source changes do not establish a useful scale-aware target gain.

## Interpretation and limits

The measured result is negative for both initial scale-aware strategies. The
bounded multi-scale schedule did not recover tiny people in original full
images. The crop policy increased small-person training scale without adding
new image information and likely changed context/target statistics; this is a
hypothesis, while the broad candidate-coverage and recall losses are measured.
No causal claim is made from one seed.

D size-aware sampling, E scale-weighted positive classification, F combined
training, multiple seeds, LoRA, YOLO, RGB and thermal extensions remain
unexecuted—not failed. They were not launched after B/C failed to produce a
small-person signal. Test900 and source test1376 are historically exposed, and
no fresh independent dataset was available. The POP FP-budget transfer failure
also remains unresolved.

## Tracking and artifacts

Online W&B group `phase16a9_scale_aware_training` runs: smoke B/C
`5l4yfw2l`/`ytddxr5h`; training `neikczvo`/`0xeaxwgb`; POP evaluation
`76w5qtoa`/`1w0hw8hh`; source calibration `3oz2mvc4`/`gzq4gi7g`; source test
`7uk6se0d`/`m81yxih4`; size analysis `2xyf2e95`. No images, datasets,
predictions, checkpoints, media or W&B artifacts were uploaded.

Local checkpoints and raw metrics remain under
`outputs/phase16a9_scale_aware_training_20261127`; Git tracks only code,
configuration, tests and summarized benchmark/report artifacts.

Focused scale/domain tests passed 15/15. The maintained `tests/` suite passed
576 tests with 3 skips. Python compilation, JSON/CSV parsing, registry-column
consistency, secret scanning and whitespace checks passed. Unscoped repository-
root pytest collection remains blocked by vendored DEIMv2's optional
`tensorboard` dependency and two legacy top-level scripts requiring
`ultralytics`; neither path is part of the maintained suite or this change.
