# Phase 13: Few-Shot Learning and Label Efficiency

Requested deliverable date: 2026-11-19; experiment completed: 2026-11-20
Status: **COMPLETED bounded single-seed partial matrix**

## Research question and scope

This phase tests whether web-pretrained DINOv3 representations provide a
person-detection advantage over YOLO11s when labeled ForestPersons RGB images
are scarce. The architecture, train5000 pool, calibration200 and val600 remain
unchanged. No optimization, deployment, holdout1200 evaluation or protected
ForestBelongings data was used.

The full 15-cell, preferably multi-seed matrix was not computationally
reasonable on the M4 16 GB. The executed matrix was therefore predeclared as:

- Frozen Full-MVR FCOS at B100/B400/B1000/B3000/B5000;
- independently initialized q/v LoRA Full-MVR FCOS at B100;
- YOLO11s at B100 and B1000;
- one deterministic seed (`20261012`) and 20 fixed epochs per accepted row.

The LoRA B400/B1000/B3000/B5000 and YOLO B400/B3000/B5000 cells remain
unexecuted resource-limit cells, not zero or negative results. The historical
YOLO train5000 run used 50 epochs and is context only, not part of the primary
matched curve.

## Dataset integrity

The requested budgets are exact nested prefixes of the same deterministic
train5000 family. The new B3000 manifest is the first 3,000 entries of the
verified B5000 manifest. Authoritative annotations, rather than stale manifest
summary fields, produced these counts:

| Budget | Images | Persons | Visibility 20/40/70/100 | Pose lying/sitting/standing | Sequences | Manifest SHA-256 |
| ---: | ---: | ---: | --- | --- | ---: | --- |
| 100 | 100 | 142 | 30/31/35/46 | 35/80/27 | 89 | `f3d20edd...8a88` |
| 400 | 400 | 520 | 114/121/124/161 | 119/299/102 | 222 | `f559d1d0...4ea4` |
| 1,000 | 1,000 | 1,303 | 285/300/328/390 | 311/739/253 | 258 | `2dfdf695...995b` |
| 3,000 | 3,000 | 3,875 | 853/875/970/1,177 | 971/2,195/709 | 258 | `2ded6bd8...5dc` |
| 5,000 | 5,000 | 6,431 | 1,422/1,448/1,593/1,968 | 1,679/3,657/1,095 | 258 | `a0c37c22...e4af8` |

The train, calibration and evaluation manifests have zero filename overlap.
Calibration200 (`6de112fb...091e`) and val600 (`06a6d72d...5ed4`) are
image-disjoint but share scene folders, so scene-disjoint generalization is not
claimed. The established val600 has 600 images and 749 people.

## Matched protocol

All accepted arms use the same image identities at a given budget, seed and
fixed 20-epoch schedule. Frozen DINOv3 uses the canonical ViT-S/16 blocks
3/6/9/12, Full-MVR, shared FCOS, AdamW (`3e-4`) and cached features. LoRA uses
fresh rank-4 q/v adapters (`alpha=16`, dropout `0.05`), fresh canonical
Full-MVR/FCOS initialization, LoRA/head learning rates `1e-4`/`3e-4`, and no
larger-budget adapter reuse. Its initial FCOS and full-head hashes exactly
match the Frozen initialization (`5ef06d7a...a2d5` and
`346a513d...5ef6`). YOLO11s starts from the same official local pretrained
checkpoint (`85a76fe8...02d5`), uses 640-pixel input, batch 8, its native
optimizer recipe, no early stopping and the final epoch rather than `best.pt`.

Thresholds maximize calibration200 recall subject to FP/image <=0.425. The
selected threshold is then frozen for val600. AP/AR use the common canonical
evaluator; operating recall, visibility recall and FP/image use one-to-one
IoU=0.50 matching. Actual val600 FP/image is reported even when calibration
transfer overshoots the target.

This is a fixed-epoch label-efficiency curve, not a compute-matched curve:
larger budgets receive more optimizer steps. Architecture-specific input and
optimization policies remain documented and are not falsely described as
identical.

## Results

| Model | Images | AP | AP50 | AP75 | AR@100 | Precision | Recall | R20 | R40 | FP/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen MVR | 100 | 0.0844 | 0.3083 | 0.0151 | 0.2430 | 0.5042 | 0.3231 | 0.1264 | 0.2765 | **0.3967** |
| Frozen MVR | 400 | 0.1735 | 0.5280 | 0.0547 | 0.3387 | 0.6461 | 0.5461 | 0.2471 | 0.4471 | **0.3733** |
| Frozen MVR | 1,000 | 0.2673 | 0.7068 | 0.1290 | 0.4099 | 0.6805 | 0.7423 | 0.4943 | 0.6529 | 0.4350 |
| Frozen MVR | 3,000 | 0.3349 | 0.7663 | 0.2088 | **0.4800** | 0.6660 | **0.8438** | **0.6437** | **0.8118** | 0.5283 |
| Frozen MVR | 5,000 | **0.3353** | **0.7756** | **0.2169** | 0.4780 | 0.6797 | 0.8358 | 0.6207 | 0.7941 | 0.4917 |
| LoRA MVR | 100 | 0.1393 | 0.4815 | 0.0259 | 0.2967 | 0.5766 | 0.5127 | 0.3276 | 0.4000 | 0.4700 |
| YOLO11s | 100 | 0.2881 | 0.6156 | 0.2395 | 0.4793 | 0.6036 | 0.6222 | 0.3736 | 0.5059 | 0.5100 |
| YOLO11s | 1,000 | **0.4604** | **0.8457** | **0.4306** | **0.5785** | **0.6749** | **0.8785** | **0.7644** | **0.8588** | 0.5283 |

Bold FP values satisfy the target on val600. Every row satisfied the target on
calibration200. Frozen B1000/B3000/B5000, LoRA B100 and both YOLO rows then
exceeded 0.425 on val600. That is a calibration-transfer failure, not a reason
to retune on val600.

## Learning-curve interpretation

Frozen MVR improves strongly from B100 to B3000, then plateaus: B3000 to B5000
changes AP by only +0.0003 and AP75 by +0.0081, while recall, R20 and R40 fall
slightly. Additional labels are therefore not monotonically beneficial under
this fixed schedule and single seed.

At the directly matched B100 point, LoRA improves over Frozen by +0.0549 AP,
+0.0108 AP75, +0.1896 recall, +0.2011 R20 and +0.1235 R40. It does not surpass
YOLO11s: YOLO B100 is +0.1488 AP, +0.2136 AP75 and +0.1095 recall over LoRA.
YOLO B100 AP75 (0.2395) also exceeds Frozen B5000 AP75 (0.2169), while its
overall recall remains below Frozen B1000/B3000/B5000. YOLO B1000 is strongest
on all reported accuracy and visibility metrics in the executed primary
matrix.

The evidence therefore does **not** support the hypothesis that the current
Frozen or q/v-LoRA DINOv3 Full-MVR FCOS implementation is more label-efficient
than YOLO11s. It does show that LoRA adaptation is useful relative to a frozen
backbone at B100, but the one-point LoRA curve cannot establish its scaling
behavior.

No common-target label requirement is interpolated: the sparse, partial model
curves and non-monotonic Frozen tail do not support a defensible estimate.

The table above and versioned CSV are the required AP, AP75, recall, R20, R40,
FP/image and training-time learning curves. They intentionally contain gaps
rather than visually interpolating unexecuted model/budget cells.

## Heavy-occlusion counts

val600 contains 174/170/193/212 people at visibility 20/40/70/100. The
calibration-locked visibility-20/40 true-positive and false-negative counts
are:

| Model | Images | R20 TP/FN | R40 TP/FN | Delta R20 vs smallest | Delta R40 vs smallest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen MVR | 100 | 22/152 | 47/123 | baseline | baseline |
| Frozen MVR | 400 | 43/131 | 76/94 | +0.1207 | +0.1706 |
| Frozen MVR | 1,000 | 86/88 | 111/59 | +0.3678 | +0.3765 |
| Frozen MVR | 3,000 | 112/62 | 138/32 | +0.5172 | +0.5353 |
| Frozen MVR | 5,000 | 108/66 | 135/35 | +0.4943 | +0.5176 |
| LoRA MVR | 100 | 57/117 | 68/102 | only observed point | only observed point |
| YOLO11s | 100 | 65/109 | 86/84 | baseline | baseline |
| YOLO11s | 1,000 | 133/41 | 146/24 | +0.3908 | +0.3529 |

Frozen low-visibility recall rises materially through B3000 but also plateaus
or regresses at B5000. LoRA's B100 R20 gain over Frozen B100 is larger than its
R40 gain, yet YOLO remains stronger at the same budget. The Phase 13 saved
outputs are post-top300/NMS detections, not raw pre-NMS proposal tensors;
therefore complete proposal misses cannot be separated defensibly from strict
localization failures here. Existing localization audits remain the source for
that decomposition, and no unsupported Phase 13 cause is inferred.

## Cost and reproducibility

| Arm | Images | Train time | Trainable parameters | Peak MPS driver memory | Evaluation timing |
| --- | ---: | ---: | ---: | ---: | --- |
| Frozen MVR | 100 | 2.8 min | 923,622 | 1.10 GiB | cached head 10-11 ms/image |
| Frozen MVR | 400 | 10.2 min | 923,622 | 1.10 GiB | cached head 10-11 ms/image |
| Frozen MVR | 1,000 | 27.8 min | 923,622 | 1.10 GiB | cached head 10-11 ms/image |
| Frozen MVR | 3,000 | 46.2 min | 923,622 | 1.10 GiB | cached head 10-11 ms/image |
| Frozen MVR | 5,000 | 135.3 min | 923,622 | 1.10 GiB | cached head 10-11 ms/image |
| LoRA MVR | 100 | 41.2 min | 997,350 | 10.81 GiB | online 472.9 ms/image |
| YOLO11s | 100 | 7.6 min | architecture unchanged | observed ~4.5 GiB | online 26.1 ms/image |
| YOLO11s | 1,000 | 31.2 min | architecture unchanged | observed ~4.5 GiB | online 24.3 ms/image |

Frozen training times exclude feature extraction. The newly required 3,000
feature cache took 1,469.8 seconds (0.490 s/image); calibration200 and val600
took 94.5 and 288.2 seconds. Cached-head latency is not end-to-end latency and
must not be compared directly with online LoRA/YOLO timing. Historical Phase 5
profiling measured the same Frozen backbone pipeline at 436.87 ms/image.

Accepted online W&B training runs were Frozen B3000 `u963utgo`, LoRA B100
`crd0h0ym`, YOLO B100 `nzv8bqzv` and YOLO B1000 `tf3rjqs7`. Evaluation runs
were Frozen B100/B400/B1000/B3000/B5000
`p3crw17n`/`xo4crdm3`/`76g8iax3`/`iwp19xa3`/`kezo7syx`, LoRA B100 `45j6aov9`,
and YOLO B100/B1000 `mwwwf3f3`/`zoei75er`. Accepted runs uploaded scalar
metrics/configuration only and zero media/artifacts.

The earlier W&B runs `vwpseo17` and `4mdseib9` stopped before optimizer or
inference work because required local cache/environment dependencies were
absent. They are diagnostics, not experiment rows. Smoke-only runs are also
excluded from the benchmark.

## Limitations and conclusion

This is a single-seed exploratory study with a deliberately partial matrix.
It has no training-seed uncertainty estimate. Calibration200 and val600 share
scene folders, and the selected thresholds did not consistently transfer the
FP budget. Fixed epochs do not equalize optimizer steps or compute, DINO and
YOLO retain architecture-appropriate preprocessing/optimization, and Frozen
feature-cache creation is excluded from historical training timers.

Within those boundaries, YOLO11s is substantially more label-efficient for
localization/AP and also strongest at B1000 for recall under occlusion. LoRA
helps the DINOv3 detector at B100 but is slower, more memory-intensive and
still below YOLO11s. The useful next scientific step is not filling all 15
cells locally; it is a predeclared multi-seed replication of the most
informative B100 comparison (Frozen, LoRA and YOLO) on compute that can support
uncertainty estimation and a calibration split with stronger scene isolation.

Versioned benchmark data are in
`docs/benchmarks/phase13_few_shot_label_efficiency_20261120.json` and `.csv`.
Large caches, raw predictions and checkpoints remain outside Git.

Historical checkpoints were opened read-only and no historical output path was
used as a training destination. Final SHA-256 values are Frozen B100
`8be87395...b5c54`, B400 `35e6733e...0c46`, B1000
`71bd3603...1a5a`, B5000 `777a6c46...0ffb9`, and the original YOLO11s
pretrained weight `85a76fe8...02d5` (matching the predeclared config).
