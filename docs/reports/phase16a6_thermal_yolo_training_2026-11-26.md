# Phase 16A.6 — Thermal YOLO11s and matched DINOv3 benchmark

Date: 2026-11-26–27
Status: **COMPLETED BOUNDED (train400/train1000); train3000 INTERRUPTED/UNEVALUATED**

## Protocol

No thermal-trained YOLO checkpoint existed before this phase. The two completed
arms start independently from the same official local YOLO11s pretrained
checkpoint, use the exact nested ForestPersonsIR train400/train1000 manifests,
640-pixel inputs, batch 8, seed 20261116 and 20 epochs. HSV augmentation is
disabled because the files are verified equal-channel thermal-intensity RGB
containers; standard geometric augmentation remains enabled. The predeclared
final-epoch `last.pt` is evaluated. Calibration100 sequence056 selects the
highest-recall threshold at at most 0.425 FP/image; val600 and test1376 never
select parameters.

The train3000 arm completed epoch 1 and was interrupted during epoch 2 after
the measured projection exceeded 100 minutes. Its partial checkpoint is
preserved but is not evaluated or represented as a completed result.

## Training

| Arm | Exposure | Steps (estimated) | Time | Peak MPS | Final SHA-256 | W&B |
|---|---:|---:|---:|---:|---|---|
| train400 | 8,000 | 1,000 | 887.2 s | 4.53 GiB | `83abb8fe...ba2659` | `6r4vv9d9` |
| train1000 | 20,000 | 2,500 | 2,411.5 s | 4.52 GiB | `92258ecd...e9245` | `dgidr3xp` |
| train3000 | 1 full epoch + 40 batches of epoch 2 | incomplete | interrupted | 4.28 GiB observed | partial, not benchmarked | `4wotxrj9` |

Ultralytics reports 9,428,179 total and 9,428,163 gradient parameters. The raw
train400/train1000 summary files contain a post-training wrapper bookkeeping
value of zero trainable parameters; the console-verified value above is the
valid one and the script is fixed for future runs.

## Val600

| Model | Train | AP | AP75 | AR100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB-trained YOLO zero-shot | 0 thermal | 0.6265 | 0.7775 | 0.6935 | 0.9750 | 0.9812 | 0.9901 | **0.7550** |
| Thermal YOLO | 400 | 0.6986 | 0.8352 | 0.7688 | 0.9383 | 0.9531 | 0.9934 | 0.4050 |
| Thermal YOLO | 1000 | **0.7796** | **0.9435** | **0.8225** | 0.9933 | 1.0000 | 1.0000 | **0.4817** |
| Frozen MVR | 1000 | 0.5435 | 0.5622 | 0.6372 | 0.9933 | 1.0000 | 1.0000 | 0.2250 |
| LoRA MVR | 3000 | 0.5780 | 0.6095 | 0.6605 | **0.9983** | 1.0000 | 1.0000 | 0.3650 |

Train400 is the only new YOLO arm satisfying the actual val FP budget.
Train1000 has substantially better ranking/localization but calibration transfer
overshoots by 0.0567 FP/image. The DINO comparisons are not architecture-only:
training schedules, parameter counts and train3000 LoRA data differ.

Saved post-NMS candidate diagnostics support a localization gain: train400 vs
train1000 IoU75 coverage is 88.83% vs 96.33%, median best IoU 0.8927 vs 0.8992.
At the locked points, train1000 detects 596/600 GT versus 563/600 for train400.

## Historically exposed test1376

| Model | AP | AP75 | AR100 | Recall | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thermal YOLO train400 | 0.4542 | 0.4833 | 0.5767 | 0.8174 | 0.9362 | 0.9391 | **0.8052** |
| Thermal YOLO train1000 | **0.6172** | **0.7147** | **0.6937** | **0.9594** | **0.9799** | **0.9729** | **0.7253** |
| Frozen MVR train1000 | 0.3678 | 0.2813 | 0.4798 | 0.8694 | 0.9463 | 0.9323 | **0.4397** |
| LoRA MVR train3000 | 0.3769 | 0.3335 | 0.4856 | 0.8662 | 0.9094 | 0.9611 | **0.5756** |

No model meets 0.425 FP/image on this historically examined test. YOLO
train1000 nevertheless has the strongest AP, AP75, AR and recall. Its sequence
055/076/084 recall is 0.9639/0.9335/0.9759 and FP/image is
0.7143/1.2290/0.3587; sequence076 remains the main false-positive problem.
Test IoU75 coverage rises from 62.33% train400 to 79.39% train1000. Tiny
max-side<32 recall is only 0.5294/0.6471, versus 0.8185/0.9476 for 32–64 and
0.8214/0.9690 for >=64, so tiny targets remain the clearest size weakness.

## POP strict zero-shot

At immutable source thresholds, train400 is effectively non-transferable
(AP 0.00001, recall 0.00054, 3.819 FP/image). Train1000 improves to AP 0.01738,
AP75 0.02037, AR100 0.19386 and recall 0.13696, but produces 2.789 FP/image.
Its AP slightly exceeds Frozen/LoRA DINO zero-shot (0.01217/0.01278), while its
false-positive rate is much worse (1.176/1.226). POP provides no visibility
labels. Target-calibrated thresholds are reported separately in local outputs
and do not rescue robust transfer.

## Cost, W&B and limitations

Median YOLO latency is 18.6/20.7 ms on val600 and 20.9/22.5 ms on test1376 for
train400/train1000, approximately an order of magnitude below the historical
DINO 255–260 ms measurements. Evaluation-process MPS allocation is about
0.19 GiB; training driver memory is about 4.5 GiB.

W&B runs: smoke [`ht8eh9d1`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ht8eh9d1);
training [`6r4vv9d9`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/6r4vv9d9),
[`dgidr3xp`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/dgidr3xp), interrupted
[`4wotxrj9`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/4wotxrj9);
val [`u7b7aldk`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/u7b7aldk),
[`jj9se01c`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/jj9se01c);
test [`nbvtpggb`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/nbvtpggb),
[`t11txg25`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/t11txg25);
POP [`z4zxzh62`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/z4zxzh62),
[`0dqgi8vy`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/0dqgi8vy).
All are online scalar/config runs with zero media or artifact uploads.

The matrix is single-seed. train400→train1000 changes sequence diversity and
image count. YOLO uses 20 epochs while historical DINO uses a fixed
3,000-exposure/750-step protocol. test1376 and POP test900 were examined in
earlier phases and are not pristine independent tests. Actual evaluation FP
overshoots are preserved; no validation/test retuning was performed.

## Validation

The maintained repository suite passes in the project DINOv3 environment:
**560 passed, 3 skipped**. Focused Phase 16A.6 tests cover deterministic
thermal dataset preparation, leakage checks, proposal/GT diagnostics, and
summary-table generation. JSON/CSV parsing, registry column consistency,
`git diff --check`, and a scoped credential-pattern scan also pass. A separate
attempt to collect the full suite in the intentionally minimal YOLO-only
environment failed because that environment does not contain the DINOv3
`transformers`/`safetensors` dependencies; this is an environment-boundary
check, not a test failure in the maintained project environment.
