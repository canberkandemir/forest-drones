# Phase 4 — ForestPersonsIR Thermal DINOv3 LoRA

## Objective and protocol

This experiment tested whether parameter-efficient thermal adaptation of the
DINOv3 backbone improves the established thermal Full-MVR FCOS detector. It
preserves the historical frozen thermal checkpoint and compares it with a
matched frozen continuation so that extra head optimization is not attributed
to LoRA.

The verified sequence-disjoint development protocol is train400 sequence 060,
calibration100 sequence 056 and val600 sequences 052/073/077. All images are
640x480 thermal/grayscale frames. Intensity is decoded without enhancement,
repeated identically into three channels and normalized by the native DINOv3
processor. The previously examined test sequences 055/076/084 were neither
read nor evaluated.

## Architecture

Both controlled arms use the locally cached
`facebook/dinov3-vits16-pretrain-lvd1689m`, DINOv3 blocks 3/6/9/12, the
existing Full-MVR readout and the shared FCOS head. The final scale uses the
canonical `last_hidden_state`, matching the frozen cache that produced the
thermal head initialization.

The LoRA arm injects rank-4 adapters into query and value projections in all
12 transformer blocks (alpha 16, dropout 0.05). Original DINOv3 parameters
remain frozen. LoRA adds 73,728 trainable parameters; with the 923,622-parameter
MVR-FCOS head, 997,350 of 22,593,894 parameters are trainable. The matched
frozen arm trains only the same 923,622-parameter head out of 22,520,166 total.

## Training and checkpoint selection

Both arms initialize the head from the preserved two-epoch thermal checkpoint
(SHA-256 `2d96582c...f0267d34`) and receive the same four additional epochs,
seed 20261110, image order, 400 images/epoch, 100 optimizer steps/epoch and
AdamW schedule. Head LR is 3e-4; LoRA LR is 1e-4; weight decay is 1e-4;
gradient accumulation is four and clipping is 5.0. Existing focal,
SmoothL1(log1p LTRB) and centerness losses are unchanged.

All losses and gradients remained finite and no step was clipped. Frozen loss
fell 0.7110 to 0.6864; LoRA loss fell 0.7143 to 0.6892. Training took 457.84 s
for frozen continuation and 969.00 s for LoRA. Peak MPS driver allocation was
1.46 GiB and 3.36 GiB, respectively.

Each epoch was evaluated on calibration100 only. The fixed rule was maximum
calibration AP, with AP75 as tie-breaker. It selected frozen epoch 4 (AP
0.4494) and LoRA epoch 3 (AP 0.4751). Val600 was opened once after selection.
Selected checkpoint SHA-256 values are `430b5a91...21287ee` and
`908b6e80...5edf60`.

## Validation results

| Model | AP | AP50 | AP75 | AR@100 | Precision | Recall | FN | R20 | R40 | FP/image |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical frozen thermal baseline | 0.4783 | 0.9406 | 0.3799 | 0.5813 | 0.7131 | 0.9817 | 11 | 0.9953 | 0.9967 | 0.3950 |
| Matched frozen continuation, epoch 4 | 0.4752 | 0.9219 | 0.4190 | 0.5940 | 0.7046 | 0.9900 | 6 | 0.9953 | 0.9934 | 0.4150 |
| q/v LoRA, epoch 3 | **0.5083** | 0.9347 | **0.4884** | **0.6170** | 0.6263 | **0.9917** | **5** | 0.9953 | 0.9967 | **0.5917** |

Operating thresholds 0.60/0.59/0.54 were selected independently on
calibration100. The LoRA calibration point met the budget at 0.400 FP/image,
but shifted to 0.592 on val600. Therefore its five-FN operating result does
not satisfy the approximate 0.425 deployment budget and cannot be interpreted
as a free recall improvement.

For a descriptive, non-operational matched-budget diagnostic on val600, LoRA
requires threshold 0.58 and reaches recall 0.9883 at 0.412 FP/image (7 FN).
The matched frozen continuation reaches 0.9900 at 0.415 (6 FN); the historical
baseline reaches 0.9817 at 0.395 (11 FN). This post-hoc diagnostic was not used
for checkpoint or threshold selection.

## False negatives, visibility and pose

At the calibration-selected operating points, matched frozen versus LoRA has
592 detections in common, two frozen-only, three LoRA-only and three misses by
both. LoRA-only recoveries are all small targets under the COCO area definition.
R20 is unchanged (212/213). R40 changes from 301/303 to 302/303. Lying recall
changes 228/231 to 230/231, while standing changes 366/369 to 365/369.

Among the remaining LoRA misses, three have no saved post-NMS candidate above
IoU 0.50 and two have an IoU-valid candidate below the operating threshold.
For matched frozen the corresponding counts are two localization and four
confidence misses. These are post-NMS/top-300 diagnostics; raw pre-NMS identity
was not retained, so NMS-specific attribution is unavailable.

## Localization and ranking

LoRA improves threshold-independent localization evidence. Against the matched
frozen arm, mean/median best saved candidate IoU rises from 0.7722/0.7817 to
0.7831/0.7943. GT with a saved candidate at IoU>=0.75 rises 383/600 to
414/600. AP75 improves +0.0695, AP +0.0331 and AR@100 +0.0230. The rank
correlation between each GT's best saved candidate score and IoU rises from
0.191 to 0.235, but remains weak. Thus backbone adaptation improves box quality
and aggregate ranking, while confidence calibration across sequences remains
the dominant operational regression.

## Sequence and generalization analysis

Development sequences differ materially. Mean grayscale intensity is 107.39
for train060, 113.75 for calibration056 and 110.86/96.80/104.53 for validation
052/073/077. Median person areas are 3060, 2100 and 1752/1581/2051 px².
At the calibration-selected LoRA threshold, per-sequence FP/image is
0.515/0.680/0.580, while recall is 0.995/0.990/0.990. Sequence 073 is darkest,
has the smallest median target and produces the highest false-positive rate.
This supports a score-calibration/domain-shift concern, not a generalization
claim. No additional untouched development sequence is present in the bounded
local dataset, and the locked test remains excluded; generalization is unresolved.

## Runtime and W&B

Median end-to-end val latency is 255.57 ms/image for matched frozen and
274.16 ms/image for LoRA (+7.3%); p95 is 280.39 and 324.06 ms/image. LoRA
training is 2.12x slower and uses 2.30x peak MPS driver memory.

Online W&B runs (zero media/artifact uploads): smoke `jxjrzta0`, `c2jsj7b3`;
training `0zy29udf`, `z8osoduh`; calibration selection `m07r87tm`, `6be50m4m`,
`9bbjc6kj`, `v69kueau`, `39sq8rdk`, `66wzn4j3`, `nwbcvf03`, `bobcpl6h`;
final evaluation `2goikyjq`, `l4hnp7qv`.

## Interpretation and recommendation

Thermal q/v LoRA produced a real localization improvement: AP, AP75, AR@100,
best-candidate IoU and high-IoU coverage all rose relative to the matched
frozen continuation. It also reduced historical-baseline false negatives from
11 to 5 at its calibration-selected threshold. The cost is higher training
memory/runtime, modestly slower inference, and a severe validation FP-rate
overshoot caused by calibration transfer. At an equal post-hoc FP budget, LoRA
does not beat the matched frozen continuation in recall.

The next justified thermal study is calibration robustness across development
sequences (for example, a predeclared sequence-held-out calibration analysis),
not additional LoRA rank searching or access to the locked test. Any future
claim should require a threshold selected without the target sequence that
maintains the FP budget while retaining LoRA's AP75 gain.

## Reproduction

The immutable experiment specification is
`configs/forestpersons_ir_thermal_lora_20261116.json`. Local generated artifacts
live under `$LOGXY_ARTIFACT_ROOT/outputs/forestpersons_ir/phase4_thermal_lora_20261116`.
All executable runs require online W&B and refuse to overwrite output
directories. From the repository root, define:

```bash
source "$LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/activate"
export PYTHONPATH="$PWD/src:$PWD"
DATA="$LOGXY_ARTIFACT_ROOT/data/forestpersons_ir/pilot_400_100_600_20261110"
INIT="$LOGXY_ARTIFACT_ROOT/outputs/forestpersons_ir/dinov3_mvr_finetune_train400_20261110/training/dinov3_head.pt"
OUT="$LOGXY_ARTIFACT_ROOT/outputs/forestpersons_ir/phase4_thermal_lora_20261116"
```

Run the matched arms in separate output directories:

```bash
python scripts/train_dinov3_lora_mvr_fcos.py \
  --arm frozen --root "$DATA" --manifest "$DATA/manifests/train.json" \
  --init-mvr-checkpoint "$INIT" --output-dir "$OUT/train400_frozen_cont_e4" \
  --epochs 4 --expected-samples 400 --gradient-accumulation 4 \
  --lr-head 3e-4 --weight-decay 1e-4 --seed 20261110 --short-side 672 \
  --canonical-final-layer --device mps --wandb-mode online --wandb-project logxy \
  --wandb-group phase4_thermal_dinov3_lora

python scripts/train_dinov3_lora_mvr_fcos.py \
  --arm lora --root "$DATA" --manifest "$DATA/manifests/train.json" \
  --init-mvr-checkpoint "$INIT" --output-dir "$OUT/train400_lora_r4_qv_e4" \
  --epochs 4 --expected-samples 400 --gradient-accumulation 4 \
  --lr-lora 1e-4 --lr-head 3e-4 --weight-decay 1e-4 \
  --lora-rank 4 --lora-alpha 16 --lora-dropout 0.05 \
  --seed 20261110 --short-side 672 --canonical-final-layer --device mps \
  --wandb-mode online --wandb-project logxy --wandb-group phase4_thermal_dinov3_lora
```

Evaluate every epoch with `--calibration-only`, select by calibration AP (then
AP75), and only then run the selected checkpoint without that flag to produce
calibration plus val600. The selected LoRA command was:

```bash
python scripts/evaluate_forestpersons_ir_zero_shot.py \
  --detector dinov3_online_mvr --dataset-root "$DATA" \
  --checkpoint "$OUT/train400_lora_r4_qv_e4/epoch_003.pt" \
  --output-dir "$OUT/evaluation_lora_r4_qv_epoch3_cal100_val600" \
  --evaluation-label phase4_thermal_lora_r4_qv_epoch3_val600 \
  --device mps --short-side 672 --wandb-mode online --wandb-project logxy \
  --wandb-group phase4_thermal_dinov3_lora
```

Paired saved-prediction analysis uses
`scripts/analyze_dinov3_mvr_frozen_vs_lora.py`; it performs no model inference.
