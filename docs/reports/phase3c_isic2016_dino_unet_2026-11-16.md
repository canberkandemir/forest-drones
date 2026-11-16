# Phase 3C — ISIC 2016 Dino U-Net-inspired benchmark

Date: 2026-11-16

Status: **COMPLETED**

Scope: genuine-mask medical segmentation only; no detection model was changed.

## Source review and reproduction boundary

The implementation was checked against the [Dino U-Net paper](https://arxiv.org/abs/2508.20909)
and its [official repository](https://github.com/yifangao112/DinoUNet). The
published system combines a frozen DINOv3 encoder, a convolutional spatial
prior, multi-stage deformable feature interaction, FAPM and an nnU-Net-style
decoder. The official `DINOv3_Adapter` imports a compiled
`MultiScaleDeformableAttention` extension and enters CUDA autocast directly.
That interaction is not executable on Apple MPS without a method change.

The LogXY model is therefore named **Dino U-Net-inspired**, not a faithful
reproduction. It preserves the following verified components:

- frozen `facebook/dinov3-vits16-pretrain-lvd1689m`;
- DINO blocks 3, 6, 9 and 12;
- image-space spatial-prior features at strides 4, 8, 16 and 32;
- FAPM's shared and scale-specific low-rank bases, FiLM `gamma/beta`
  modulation, depthwise refinement, squeeze-excitation and residual shortcut;
- a four-level U-Net decoder and binary segmentation head.

The necessary MPS adaptation replaces only the CUDA deformable cross-feature
interaction with gated convolutional alignment at each scale. GroupNorm
replaces synchronized BatchNorm for deterministic small-batch MPS training.
The medical task uses one output logit, no nnU-Net planning/resampling and no
deep supervision. The paper did not report ISIC 2016, so this is an independent
architecture benchmark rather than a reproduction of a published result.

## Architecture

```text
RGB 256x256
 ├─ frozen DINOv3 ViT-S/16 blocks 3/6/9/12 ── 16x16 semantic grids
 └─ trainable spatial-prior CNN ────────────── strides 4/8/16/32
             ↓ per-scale convolutional alignment and gated fusion
             ↓ FAPM (adapter 128, rank 64)
       channels 32 / 64 / 128 / 256
             ↓ U-Net decoder with skips 32→16→8→4
             ↓ bilinear upsampling + binary 1x1 head
       lesion logits at 256x256
```

The model contains 24,520,825 parameters: 21,596,544 frozen and 2,924,281
trainable. The checkpoint contains only trainable adaptation/decoder weights;
the exact frozen backbone identifier is recorded and must exist locally.

## Data and protocol

The Phase 3B manifest was reused unchanged:

- train: 716 duplicate-clean official training images;
- calibration: 180 duplicate-clean official training images;
- locked test: all 379 official test images;
- manifest SHA-256:
  `f394598d4ad47c79ce82dffd05e27e6bec35989c2ce127dbddaa3ef625ff7a66`.

Images and genuine masks were resized to 256×256 for training. The same paired
deterministic horizontal flip and genuine-mask integrity gates as Phase 3B were
used. DINO normalization occurs inside the model; the spatial-prior branch sees
the original `[0,1]` RGB tensor. Native mask resolution was restored before
test scoring. The test split was not accessed during training or threshold
selection.

## Training

| Setting | Value |
|---|---:|
| Seed | 20261116 |
| Optimizer | AdamW |
| Learning rate / weight decay | 3e-4 / 1e-4 |
| Loss | BCE + soft Dice |
| Batch size | 2 |
| Maximum epochs / patience | 20 / 5 |
| Gradient clipping | 5.0 |
| Completed / selected epoch | 12 / 7 |
| Best calibration Dice at 0.5 | 0.927757 |
| Training time | 651.52 s (10.86 min) |
| Peak MPS driver allocation | 1,456,226,304 bytes (1.36 GiB) |
| Checkpoint SHA-256 | `4de96d693558e03b03997994fa42f114ce2f10ccbf03ae992fcf17375a57c342` |

The first full attempt (`st7gyxrc`) stopped before its first optimizer step
because a batch-size-2 MPS convolution received a non-contiguous reshaped token
grid. Making that grid contiguous fixed the verified layout issue without
changing values or protocol. The batch-size-2 smoke was then repeated before
the final run. The failed output and W&B record were preserved.

## Calibration and locked official test

Calibration180 selected threshold **0.50** by maximum mean per-image Dice from
the predeclared 0.30–0.70 grid. The official test was evaluated once afterward.

| Metric | Original U-Net | Dino U-Net-inspired | Absolute change |
|---|---:|---:|---:|
| Dataset Dice | 0.8069 | **0.9196** | +0.1127 |
| Mean per-image Dice | 0.8514 | **0.9091** | +0.0576 |
| Dataset lesion IoU | 0.6763 | **0.8511** | +0.1748 |
| Mean per-image IoU | 0.7638 | **0.8438** | +0.0800 |
| Dataset mIoU | 0.7965 | **0.9082** | +0.1117 |
| Pixel precision | 0.7917 | **0.9205** | +0.1288 |
| Pixel recall | 0.8227 | **0.9187** | +0.0960 |
| HD95 mean, pixels | 133.99 | **85.89** | -48.09 |
| HD95 median, pixels | 60.89 | **41.00** | -19.89 |
| Undefined HD95 | 0 | 0 | 0 |
| Median model latency | **12.65 ms** | 22.04 ms | +9.39 ms |
| Trainable parameters | **1,942,577** | 2,924,281 | +981,704 |

The adapted model improves every segmentation-quality metric under the matched
manifest and evaluator. Its median model latency is 74.2% higher, and it also
requires the 21.6M-parameter frozen backbone in memory. Evaluation peak MPS
driver allocation was 1,289,912,320 bytes (1.20 GiB). These timings exclude
image decoding and are synchronized MPS model times, matching Phase 3B.

## Failure analysis

The eight lowest-Dice test examples were saved locally and not uploaded.
Inspection shows three recurring failure modes:

1. very small, low-contrast lesions can trigger fragmented predictions over
   surrounding skin texture (`ISIC_0011152`);
2. irregular low-contrast boundaries can cause severe over-segmentation
   (`ISIC_0011338`);
3. colored calibration stickers and adjacent contact artifacts can be mistaken
   for a second lesion (`ISIC_0003056`).

Hair and dermoscope-border clutter remain visible in other low-ranking cases.
The result does not establish anything about thermal UAV person segmentation:
ISIC lesions, acquisition geometry and masks are a different benchmark family.

## W&B

All actual runs used online W&B project `logxy`, group
`phase3c_isic2016_dino_unet`; none uploaded images, datasets, checkpoints or
artifacts.

- batch-1 smoke: [`k00hs8bi`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/k00hs8bi)
- stopped pre-optimizer attempt: [`st7gyxrc`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/st7gyxrc)
- batch-2 smoke after fix: [`xmfdhc6c`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/xmfdhc6c)
- final training: [`6sklv3k4`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/6sklv3k4)
- final evaluation: [`6140no44`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/6140no44)

## Validation and regression checks

Seven focused tests cover four-scale feature shapes, FAPM with unequal spatial
sizes, output resolution, frozen-backbone gradient isolation, train/eval mode,
trainable-only checkpoint round-trip, deterministic inference, invalid patch
grids and real batch-size-2 MPS forward/backward. The complete maintained
`tests/` suite passed with **410 passed, 3 skipped**. Python compilation, JSON
parsing, nine-column registry validation and `git diff --check` also passed.

A raw unscoped `pytest` command additionally collects vendored DEIMv2 and two
legacy root hardware scripts; collection requires optional `tensorboard` and
`ultralytics`, which are not installed in the DINOv3 environment. Those files
are outside the maintained `tests/` suite and no test body ran in that command.

## Reproduction

```bash
export LOGXY_REPO="/path/to/LogXY-Project"
export LOGXY_ARTIFACT_ROOT="/path/to/local/LogXY"
source "$LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/activate"
cd "$LOGXY_REPO"
export PYTHONPATH="$PWD/src"

python scripts/segmentation/train_isic2016_dino_unet.py \
  --dataset-root "$LOGXY_ARTIFACT_ROOT/data/isic2016" \
  --manifest "$LOGXY_ARTIFACT_ROOT/data/isic2016/processed/manifest_seed20261116.json" \
  --output-dir "$LOGXY_ARTIFACT_ROOT/outputs/segmentation/isic2016_dino_unet_inspired_REPRO" \
  --epochs 20 --patience 5 --batch-size 2 --device mps \
  --wandb-mode online --wandb-project logxy \
  --wandb-group phase3c_isic2016_dino_unet

python scripts/segmentation/evaluate_isic2016_dino_unet.py \
  --dataset-root "$LOGXY_ARTIFACT_ROOT/data/isic2016" \
  --manifest "$LOGXY_ARTIFACT_ROOT/data/isic2016/processed/manifest_seed20261116.json" \
  --checkpoint "$LOGXY_ARTIFACT_ROOT/outputs/segmentation/isic2016_dino_unet_inspired_REPRO/best.pt" \
  --output-dir "$LOGXY_ARTIFACT_ROOT/outputs/segmentation/isic2016_dino_unet_inspired_REPRO/evaluation" \
  --device mps --wandb-mode online --wandb-project logxy \
  --wandb-group phase3c_isic2016_dino_unet
```

## Conclusion and limitations

Phase 3C demonstrates that frozen DINOv3 semantic features plus explicit
image-space priors and multiscale decoding materially improve this genuine-mask
ISIC benchmark over the conventional Original U-Net. It does not reproduce the
paper's deformable adapter, and it does not validate person segmentation or the
main LogXY detector. No partial-unfreezing or LoRA ablation was run because the
bounded frozen experiment already answered the requested comparison and such
an ablation would introduce a second training experiment.

Phase 3C stops here. Thermal LoRA, ForestBelongings and other roadmap tasks were
not started.
