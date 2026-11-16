# Phase 3B ISIC 2016 Genuine-Mask Original U-Net

Date: 2026-11-16

Status: **COMPLETED — genuine medical segmentation baseline**

## Purpose and scientific boundary

This experiment validates the existing Original U-Net on genuine expert pixel
masks before any Dino U-Net work. It is an independent dermoscopic lesion
segmentation benchmark. It is not thermal, UAV, person detection or evidence
of improvement on ForestPersons.

The preceding ForestPersonsIR Original U-Net used rectangular unions derived
from boxes and failed its person-detection FP budget. The present experiment
uses real lesion boundaries and reports semantic segmentation metrics only.

## Official data and provenance

The four official ISIC 2016 Task 1 archives were obtained from the current
ISIC challenge S3 endpoint linked by the [official challenge data
page](https://challenge.isic-archive.com/data/). The release is listed as CC0.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| Training images | 631,625,308 | `ad5b48fb7d9073f901d7ea353cc965360c003eabbce1c1f9cdd1c3c42bd90ba2` |
| Training masks | 6,000,606 | `81cff572b1cc0e6198ddddc1c8e14ea13dc9b10bfa316ee1877a4b183ddd876a` |
| Test images | 242,932,767 | `5cb5766aecc0c2981b6fae544de790908c9e2465186e94965bfe88b413f63c99` |
| Test masks | 2,376,407 | `065df24f07424aea8fdfe9f392d70d1ff8fba21a66736e1d51dc8b108492020e` |

All four ZIP tests passed. The release contains 900/900 training image/mask
pairs and 379/379 test pairs. Every mask is a non-empty, single-channel uint8
PNG with values `{0,255}` and exactly matches its image dimensions. Original
dimensions vary substantially, from roughly 679×566 to 4288×2848.

The release contains four exact-image duplicate groups: three link an official
training record to an official test record, and one is within training. To
preserve the complete official test set without leakage, the four affected
training records were excluded. The remaining 896 unique official-training
records were deterministically split with seed `20261116`:

- training: **716**;
- calibration: **180**;
- official locked test: **379**.

The official source masks remain unchanged. Separate processed masks convert
`255` to class ID `1`; nearest-neighbor interpolation is used for masks. The
validated manifest SHA-256 is
`f394598d4ad47c79ce82dffd05e27e6bec35989c2ce127dbddaa3ef625ff7a66`.

## Model and training

The model is the existing conventional 2D Original U-Net with RGB input,
one-channel logits and widths `16,32,64,128,256` (1,942,577 trainable
parameters). Images are resized bilinearly to 256×256 and scaled to `[0,1]`;
masks use nearest-neighbor resize. The only augmentation is a deterministic
paired horizontal flip on training data.

Configuration:

- AdamW, learning rate `3e-4`, weight decay `1e-4`;
- BCE + soft Dice loss;
- batch size 4, seed `20261116`;
- gradient clipping at norm 5;
- maximum 20 epochs, early-stopping patience 5;
- checkpoint selected by calibration foreground Dice at threshold 0.5;
- final threshold selected by mean per-image Dice on calibration only.

Training stopped after 9 epochs; epoch 4 was selected. It took 311.04 seconds
on MPS and peaked at 1,208,860,672 MPS driver bytes (1.13 GiB). The checkpoint
SHA-256 is
`c238653179f36dbf522405276702952857306632048f9c2b67831575646ccbd5`.

## Locked official-test results

Calibration selected threshold `0.60`. The complete official test set was then
evaluated once at native mask dimensions.

| Metric | Dataset-level | Mean per image | Median per image |
|---|---:|---:|---:|
| Dice | **0.8069** | **0.8514** | 0.8963 |
| Lesion pixel IoU | **0.6763** | **0.7638** | 0.8121 |
| mIoU | **0.7965** | 0.8237 | 0.8729 |
| Pixel precision | **0.7917** | 0.8981 | 0.9693 |
| Pixel recall | **0.8227** | 0.8599 | 0.9150 |

Native-resolution HD95 was defined for all 379 images: mean 133.99 pixels,
median 60.89 pixels, and mean normalized-by-image-diagonal HD95 0.0692. Empty
GT/empty prediction would be HD95 0; one-sided empty cases would be reported as
undefined. Neither occurred on test.

Synchronized model inference plus native-resolution logit upsampling had
median/p90/p95 latency 12.65/16.87/18.81 ms per image. This timing excludes
disk decode and CPU preprocessing. Evaluation peak MPS driver allocation was
1,168,916,480 bytes.

## Qualitative failure analysis

The local, non-uploaded worst-case gallery shows a consistent failure mode:
small dark lesions are sometimes ignored while large circular dermoscope
boundaries, colored calibration stickers or bright contact artifacts are
segmented instead. Other failures over-segment hair/skin texture around a
small lesion or fragment the prediction. The worst examples include
`ISIC_0000125`, `ISIC_0001242` and `ISIC_0003728`, with Dice approximately
0.058–0.147. This explains why dataset-level IoU is lower than mean-per-image
IoU and why HD95 has a long tail.

## W&B and artifacts

All runs used online W&B project `logxy`, group
`phase3b_isic2016_original_unet`:

- smoke: `gmf3830q`;
- training: `a7ix29wz`;
- evaluation: `iz37rqev`.

Each run reports zero media and zero model/dataset artifact uploads. Data,
processed masks, checkpoint and gallery remain outside Git under the local
LogXY data/output roots.

## Reproduction

```bash
cd "/Users/canberk/Documents/LogXY Project"
export PYTHONPATH=src
export WANDB_PROJECT=logxy

python scripts/segmentation/prepare_isic2016.py \
  --dataset-root /Users/canberk/Desktop/LogXY/data/isic2016 \
  --manifest /Users/canberk/Desktop/LogXY/data/isic2016/processed/manifest_seed20261116.json \
  --audit /Users/canberk/Desktop/LogXY/data/isic2016/processed/integrity_audit_seed20261116.json \
  --calibration-size 180 --seed 20261116

python scripts/segmentation/train_isic2016_original_unet.py \
  --dataset-root /Users/canberk/Desktop/LogXY/data/isic2016 \
  --manifest /Users/canberk/Desktop/LogXY/data/isic2016/processed/manifest_seed20261116.json \
  --output-dir /new/local/output \
  --epochs 20 --patience 5 --batch-size 4 --device mps \
  --wandb-mode online --wandb-project logxy \
  --wandb-group phase3b_isic2016_original_unet

python scripts/segmentation/evaluate_isic2016_original_unet.py \
  --dataset-root /Users/canberk/Desktop/LogXY/data/isic2016 \
  --manifest /Users/canberk/Desktop/LogXY/data/isic2016/processed/manifest_seed20261116.json \
  --checkpoint /new/local/output/best.pt \
  --output-dir /new/local/evaluation \
  --device mps --wandb-mode online --wandb-project logxy \
  --wandb-group phase3b_isic2016_original_unet
```

The evaluator uses calibration180 to select the mask threshold and then reads
the official test once. It refuses output-directory reuse and verifies that
the checkpoint and manifest hashes match.

Focused preparation/loading/gradient/checkpoint/tracking tests passed 18/18.
The complete maintained suite passed **403 tests with 3 optional skips**.

## Decision and next step

**GO as a genuine segmentation architecture baseline.** The run is complete,
reproducible and based on verified expert masks. It does not validate a human
or thermal segmentation claim. The next separately approved experiment may
compare a bounded Dino U-Net implementation against this exact split and
protocol. Phase 3B stops here.
