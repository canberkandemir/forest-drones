# DINOv3 detection-decoder family feasibility audit

**Date:** 2026-11-10
**Scope:** documentation and local-environment audit only; no downloads, training,
inference, checkpoint changes, or holdout1200 access.

## Decision summary

No candidate provides a clean decoder-only comparison against the existing
DINOv3 ViT-S/16 + Full-MVR + FCOS detector. The only locally executable new
system is **DEIMv2-S**, but it uses a compact backbone distilled from DINOv3-S
rather than the same DINOv3 ViT-S/16 backbone. It is therefore a system-level
detector baseline, not evidence about a decoder alone. Its non-commercial
license gate and mandatory online W&B integration must be resolved before a
ForestPersons fine-tuning run.

Meta's official DINOv3 detector is a substantially modified Plain-DETR with
only ViT-L+/16 and ViT-7B/16 released detector constructors. It has no ViT-S/16
counterpart compatible with the current LogXY backbone. RF-DETR officially
uses DINOv2 or PE-Core, not DINOv3. Mask2Former and Dino U-Net are unsuitable
for the proposed box-only MPS experiment for separate supervision and operator
reasons.

## Verified architecture matrix

| Candidate | Actually uses DINOv3? | Decoder and feature scales | Local weights/code | MPS / 16 GB verdict | Box-label compatibility | Status |
|---|---|---|---|---|---|---|
| **DEIMv2-S** | **Indirectly.** Its 192-d ViT-Tiny is distilled from DINOv3-S; it is not the current ViT-S/16 | STA creates stride 8/16/32 features; HybridEncoder; four-layer, 300-query DEIM decoder; Hungarian/dense one-to-one training | Official source, environment, config and 38 MB COCO checkpoint are local | Forward works. Training smoke required `PYTORCH_ENABLE_MPS_FALLBACK=1` because MPS lacks `grid_sampler_2d_backward`; measured 2.45 GiB peak and 0.88 s/step in the earlier full-model smoke | Yes: native COCO boxes; remap to one person class | **CONDITIONAL / highest-ranked**. License and W&B gates remain |
| **DEIMv2-L** | **Yes:** official `dinov3_vits16`, layers 5/8/11 | STA stride 8/16/32, HybridEncoder, four-layer 300-query DEIM decoder | Official code local; L checkpoint absent | Larger than S; fallback-dependent training is plausible only after a two-image memory gate. Not yet measured on this Mac | Yes | **NOT READY**: missing weights and unresolved license; do not download under this audit |
| **Official DINOv3 detector (modified Plain-DETR)** | **Yes**, but released detector constructors are ViT-L+/16 and ViT-7B/16 only | Four proposal scales; six encoder and six decoder layers; global decomposed relative-position attention; two-stage/refined boxes; 1,500 one-to-one plus 1,500 one-to-many queries in the hub configuration | Source is public; compatible detector/backbone weights are not local. The locally cached ViT-L is not ViT-L+ | ViT-7B is impossible in 16 GB (FP32 weights alone exceed 26 GB). ViT-L+ training is not credible on this hardware; inference requires a separate memory/operator gate | Yes | **BLOCKED for training**. At most a future bounded zero-shot inference gate after authorized weight access |
| **Original Plain-DETR** | No. Original work uses SwinV2/MIM backbones | Global cross-attention with BoxRPB; single-scale memory with multi-scale proposal generation | No compatible local model/weights | Official recipes are CUDA/distributed oriented | Yes | **OUT OF SCOPE** as a DINOv3 comparison |
| **Community DINOv3-Plain-DETR prototype** | Yes, via frozen intermediate DINOv3 features | Concatenated intermediate stride-16 features and a Plain-DETR-style global decoder | Community source only; no verified release checkpoint/result | Published script targets DINOv3-7B, four GPUs and 512 GB host RAM; not an M4 path | Yes | **BLOCKED / unvalidated**, not an official benchmark |
| **RF-DETR-S** | **No:** official RF-DETR-S uses DINOv2; smaller variants use PE-Core | 512-pixel input, 300 queries, DETR-family head; 32.1M parameters | Package and weights are not local | Project documents ordinary MPS support with compilation disabled, but LogXY has not verified it | Yes | **CONDITIONAL baseline only**, not a DINOv3 experiment |
| **Custom DINOv3 + RF-DETR adaptation** | Would, after a custom backbone adapter | Would need explicit layer selection, channel adapters, positional/grid handling and new head training | No checkpoint or implementation exists | Standard PyTorch may be feasible, but memory and gradients are unmeasured | Yes | **PROPOSED / low priority**; confounds backbone adaptation and head replacement |
| **DINOv3 + Mask2Former** | Meta's released DINOv3 segmentors use ViT-L/16 or ViT-7B/16 | Pixel decoder plus masked transformer decoder; multi-scale deformable adapter in official evaluation code | Only ADE20K semantic-segmentation heads are relevant; not local | Official adapter imports custom multi-scale deformable attention and hard-coded CUDA autocast; not native MPS | **No for the requested experiment.** ForestPersons has boxes, not instance masks; semantic masks cannot reliably recover person instances | **BLOCKED** by supervision, operators, model size and task mismatch |
| **Dino U-Net** | Yes, frozen DINOv3 plus a spatial-prior/deformable adapter | Real stride 4/8/16/32 features, FAPM and U-Net segmentation decoder | Paper/source audited; official deformable path is CUDA-only | Not directly MPS-compatible | Primarily segmentation; ForestPersons lacks required masks/deep supervision | **CLOSED NO-GO**. LogXY's bounded adaptation reduced AP75 0.2254 to 0.1546 |

Primary references: [DEIMv2 paper](https://arxiv.org/abs/2509.20787)
and [official code](https://github.com/Intellindust-AI-Lab/DEIMv2);
[DINOv3 official code](https://github.com/facebookresearch/dinov3), including
the [detector hub](https://github.com/facebookresearch/dinov3/blob/main/dinov3/hub/detectors.py)
and [detection configuration](https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/detection/config.py);
[Plain-DETR](https://arxiv.org/abs/2308.01904);
[RF-DETR paper](https://arxiv.org/abs/2511.09554) and
[official code](https://github.com/roboflow/rf-detr);
[Mask2Former](https://arxiv.org/abs/2112.01527) and the DINOv3
[segmentor hub](https://github.com/facebookresearch/dinov3/blob/main/dinov3/hub/segmentors.py);
[Dino U-Net](https://arxiv.org/abs/2508.20909) and
[official code](https://github.com/yifangao112/DinoUNet).

## Existing work that must not be repeated

- Official DEIMv2-S COCO zero-shot evaluation on val600 is complete: AP
  0.3408, AP50 0.5693, AP75 0.3544 and AR@100 0.6016. At its recorded
  operating point, recall was 0.5033 and FP/image 0.3700. These are pretrained
  detector transfer results, not a matched train5000 head comparison.
- A custom frozen Full-MVR to three-layer DETR head already received a matched
  four-epoch train5000 pilot. It was NO-GO (DETR AP 0.0019, AP75 0.0002,
  recall 0.0093), with every optimizer step gradient-clipped. This was not
  Meta's official DINOv3 detector and does not answer the DEIMv2 or RF-DETR
  questions.
- The lightweight U-Net adaptation is completed NO-GO. Its correct tensor
  alignment did not prevent material ranking, localization and recall losses.

## Controlled protocol for any approved execution

1. Keep ForestPersons train5000 fixed. Derive model selection and operating
   thresholds from training/calibration200 only. Evaluate development results
   once on the same val600 IDs and 749 GT people. Do not access holdout1200.
2. Use the canonical one-to-one IoU=0.50 matching implementation. Report
   threshold-independent AP/AP50/AP75 and AR@100, plus recall, R20, R40 and
   FP/image at a calibration-locked operating point not exceeding 0.425
   FP/image where possible. Report median/p95 latency and peak MPS memory.
3. Preserve each official model's required preprocessing. DEIMv2 uses a
   640x640 ImageNet-normalized path; forcing the existing 672-short-side MVR
   preprocessing would invalidate the pretrained model. Record this as an
   unavoidable system difference.
4. Run a newly trained matched FCOS control only when the candidate training
   exposure, seed and optimizer-step budget can genuinely match. Historical
   YOLO11s and Frozen Full-MVR results remain references, not decoder-isolated
   controls when preprocessing and pretrained detector weights differ.
5. W&B online initialization is mandatory and fail-closed before any optimizer
   or evaluation loop. Log model/pretraining identity, data manifests, seed,
   losses, AP metrics, AR, recall/R20/R40, FP/image, latency and memory. Do not
   upload datasets, images or checkpoints. The current local DEIMv2 entry
   points contain no W&B integration, so that is an explicit implementation
   gate rather than an assumed capability.

## Ranked executable plan and estimated cost

### 1. DEIMv2-S bounded train5000 comparison — conditional recommendation

After non-commercial use is confirmed and W&B is integrated, run a two-image
MPS/CPU-fallback smoke, then one two-epoch train5000 fine-tune from the local
official COCO checkpoint. Keep the official 640 preprocessing and one-class
mapping. Estimated cost from measured smoke behavior is **3–6 hours** and
approximately **2.5–4 GiB** peak unified/MPS allocation, plus small checkpoints;
these are planning estimates, not measured full-run values. The scientific
claim must be “pretrained DEIMv2 system versus LogXY references,” not “DETR
decoder improvement over FCOS.”

### 2. RF-DETR-S MPS compatibility gate, then optional DINOv3 adapter design

This requires separately authorized package/weight acquisition. First perform
only shape, preprocessing and two-image forward/backward tests of official
RF-DETR-S on MPS. A custom DINOv3 ViT-S adapter should be considered only if
that gate passes and a matched initialization policy is defined. Estimated
two-epoch cost is **4–8 hours** and **4–8 GiB** peak memory, analytically; no
local measurement exists. Official RF-DETR-S results would measure a DINOv2
system, not DINOv3.

### 3. Official DINOv3 modified Plain-DETR — zero-shot gate only

If gated ViT-L+ detector weights later become authorized and available, run a
single-image FP32 MPS memory/operator check followed by at most a small
zero-shot val subset. Do not schedule train5000 training on this Mac. The
ViT-7B model is categorically excluded by weight memory alone. This experiment
would establish transfer feasibility, not a decoder-only comparison.

### Closed / blocked

- **DINOv3 + Mask2Former:** no box-only pilot; requires instance masks or a
  separately justified weak-supervision project and an MPS-safe pixel decoder.
- **Dino U-Net:** retain the completed NO-GO and do not recreate it.
- **Community DINOv3-Plain-DETR:** do not treat unvalidated 7B/HPC code as an
  official baseline.

## Final feasibility verdict

**CONDITIONAL GO for DEIMv2-S as the next bounded system-level detector
benchmark; NO-GO for calling it a decoder-only DINOv3 comparison.** Official
DINOv3 Plain-DETR is inference-only and externally blocked, RF-DETR requires a
custom adaptation and missing resources, Mask2Former is blocked, and Dino
U-Net remains closed NO-GO.
