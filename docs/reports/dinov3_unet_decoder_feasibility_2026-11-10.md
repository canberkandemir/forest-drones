# DINOv3 U-Net-style decoder feasibility for MVR-FCOS

Date: 2026-11-10
Status: **SUPERSEDED BY COMPLETED BOUNDED PILOT — NO-GO**

References:

- Paper: <https://arxiv.org/abs/2508.20909>
- Official code: <https://github.com/yifangao112/DinoUNet>

## Existing LogXY representation

The ViT-S/16 extractor already exposes normalized block 3/6/9 features and the
canonical block-12 output, all on the same stride-16 patch grid with 384
channels. Full-MVR projects each layer to 64 channels, aggregates native,
interpolated/pool-derived context and returns a 384-channel stride-16 grid to
FCOS. Its “fine” branch upsamples then pools back; it does not create genuine
pixel-level spatial detail. Previous ForestPersons FPN, learned stride-8 and
RGB CNN+MVR high-resolution pilots were NO-GO, so a plain upsampler would repeat
completed work.

## Dino U-Net relation and incompatibilities

Dino U-Net targets medical **segmentation**, not bounding-box detection. It
combines a frozen DINOv3 encoder, a spatial-prior/DINO Adapter, multi-stage skip
features, a fidelity-aware projection module (FAPM) and a U-Net decoder. FAPM
uses low-rank channel projection, learned affine modulation and convolutional
refinement to preserve dense features.

The official implementation requires a compiled MultiScaleDeformableAttention
operator and advertises a CUDA GPU. Its adapter also contains CUDA autocast.
That path is not a valid drop-in MPS implementation. Reproducing only FAPM with
standard convolutions would be an adaptation, not a reproduction of the paper.

## Smallest defensible detection adaptation

If later approved, freeze DINOv3 and use blocks 3/6/9/12 as semantic skips.
Project each 384-channel grid to 128 channels, apply FAPM-inspired modulation,
and decode to stride 8 and stride 4. Crucially, add a shallow RGB spatial-prior
branch at those strides so the decoder receives genuine image detail rather
than only interpolated stride-16 tokens. Feed a matched FCOS level at stride 8
first; retain classification, Smooth L1 LTRB loss, centerness and the established
assignment/evaluation protocol. This changes the readout/decoder only.

Estimated trainable size is roughly 1–3M parameters depending on channel count.
Analytical MPS memory is approximately 4–7 GiB for batch 1 at short-side 672,
but must be measured by a two-image smoke test. Cached DINO layers can reduce
backbone compute, but a pixel spatial branch still requires original images.

## Decision

The subsequently authorized lightweight same-grid semantic-skip decoder was
implemented and evaluated in a matched two-epoch pilot. It failed the
predeclared criteria: AP75 fell 0.2254→0.1546, R20 0.6034→0.4713 and R40
0.7941→0.6353. See
`docs/reports/dinov3_unet_decoder_pilot_2026-11-10.md`. The result is NO-GO and
does not justify the complete Dino U-Net architecture.
