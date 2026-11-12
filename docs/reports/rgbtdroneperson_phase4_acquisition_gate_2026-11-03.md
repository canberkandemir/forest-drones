# Phase 4 RGBTDronePerson acquisition gate and benchmark plan

Date: 2026-11-03
Status: **PREPARED; DOWNLOAD BLOCKED PENDING EXPLICIT USER AUTHORIZATION**

## Official source, size, and terms

The official dataset page is
`https://nnnnerd.github.io/RGBTDronePerson/`; its Google Drive release folder is
`https://drive.google.com/drive/folders/1Mi3NXQ-YG1iiIWkPbe3GQoDK68dARMN6`.
The folder contains `RGBTDronePerson.zip` (file ID
`18zm2CaJS73a6eUHXUQ6_cjjbrurSkm9C`) with an advertised exact size of
**1,573,829,771 bytes** (1.466 GiB; displayed as 1.47 GB). The official page
reports **6,125 paired RGB/thermal images and 70,880 instances**.

The dataset is explicitly released under **CC BY 4.0**. LogXY outputs must
retain the dataset name, CC BY 4.0 notice/link, and cite Yan Zhang et al.,
“Drone-based RGBT Tiny Person Detection,” ISPRS Journal of Photogrammetry and
Remote Sensing 204 (2023), 61–76,
`https://doi.org/10.1016/j.isprsjprs.2023.08.016`. The official code at
`https://github.com/NNNNerd/mmdet-rgbtdroneperson` is separately Apache-2.0.

No RGBTDronePerson files were found under the LogXY repository or data root. No
archive was downloaded because no explicit acquisition approval is recorded
and the request made download conditional on authorization.

## Storage gate

The data volume has **79 GiB free**, which is sufficient:

| Item | Estimated space |
|---|---:|
| Official archive | 1.466 GiB exact |
| Extracted release | approximately 1.5–3.5 GiB; measure after extraction |
| FP16 DINOv3 cache for both modalities at short-side 672 | approximately 21 GiB |
| Heads, predictions, logs, and safety margin | approximately 4–6 GiB |
| Conservative complete experiment allocation | **about 33 GiB** |

Cache creation must recompute the estimate from decoded image dimensions and
stop if projected free space falls below 20 GiB.

## Verified release contract and unresolved facts

The official configuration and dataset adapter establish:

- COCO files named `train_thermal.json` and `val_thermal.json`;
- paired files with the same authoritative filename under `visible/` and
  `thermal/` directories;
- image-space COCO `xywh` boxes converted to `xyxy` by the loader;
- classes `person`, `rider`, and `crowd`;
- official 640x512 input and modality-specific normalization;
- official train/validation partitions, with validation reused as test by the
  published config.

The public artifacts do not verify archive integrity, observed split counts,
annotation exhaustiveness, or scene independence. No flight/video/scene field
is exposed by the public configuration. The official split cannot be called
scene-disjoint without evidence from the archive.

The dataset explicitly includes prominent **cross-modal position shifts**.
Same filenames and dimensions establish pairing, not pixel registration.
Same-cell mean feature fusion is prohibited until measured alignment passes.

## Post-download validation

After explicit authorization:

1. download only `RGBTDronePerson.zip` with resume into a dedicated directory;
2. verify file ID and exact byte count, compute SHA-256, and record timestamp
   (no publisher checksum was found on the official page or code repository);
3. retain the archive until extraction and full decode validation pass;
4. inventory COCO image records and actual modality files by filename;
5. decode all pairs and verify dimensions, missing partners, duplicate IDs and
   names, box bounds, category IDs, and coordinate frames;
6. compare observed totals with 6,125 pairs and 70,880 instances;
7. inspect paths/metadata for flight, video, sequence, or scene IDs. If absent,
   label the split image-disjoint with unknown scene leakage;
8. measure alignment on a deterministic annotation-independent sample using
   registration plus paired annotation offset diagnostics;
9. allow same-cell mean fusion only if median reprojection error is at most 8
   resized pixels and p95 at most 16 pixels at short-side 672;
10. save immutable pair, integrity, annotation, alignment, and leakage reports.

Ground truth may audit annotation correspondence but must not create
inference-time warps or fusion weights.

## Split feasibility

Preserve the official train/validation partition for published comparability.
If trustworthy group identifiers exist, assign complete groups to
TRAIN/VALID/locked TEST and verify zero filename, hash, and group overlap. If
they do not, use training-derived calibration and the official validation set
once as locked evaluation, disclosing unresolved sequence leakage. Never infer
scene identity from numeric filenames or describe a random image split as
scene-disjoint.

## Exact next experiment after validation

Adapt the existing AOS frozen-feature pipeline for three matched arms:

1. **RGB-only:** frozen ForestPersons DINOv3 ViT-S/16 rank-4 q/v LoRA encoder,
   RGB features, fresh shared FCOS head.
2. **Thermal-only:** identical frozen encoder and independently but identically
   initialized FCOS head; thermal replicated to three channels.
3. **Fusion:** L2-normalized 0.5/0.5 feature mean only if the alignment gate
   passes. If it fails, use one predeclared geometry-tolerant alternative: for
   each RGB patch select the best cosine-matched thermal patch in its fixed 3x3
   neighborhood, then equal fuse with a reference-only fallback. The window and
   fallback are locked from TRAIN alignment statistics, not TEST.

Use the same split/groups, short-side 672, checkpoint, head initialization
digest, optimizer steps, AdamW (`lr=3e-4`, weight decay `1e-4`), batch
1/accumulation 4, ten epochs, seed `20261103`, losses, decoding, top-300, and
NMS. Training is not authorized until integrity/alignment validation passes.

VALID selects thresholds at FP/image <=0.425; locked TEST is evaluated once.
Report AP, AP50, AP75, AR@100, precision, recall, FP/image, category/size
breakdowns, paired recovery/loss, latency, and memory. Do not invent
ForestPersons visibility strata if the release has no visibility labels.

**GO:** fusion improves AP or AR@100 by at least 0.015 absolute, or recall by
at least 0.02, over the stronger single modality while satisfying FP/image
<=0.425 and avoiding a material person/tiny-object regression. Otherwise it is
NO-GO.

## Decision

Storage, public licensing, and a concrete official archive are verified.
Acquisition remains **BLOCKED only on explicit user authorization**. Validated
pair counts, split statistics, alignment quality, and scene independence cannot
be reported before acquisition and inspection.
