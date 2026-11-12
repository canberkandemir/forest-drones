# Phase 4 WiSARD RGB-thermal benchmark preparation

Date: 2026-11-03
Status: **BLOCKED ON DATA ACCESS, LICENSE CONFIRMATION, DISK HEADROOM, AND ALIGNMENT METADATA**

## Verified current state

A fresh bounded search of the project and data roots found no WiSARD or
RGBTDronePerson image, label, metadata, manifest, or archive. No manifests can
therefore be generated without inventing release structure. No download,
training, or inference was performed.

Current free space is approximately 79 GiB. This is not safe for WiSARDv1's
40.54 GB archive plus an extracted copy, integrity-preserving temporary files,
and feature caches. At least 100 GiB free (or external archive storage) should
be available before acquisition.

## Official sources and access gate

| Dataset | Official source | Verified contents/access | Terms |
|---|---|---|---|
| WiSARD | `https://sites.google.com/uw.edu/wisard/` | WiSARDv1 Google Drive ID `1PKjGCqUszHH1nMbXUBTwPSDqRabAt_ht`, 40.54 GB; contains visual-only, thermal-only, and multimodal data. The link currently redirects to Google sign-in. | The site displays broad MIT-style permission under “License,” but its wording refers to “software and associated documentation” and does not unambiguously identify the human-subject imagery/annotations. Confirm company-internship use and publication of derived results with `afsl@uw.edu` before download. |
| WiSARD multimodal sample | Same official site | Google Drive ID `1uSgMXuZGVCrWM_151UcykyHejxxaVHOo`, 971.6 MB; synchronized annotated pairs from one flight. | Useful only for adapter/integrity validation. One flight cannot produce leakage-safe train/validation/test evidence. |
| RGBTDronePerson fallback | `https://nnnnerd.github.io/RGBTDronePerson/` | Official Google Drive folder ID `1Mi3NXQ-YG1iiIWkPbe3GQoDK68dARMN6`; 6,125 paired images and 70,880 instances. | Dataset page explicitly states CC BY 4.0, including academic/commercial use with attribution. Official code is separately Apache-2.0. This is a practical fallback but less wilderness-specific. |

WiSARD's paper describes 15,453 temporally synchronized RGB-thermal pairs,
YOLO-like normalized `class x_center y_center width height` labels (human class
0), and per-folder YAML metadata for terrain, time of day, human location,
season, and camera view. It reports a 60/20/20 baseline split, but does not
establish from the public paper that this split is flight/scene-disjoint.

Temporal synchronization is **not spatial registration**. The paper reports
that visible/thermal ORB matches are mostly erroneous and that cross-spectral
registration remains an open problem. Same-index resizing or same-cell feature
averaging is therefore prohibited unless release calibration/warps are found
and verified after acquisition.

## Required acquisition package

The controlled benchmark requires the full WiSARDv1 release, not only the
single-flight sample:

1. multimodal RGB and thermal image folders;
2. authoritative pair identifiers/timestamps, not inferred sort order;
3. modality-specific person label files and declared image coordinate frames;
4. collection-flight/location identifiers and all folder YAML metadata;
5. official split files if present;
6. camera intrinsics/extrinsics, rectification maps, homographies, or other
   provided alignment information, if any;
7. archive checksum and an explicit dataset license/terms file or written
   confirmation covering company-internship research.

If item 6 is absent, RGB-only and thermal-only detection remain possible, but
the requested spatial feature-mean Fusion arm remains blocked. It must not be
replaced silently by averaging unregistered features.

## Ingestion and integrity protocol

After explicit acquisition approval and sufficient disk space:

1. preserve and hash the archive; record byte size and release timestamp;
2. inventory every image, label, YAML file, split file, and calibration file;
3. build a pair table from authoritative IDs/timestamps and reject duplicates,
   missing partners, and ambiguous pairs;
4. decode all normalized boxes against their own modality dimensions and reject
   out-of-bounds or invalid labels;
5. visually review a deterministic 50-pair sample across flights/conditions;
6. test whether annotations are exhaustive enough to support FP/image;
7. quantify geometric registration on a shared reference grid. Feature-mean
   fusion proceeds only if a verified transform exists and median landmark
   reprojection error is at most half a 16 px feature cell (8 resized pixels),
   with the 95th percentile at most one cell (16 px);
8. save immutable `pairs.jsonl`, `integrity.json`, `alignment.csv`, and
   annotation-summary artifacts before feature extraction.

## Leakage-safe manifests

The split unit is an entire collection flight/location, never an individual
frame. Honor official split lists only after confirming they are group-based.
Otherwise use a deterministic seed (`20261103`) to assign whole groups to
60/20/20 TRAIN/VALID/TEST, approximately stratified by terrain, time of day,
season, canopy view, and person count. Consecutive frames and all paired
modalities remain in the same split. TEST stays unread until the protocol,
alignment method, heads, and thresholds are locked on TRAIN/VALID.

Planned manifests:

- `outputs/wisard/manifests/pairs_all.jsonl`
- `outputs/wisard/manifests/train_scene_groups.json`
- `outputs/wisard/manifests/validation_scene_groups.json`
- `outputs/wisard/manifests/test_scene_groups_locked.json`
- `outputs/wisard/manifests/leakage_report.json`

The single-flight sample may validate the adapter but cannot populate these
three benchmark splits.

## First matched benchmark

Reuse the already-tested AOS frozen-feature comparison pattern rather than
introducing a new architecture:

- frozen ForestPersons DINOv3 ViT-S/16 rank-4 q/v LoRA encoder;
- canonical model-specific normalization and short-side 672;
- 384-D patch features and the unchanged shared FCOS head;
- fresh, byte-identical head initialization for all arms;
- AdamW lr `3e-4`, weight decay `1e-4`, batch 1 / accumulation 4, seed
  `20261103`, and 10 matched epochs;
- unchanged focal, Smooth L1, centerness, decoding, top-300, and NMS settings.

Arms:

1. **RGB-only:** RGB features and RGB-reference boxes.
2. **Thermal-only:** grayscale thermal replicated to three channels. For a
   truly matched spatial comparison, predictions are transformed to the RGB
   reference frame using only verified release geometry.
3. **Mean fusion:** L2-normalized RGB and geometrically warped thermal feature
   maps averaged 0.5/0.5 before the same FCOS head. This arm is BLOCKED unless
   the alignment gate passes.

All heads use the same data groups, optimizer steps, initialization digest,
and training budget. Feature-cache size is estimated from the audited pair
count before caching; generation stops if projected storage leaves less than
20 GiB free. If full caching is unsafe, on-the-fly frozen extraction is the
only allowed alternative; resolution or architecture must not be changed to
make the cache fit.

VALID selects each arm's confidence threshold under FP/image <=0.425 and makes
the single predeclared model choice. TEST is evaluated once. Report AP,
AP50, AP75, AR@100, precision, recall, FP/image, paired recovered/lost people,
latency, and memory. WiSARD does not publish ForestPersons-style 20/40/70/100
visibility labels, so R20/R40 must not be fabricated; instead report verified
terrain, lighting, canopy-view, and human-location conditions. Use paired
bootstrap intervals grouped by flight/location where sample size permits.

GO requires mean fusion to improve either AP or AR@100 by at least 0.015
absolute, or recall by at least 0.02, over the stronger single modality while
maintaining FP/image <=0.425 and avoiding more than 0.02 recall loss in the
verified below-canopy subset. Failure of the alignment gate, FP-budget breach,
or no improvement is NO-GO.

## Expected outputs

- immutable acquisition/integrity/alignment records;
- paired and scene-grouped manifests plus leakage report;
- separate RGB, thermal, and mean-fusion feature/checkpoint directories;
- validation-selected operating points and one locked test result;
- JSON/CSV metrics, recall-FP curves, paired recovery/loss tables, per-condition
  metrics, latency/memory records, and real paired overlays;
- a final Phase 4 benchmark report clearly separating native-modality and
  reference-frame metrics.

## Decision and exact dependency

**BLOCKED.** The exact next dependency is approval and access for the full
WiSARDv1 Google Drive archive, at least 100 GiB working space or external
archive storage, explicit confirmation that the displayed license covers the
dataset in this company internship, and verified alignment metadata (or a
successful predeclared registration audit). No valid mean-fusion benchmark can
start from the current local files.

If WiSARD terms or geometry cannot be confirmed, request approval for the
official CC BY 4.0 RGBTDronePerson release and run the same ingestion gate
there rather than returning to AOS or inventing WiSARD alignment.
