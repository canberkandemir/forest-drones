# Phase 3A Genuine Segmentation Dataset Research

Date: 2026-11-16
Status: **PREPARED / BLOCKED — no selected genuine-mask dataset is local**

## Scope and integrity gate

This audit searched the existing LogXY data roots and Downloads for the named
candidate datasets. No UAVid, Semantic Drone, PST900, MFNet, ISIC, DRIVE or
equivalent genuine-mask payload was found. ForestPersons and ForestPersonsIR
contain boxes, pose and visibility metadata but no verified masks, polygons or
RLE. Their previous rectangle-union U-Net targets remain weak supervision and
are not eligible for this benchmark.

No dataset, mask, weight or package was downloaded. No training or evaluation
was run, and no W&B run was created.

## Verified candidate matrix

| Priority | Dataset | Genuine masks and human definition | Scale / split | Conditions and limits | Access / license | Phase 3A verdict |
|---|---|---|---|---|---|---|
| RGB UAV | **UAVid2020** | Pixel-level semantic labels; `Human` is one of eight classes | 42 4K UAV video sequences: 20 train, 7 validation, 15 test | Urban UAV video; no verified pose, visibility or forest-occlusion labels; semantic masks do not identify person instances | [Official site](https://uavid.nl/); CC BY-NC-SA 4.0; train/val labels and test GT are available | **Selected UAV benchmark after acquisition and intended-use clearance** |
| RGB UAV | Semantic Drone Dataset | Pixel-accurate semantic labels; `person` is among the classes | 400 public training images and 200 private test images; 6000×4000 | Top-down urban imagery; private-test evaluation and no verified occlusion metadata; official page mentions thermal imagery but does not verify aligned thermal person masks | [TU Graz official page](https://ivc.tugraz.at/research-project/semantic-drone-dataset/); non-commercial conditions | Secondary candidate; not selected first |
| Thermal UAV | HIT-UAV | Thermal UAV **bounding boxes**, not pixel masks | UAV thermal detection dataset | Useful for detection only | [Official paper](https://arxiv.org/abs/2204.03245) | **Unsuitable for segmentation** |
| Thermal human | **PST900** | Pixel labels for background, fire extinguisher, backpack, hand drill and Rescue Randy (human surrogate) | 894 synchronized/calibrated RGB-thermal pairs; published resolution 1280×720; repository provides train/test organization | Subterranean emergency scenes, not UAV and not natural people; valid for thermal architecture/localization, not a forest-person benchmark | [Official repository](https://github.com/ShreyasSkandanS/pst900_thermal_rgb); data links exist, but the repository does not state a clear data license | **Selected thermal candidate, blocked on acquisition and license confirmation** |
| Thermal human | MFNet | Pixel semantic labels include `person`; aligned RGB-thermal four-channel imagery | 1,569 images (820 day, 749 night), 480×640 | Ground-level driving, not UAV; official repository exposes model/data conventions but license and definitive official split terms require confirmation | [Official implementation](https://github.com/haqishen/MFNet-pytorch) | Secondary candidate; governance gate remains |
| Thermal/RGB detection | RGBTDronePerson, ForestPersonsIR, LLVIP, KAIST | Bounding boxes only in the verified local/project protocols | Detection datasets | Cannot support genuine segmentation metrics | Existing LogXY audits | **Unsuitable for this phase** |
| Medical | **ISIC 2016 Task 1** | Expert lesion boundary masks: JPEG images with binary PNG masks | 900 train images/masks; 379 test images/masks; no official validation split | Independent architecture validation only; scientifically separate from human/UAV results | [Official challenge data](https://challenge.isic-archive.com/data/); CC-0 | **Selected compact architecture benchmark after acquisition** |
| Medical | ISIC 2018 Task 1 | Genuine lesion masks | 2,594 train plus validation/test; much larger payload | Valid but unnecessarily large for the first M4-bounded check | Official ISIC challenge | Deferred in favor of ISIC 2016 |

No verified thermal UAV dataset with genuine human pixel masks was identified.
Dataset descriptions that use the word “segmentation” were not accepted unless
the official resources demonstrated actual pixel masks.

## Selection and scientific boundaries

1. **UAVid2020** is the strongest verified UAV human-semantic benchmark. Its
   official sequence split provides the appropriate leakage boundary. It is an
   RGB urban benchmark, not a thermal or forest-occlusion benchmark.
2. **PST900** is the strongest compact thermal segmentation candidate found,
   but its “person” target is Rescue Randy and its environment is subterranean.
   It must be reported as a separate thermal architecture benchmark.
3. **ISIC 2016 Task 1** is a compact, openly licensed independent validation of
   U-Net implementation and boundary metrics. Its result says nothing directly
   about person detection.

Results must never be pooled across these datasets. UAVid human semantic IoU,
PST900 survivor-class metrics and ISIC lesion metrics are separate result
families. Optional segmentation-to-detection evaluation is prohibited unless
the selected source provides verified individual instance masks; connected
components from a semantic human class are not guaranteed to represent people
one-to-one.

## Apple M4 / MPS compatibility

The existing `OriginalUNet` uses standard PyTorch convolution, pooling and
upsampling operations that are MPS-compatible. PST900 and resized ISIC inputs
fit a bounded batch-size-1/2 workflow. UAVid and Semantic Drone native images
are 4K/24MP, so memory-safe training requires a documented crop/tiling protocol
whose split unit remains the source sequence/image. Native-resolution training
is not assumed feasible on 16 GB unified memory.

## Blockers and next acquisition gate

- No selected genuine-mask payload is local.
- UAVid is non-commercially licensed; intended use must be confirmed before
  acquisition/training.
- PST900’s official repository does not clearly grant a data license; obtain a
  definitive permission/license record first.
- ISIC 2016 is CC-0 and is the lowest-governance route to validate the U-Net,
  but this task did not authorize a download.

The minimum next action is to authorize and acquire **ISIC 2016 Task 1** train
and test images/masks from the official challenge, then run the strict manifest
validator before any training. UAVid should follow only after non-commercial
use is confirmed.
