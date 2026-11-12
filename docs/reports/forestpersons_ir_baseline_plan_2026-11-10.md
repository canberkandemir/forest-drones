# ForestPersonsIR thermal-only baseline plan

> **Execution update (2026-11-10):** The user reported intended-use
> authorization, and this bounded plan has been executed. Results and exact
> provenance are recorded in `forestpersons_ir_thermal_baseline_2026-11-10.md`.

Date: 2026-11-10
Status: **PREPARED; access/schema verified, execution blocked by license-use confirmation**

## Pre-execution gates

1. Confirm that the intended company/internship use is permitted by the
   non-commercial grant, or obtain a separate ETRI license.
2. Restrict manifests to repository-present rows with `camera=null` and verify
   that every selected JPEG is grayscale content despite RGB storage.
3. Filter undeclared string `face` annotations and non-positive boxes; preserve
   category-derived pose/visibility labels without remapping.
4. Preserve official test as locked. Derive calibration from training sequences,
   never test or holdout data.

## Bounded experiment

Start with a deterministic, sequence-separated subset (proposed: 400 train,
100 train-derived calibration, up to 600 official validation) before full-scale
training. Compare two thermal-only arms under matched images and budget:

1. YOLO11s initialized from the existing RGB-pretrained weights and fine-tuned
   in-domain; label this transfer, not a native thermal pretrained baseline.
2. Frozen DINOv3 ViT-S/16 + Full-MVR + FCOS with the head trained in-domain.

The present thermal files are grayscale content stored as three equal RGB
channels. Validate equality, decode one intensity channel, repeat it to three
channels, and then use the existing DINOv3 image processor. Channel repetition
preserves the pretrained interface but does not create RGB information.
Histogram normalization or contrast enhancement is excluded from the first
comparison unless predeclared and identically applied.

Use the official one-class `person` definition, identical resize/box transforms,
seed and image exposure. Report AP/AP50/AP75, AR@100, recall, precision,
R20/R40/R70/R100, pose recall, FP/image and latency. Select confidence only on
train-derived calibration with the existing ~0.425 FP/image target. Report
season/environment groups only if informative fields exist. The present
thermal subset is summer-only and contains standing/lying but no sitting.

## Compute estimate

On the M4/16 GB, a train400 two-epoch bounded run is expected to be hours, not
minutes. Frozen cached-feature training reduces repeated backbone cost but cache
storage must be estimated from delivered dimensions first. Full official-scale
training is not authorized by this plan.

GO to a larger run only if both the data gate is valid and at least one arm
produces non-trivial AP/recall while respecting the FP budget. This report does
not authorize download or training. The machine-readable prepared protocol is
`configs/forestpersons_ir_bounded_baseline_20261110.json`; executable manifests
and commands remain blocked by license-use confirmation.
