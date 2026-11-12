# ETRI ForestPersonsIR authenticated access and feasibility audit

> **2026-11-10 status update:** The user reported that intended-use
> authorization for the LogXY research was confirmed. This was not
> independently verified. The bounded thermal-only experiment was subsequently
> completed; see `forestpersons_ir_thermal_baseline_2026-11-10.md`.

Date: 2026-11-10
Status: **ACCESS VERIFIED / DATA RELEASE INCOMPLETE / TRAINING BLOCKED BY LICENSE-USE CONFIRMATION**

Official source: <https://huggingface.co/datasets/etri/ForestPersonsIR>
Verified revision: `19ae63eadbaabf83e72ac499be3f9fb554f287a1`

## Access and license

The existing Hugging Face credentials authenticated successfully and can read
the gated repository. No credential value was printed or changed. Access is
under CC BY-NC-SA 4.0 plus the repository's additional terms. Commercial use
requires a separate ETRI license, and trained systems are restricted to
non-commercial use under the default grant. Repository access therefore does
**not** authorize company/commercial training; execution remains blocked until
the intended use is confirmed as permitted.

Only metadata, the 2.14 MB `annotations.zip`, README/license, and three tiny
representative images were fetched. The full dataset was not downloaded.

## Verified repository and schema

The COCO JSON declares 64,142 images and 79,990 annotations:

| split | declared images | annotations | declared sequences |
|---|---:|---:|---:|
| train | 44,857 | 59,715 | 60 |
| val | 7,094 | 7,151 | 12 |
| test | 12,191 | 13,124 | 14 |

Images are declared as 640×480 (57,193) or 640×512 (6,949). The actual schema
does not have separate pose/visibility annotation fields. Instead, category IDs
encode the cross-product of `standing`, `sitting`, or `lying` with visibility
`20`, `40`, `70`, or `100`; an unused `unknown_0` category is also declared.
There is no 60/80 visibility and no walking pose. Thirty-eight annotations use
the undeclared string category `face`, and 20 train boxes have zero width and
height. These require explicit filtering rather than silent remapping.

The image-level metadata contains only `season=summer`, blank weather/time and
`density=low_density` where populated. No winter images or structured location
IDs are provided. Split directory IDs are sequence-disjoint (zero exact
sequence or filename overlap), but physical scene independence cannot be
verified from the available metadata.

## Critical release inconsistency and modality audit

The repository currently exposes only **16,255 JPEGs / 578.7 MB**, all referenced
by the JSON, leaving **47,887 declared images absent**:

| split | present JPEGs | missing declared JPEGs |
|---|---:|---:|
| train | 10,207 | 34,650 |
| val | 2,071 | 5,023 |
| test | 3,977 | 8,214 |

The present files mix modalities. JSON rows with no camera value and populated
summer metadata are grayscale thermal content stored as three equal RGB
channels; rows labelled `econ Systems See3CAM camera` are ordinary RGB content.
Representative downloads confirmed both cases and their declared dimensions.

The usable present thermal subset is:

| split | thermal images | sequences | valid person boxes | visibility 20/40/70/100 |
|---|---:|---:|---:|---:|
| train | 6,583 | 13 | 12,808 | 2,859 / 6,868 / 1,157 / 1,924 |
| val | 1,388 | 3 | 1,392 | 488 / 743 / 76 / 85 |
| test | 1,376 | 3 | 1,577 | 298 / 591 / 237 / 451 |

The present thermal subset has standing and lying annotations only; it contains
no sitting examples. Eight zero-area train boxes were excluded from the valid
thermal count.

## RGB–IR pairing verdict

**No aligned RGB/IR pairing is verified.** The repository contains RGB and IR
sequences but provides no pair ID, timestamp correspondence, calibration,
registration transform, or paired filename mapping. Exact relative filenames
do not overlap the preserved local RGB ForestPersons images. Twenty-four broad
sequence names overlap, but this is not evidence of frame correspondence.
ForestPersonsIR therefore supports a thermal-only experiment, not RGB–IR
fusion.

## Minimum bounded baseline payload

After license-use approval, the smallest defensible pilot is:

- `annotations.zip` (2.14 MB compressed);
- 400 deterministic thermal train images from sequence-grouped train sequences;
- 100 calibration images from different train sequences;
- 600 locked val images drawn from the three present thermal val sequences.

At current image sizes this is roughly 60–70 MB, excluding already-local model
weights. The manifest must enforce disjoint sequence directories, filter the
eight invalid boxes if encountered, preserve category-derived pose/visibility,
and state that sitting performance is not measurable. No download or training
has been authorized by this audit.
