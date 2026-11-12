# ETRI ForestBelongings authenticated access and feasibility audit

Date: 2026-11-10
Status: **ACCESS AND SCHEMA VERIFIED / EXECUTION BLOCKED BY LICENSE-USE CONFIRMATION**

Official source: <https://huggingface.co/datasets/etri/ForestBelongings>
Verified revision: `380f4c82be633135bd73dcc477efa928d5738842`

## Access and license

The existing Hugging Face credentials authenticated successfully and can read
the gated repository. No credential value was printed or changed. The dataset
is CC BY-NC-SA 4.0 with additional repository terms; default access is limited
to non-commercial research and trained systems are restricted to
non-commercial use. Company/commercial use requires a separate ETRI license.
Technical access is therefore confirmed, but experiments remain blocked until
the intended use is confirmed as permitted.

Only repository metadata, README/license and the four annotation JSON files
were fetched. No image payload was downloaded.

## Verified schema and contents

ForestBelongings is RGB-only COCO detection data, not an IR or paired RGB–IR
dataset. Actual JSON keys are standard image ID/file name/width/height and
annotation ID/image ID/category ID/`[x,y,w,h]` box/area/iscrowd. There are no
structured pose, visibility, season or environment fields. Dates, terrain,
AM/PM and spot-like descriptors appear only in sequence directory names.

| split | sequences | images | all boxes | scored boxes | image payload |
|---|---:|---:|---:|---:|---:|
| train | 177 | 22,984 | 28,238 | 27,802 | 8.19 GB |
| val | 35 | 4,486 | 6,399 | 6,225 | 1.38 GB |
| test | 38 | 4,427 | 5,890 | 5,804 | 1.31 GB |

Dimensions are 1920×1080 (27,663 images) and 1280×720 (4,234). Categories are
`person`, `clothes`, `hat`, `gloves`, `bag`, `shoes`, and `etc`. Scored category
totals match the official card: 254 person and 39,577 belongings boxes. The 696
`iscrowd=1` boxes are annotated ignore regions and must not be scored as normal
objects. No invalid image references or non-positive boxes were found.

## Split/leakage assessment

Exact sequence-directory and filename overlap is zero across train/val/test.
This verifies sequence-ID separation. It does not prove physical scene
independence. In particular, the descriptor
`20260204_Valley_AM_Team1_EO_Belongings_Spot1` occurs under two train sequence
IDs and two validation sequence IDs. Broader 2023 descriptors also recur across
splits. Images were not downloaded for hash/near-duplicate testing, so the
official claim that same-location sequences stay in one split remains
unverified and this potential scene leakage must be resolved before claiming a
scene-independent benchmark.

## Minimum bounded false-positive audit payload

The scientifically clean minimum for the prepared cross-dataset attribution is
the complete official validation slice:

- `annotations/val.json` (1.84 MB);
- all 4,486 validation JPEGs (about 1.38 GB, 35 sequences);
- existing unchanged YOLO11s and Frozen Full-MVR detector checkpoints.

Using all validation sequences avoids selecting only frames known to contain a
particular belonging or person. Predictions unmatched to person boxes can then
be attributed mutually exclusively to belongings, ignore regions, or other
background. This is a false-positive attribution study, not multiclass
training. Pose-, visibility-, and season-conditioned metrics are unavailable
because the JSON does not contain those fields. No image download or inference
has been authorized by this audit.
