# Phase 12: web-pretrained versus satellite-pretrained DINOv3

Date: 2026-11-19
Status: **COMPLETED bounded RGB comparison**

## Research question and boundary

This phase asks whether satellite pretraining transfers better than web
pretraining to ForestPersons RGB person detection, especially at visibility
20 and 40. It preserves frozen DINOv3, Full-MVR and FCOS. It does not begin
optimization, deployment or a thermal extension.

The canonical project backbone remains
`facebook/dinov3-vits16-pretrain-lvd1689m`: ViT-S/16, 384 channels, 12 blocks,
six heads, four register tokens and ImageNet normalization. Its locally cached
weight SHA-256 is
`4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d`.
The canonical Full-MVR reads one-based blocks 3/6/9 and the normalized final
block 12.

## Official checkpoint inventory

Meta's official DINOv3 release lists SAT-493M backbones only for ViT-L/16 and
ViT-7B/16. No official satellite ViT-S/16 checkpoint was found. The official
repository also specifies different SAT-493M normalization.

Primary references: [Meta DINOv3 README](https://github.com/facebookresearch/dinov3/blob/main/README.md),
[official backbone definitions](https://github.com/facebookresearch/dinov3/blob/main/dinov3/hub/backbones.py),
and the [official satellite ViT-L Hugging Face repository](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m).
Weights remain subject to the DINOv3 license and gated access terms; this
experiment used already-authorized local copies and made no download.

| Pretraining | Model | Local | Architecture | Normalization |
| --- | --- | --- | --- | --- |
| LVD-1689M web | `facebook/dinov3-vits16-pretrain-lvd1689m` | yes | S/16, 384d, 12 blocks | ImageNet |
| SAT-493M satellite | ViT-S/16 | **unavailable** | no official matched model | n/a |
| LVD-1689M web | `facebook/dinov3-vitl16-pretrain-lvd1689m` | yes | L/16, 1024d, 24 blocks, 16 heads | `[.485,.456,.406]` / `[.229,.224,.225]` |
| SAT-493M satellite | `facebook/dinov3-vitl16-pretrain-sat493m` | yes | L/16, 1024d, 24 blocks, 16 heads | `[.430,.411,.296]` / `[.213,.156,.143]` |
| SAT-493M satellite | ViT-7B/16 | not local / impractical | 6.7B parameters | satellite-specific |

The two local ViT-L files have identical size (1,212,559,808 bytes) but
different hashes: web
`dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179`,
satellite
`4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698`.

## Controlled experiment

Because no satellite ViT-S exists, the new experiment is architecture-matched
**within ViT-L/16**, but cross-architecture relative to the canonical ViT-S
system. Both arms used frozen local backbones, checkpoint-specific
normalization, blocks 6/12/18/final-24, the same 1,682,022-parameter Full-MVR
+ FCOS head, identical freshly seeded head weights, train400, two epochs,
short-side 336, AdamW (`3e-4`, weight decay `1e-4`) and seed 20261119.

The manifests are unchanged historical subsets:

| Split | Images | GT | Visibility 20/40/70/100 | Pose lying/sitting/standing | SHA-256 |
| --- | ---: | ---: | --- | --- | --- |
| train400 | 400 | 524 | 114/119/131/160 | 166/285/73 | `c8ea7511...ca9c` |
| calibration200 | 200 | 252 | 61/58/65/68 | 51/164/37 | `6de112fb...091e` |
| val600 | 600 | 749 | 174/170/193/212 | 170/488/91 | `06a6d72d...5ed4` |

There is no filename overlap. Train scenes do not overlap calibration or
validation scenes, but calibration200 and val600 share 52 scene-folder IDs.
They are image-disjoint, not scene-disjoint. Thresholds were selected only on
calibration200 for at most 0.425 FP/image; val600 was then evaluated once.

## Frozen-backbone results

| Model | AP | AP50 | AP75 | AR@100 | Recall | Precision | R20 | R40 | FP/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Web ViT-L | **0.1736** | **0.5307** | **0.0450** | **0.3280** | **0.5541** | **0.6640** | **0.3103** | **0.4529** | **0.3500** |
| Satellite ViT-L | 0.0738 | 0.2807 | 0.0084 | 0.2450 | 0.3017 | 0.4660 | 0.1494 | 0.2000 | 0.4317 |

Web used threshold 0.48. Satellite used 0.55. Satellite satisfied the budget
on calibration200 (0.415 FP/image) but transferred to 0.4317 on val600, a
small budget overshoot. AP metrics are threshold-independent ranked metrics.

The result is consistent with the earlier completed matched LoRA + single-
scale FCOS train400 pilot: web/satellite AP 0.1409/0.0656, AP75
0.0332/0.0085, recall 0.4379/0.3057 and R20 0.2586/0.1322. That historical
experiment used a different head and LoRA rank 4, predates mandatory W&B and
must not be merged with the new frozen Full-MVR row.

## Pose and visibility

At the fixed calibration-selected thresholds, web was stronger for every
supported val600 pose:

| Pose | GT | Web recall | Satellite recall |
| --- | ---: | ---: | ---: |
| Lying | 170 | 0.6471 | 0.4294 |
| Sitting | 488 | 0.5266 | 0.2807 |
| Standing | 91 | 0.5275 | 0.1758 |

Only lying, sitting and standing are present; no walking label is inferred.
Satellite pretraining did not improve visibility 20 or 40 in this bounded
setting. Pose estimates are descriptive and confounded by visibility, scene
and scale.

## Feature representation analysis

A fixed post-hoc analysis used the first 100 val-manifest images without
selection or tuning. Ninety-seven had at least one patch center inside a GT
box. For each normalized layer grid, patch-center foreground and remaining
background centroids were compared. No descriptors or images were uploaded.

| Layer | Web cosine distance | Satellite cosine distance | Web centroid L2 | Satellite centroid L2 |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 0.0955 | 0.0849 | 0.3838 | 0.3570 |
| 12 | 0.2452 | 0.0857 | 0.5811 | 0.3755 |
| 18 | 0.4326 | 0.0957 | 0.6920 | 0.3922 |
| 24 | 0.4533 | 0.2496 | 0.7516 | 0.5820 |

The deeper web features show greater person/background centroid separation,
which is consistent with the detector gap. This is an aggregate association,
not a causal explanation or a localization metric. Patch-center labeling is
coarse for small and occluded people.

## Runtime, memory and W&B

| Model | Train time | Final loss | Val latency | Peak MPS driver memory |
| --- | ---: | ---: | ---: | ---: |
| Web ViT-L | 315.40 s | 0.8254 | 356.16 ms/image | 2.27 GiB |
| Satellite ViT-L | 312.58 s | 0.8694 | 349.65 ms/image | 2.27 GiB |

Successful online W&B runs (project `logxy`, group
`phase12_satellite_vs_web_dinov3`) are:

- web training `qh9fj9by`; web evaluation `onr21vwo`;
- satellite training `tgwe5a16`; satellite evaluation `tpxiv2vm`;
- pose/representation analysis `utnnko4s`.

An earlier web attempt `jo7o5pzm` stopped before its first optimizer step when
an inference tensor reached the trainable head. It produced no checkpoint or
metric and is preserved as a failed diagnostic. The extractor output is now
cloned outside inference mode, with a regression test. All accepted W&B runs
uploaded zero media and zero artifacts.

## Reproducibility and validation

Local outputs are under
`$LOGXY_ARTIFACT_ROOT/outputs/phase12_satellite_vs_web_dinov3_20261119`.
The 6.4 MiB head checkpoints and aggregate local analysis JSON are excluded
from Git; code, config, hashes and benchmark metrics are versioned.

Focused Phase 12 tests passed (7/7). The complete maintained `tests/` suite
passed with **494 passed, 3 skipped**. Python compilation, JSON validation,
registry CSV parsing, checkpoint hashes and `git diff --check` passed. A broad
repository-root pytest collection remains unsupported in this environment
because vendored DEIMv2 tests require `tensorboard` and two legacy root scripts
require `ultralytics`; neither dependency was installed for this phase.

## LoRA and thermal extension

No new LoRA run was launched. A matched ViT-L LoRA comparison already exists,
and repeating it would add cost without resolving the missing ViT-S satellite
control. The primary RGB evidence also gives no experimental basis for a new
thermal satellite-pretraining project, so the optional thermal extension is
unexecuted.

## Conclusions and limitations

Two independently configured matched ViT-L train400 pilots—historical LoRA
single-scale and new frozen Full-MVR—both favor web pretraining on the same
ForestPersons development domain. The new satellite arm is lower on AP,
AP75, AR@100, overall recall, every visibility group and every supported pose.

This does not establish that satellite pretraining is generally inferior.
The run is short, single-seed, train400 and short-side 336; calibration and
validation are not scene-disjoint; the result cannot isolate model-size
effects relative to the canonical ViT-S detector. A pure ViT-S pretraining
ablation remains externally blocked by the absent official SAT-493M ViT-S/16
checkpoint.

The evidence supports retaining the web-pretrained ViT-S reference for current
LogXY work. A future pretraining-only replication should wait for an official
architecture-matched satellite ViT-S/16 checkpoint, or use a larger compute
environment for a predeclared multi-seed ViT-L study. No optimization or
deployment work was started.
