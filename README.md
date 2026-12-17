![Aerial RGB canopy, separate thermal observation and RGB-supported detections from AOS](assets/showcase/hero/canopy.jpg)

# Human Detection Under Dense Vegetation from Aerial Imagery

**DINOv3 · RGB–Thermal Imaging · Airborne Optical Sectioning · Geometric Multi-View Fusion · UAV Search & Rescue**

How much of a person must a camera see to find them under trees? LogXY starts with individual forest images, then asks what another sensor, a new viewpoint or a shorter capture interval can recover. The common constraint is the number of false alerts a search team would need to review.

[![Watch the 72-second overview of the datasets, detectors, fusion and simulation](assets/showcase/video_previews/overview.png)](assets/showcase/video_previews/overview.mp4)

[Watch or download the captioned overview · 72 s](https://raw.githubusercontent.com/canberkandemir/forest-drones/main/assets/showcase/video_previews/overview.mp4) · [Visual gallery](docs/showcase/README.md) · [Image credits](docs/showcase/ASSET_ATTRIBUTION.md)

## Key findings

* **Visibility matters.** On ForestPersons, YOLO11s recall at IoU 0.50 fell from 98.43% for fully visible people to 78.59% in the 20% visibility group.
* **The preferred thermal model changes with the task.** LoRA FCOS found 599 of 600 people on ForestPersonsIR. On calibrated AOS views, a pseudo-mask decoder provided the strongest thermal consensus.
* **Timing matters for motion.** In six simulated scenes, synchronized thermal views recovered ten more targets than a sequential sweep. The real AOS evaluation addresses static scenes.

**Contents** · [Data](#research-problem-and-datasets) · [RGB](#rgb-detection) · [Infrared](#thermal-detection) · [Geometry](#airborne-optical-sectioning) · [Fusion](#combined-multi-view-and-multimodal-detection) · [Architecture](#system-architecture) · [Benchmarks](#selected-profiles-and-benchmark-results) · [Simulation](#simulation-and-drone-swarms) · [Limits](#camera-compatibility-and-limitations) · [Setup](#installation) · [References](#selected-references)

## Research problem and datasets

Branches can hide most of a person. A partly visible coat can provide a useful clue, while an unattended coat can generate an expensive search alert. The evaluation separates human detection, localization, object confusion and the question of whether an area was observable at all.

| Collection | Question | Evaluation unit |
|---|---|---|
| [ForestPersons](docs/showcase/rgb_detection.md) | How do pose and visibility affect RGB boxes? | 1,200 holdout images |
| [ForestPersonsIR](docs/showcase/thermal_detection.md) | What does thermal contrast add? | 600 validation images |
| [ForestBelongings](docs/showcase/rgb_detection.md#distractors) | Which items overlap person alerts? | 4,486 validation images |
| [AOS](docs/showcase/aos_multiview.md) | Can a second angle reveal a hidden person? | 30 positive and 10 empty references |
| [Forest simulator](docs/showcase/drone_swarm.md) | How do motion, scale and synchronization interact? | Matched synthetic worlds |

RGB and infrared ForestPersons collections are separate evaluations. Public galleries use aggregate graphics for the three ETRI collections. The photographs above come from [AOS](https://zenodo.org/records/4024677) and show separate examples.

**Reading the tables** · R25 and R50 are recall at intersection over union (IoU) of 0.25 and 0.50. FP25 and FP50 count unmatched predictions per image at the same criterion and locked score cutoff. AP measures precision across ranked detections at the indicated IoU. FROC25 gives ranked recall at **0.425 FP/image** and IoU 0.25. A ranked result and an operating point answer different questions.

## RGB detection

![ForestPersons recall across four visibility groups](assets/showcase/rgb/visibility.svg)

On ForestPersons holdout1200, **YOLO11s** is the standalone choice. The DINOv3 Full-MVR detectors combine features from several backbone depths and scales within each frame. The LoRA-adapted DINOv3 backbone with FCOS supplies RGB boxes for multimodal work.

| Method | R50 | AP50 | AP75 | FP50 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11s | 90.62% | 90.27% | 62.47% | 0.337 |
| Frozen FCOS | 83.71% | 81.33% | 27.41% | 0.375 |
| LoRA FCOS | 83.92% | 81.99% | 26.57% | 0.393 |
| Selective fusion | 91.85% | 87.62% | 60.88% | 0.353 |

The final row uses the archived independent1200 evaluation of selective rule B. Compared with YOLO alone, it found 18 additional people at the cost of 20 extra false positives. Ranked AP and average recall declined. [Pose, visibility and detector gallery](docs/showcase/rgb_detection.md)

### ForestBelongings

![Candidate overlaps with personal items](assets/showcase/benchmarks/belongings.svg)

Clothing accounts for 479 of 817 YOLO review candidates. An item can still be worn by a person, and person labels are sparse. Counting every overlap as a false alarm would overstate the evidence.

## Thermal detection

![ForestPersonsIR comparison of recall, precise localization and false alarms](assets/showcase/thermal/detectors.svg)

ForestPersonsIR val600 uses 100 separate calibration images. Numbers after model names denote training images. The DINOv3 Full-MVR FCOS models and Dino U-Net decoders use different training budgets and supervision.

| Method | R25 | R50 | AP50 | AP75 | FP25 | FP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA FCOS · 3000 | 99.83% | 99.83% | 98.09% | 60.95% | 0.365 | 0.365 |
| Frozen FCOS · 3000 | 99.83% | 99.83% | 98.08% | 54.61% | 0.232 | 0.232 |
| YOLO11s · 1000 | 99.50% | 99.33% | 98.65% | 94.35% | 0.480 | 0.482 |
| Box mask · 400 | 99.83% | 98.17% | 97.40% | 39.71% | 0.207 | 0.223 |
| Pseudo mask · 400 | 99.17% | 95.50% | 92.37% | 79.38% | 0.270 | 0.307 |

Both 3,000-image FCOS models recover **599/600 at each IoU**. The original evaluation records support both labels. LoRA is the conventional thermal choice for its higher AP75 among these two. Frozen FCOS reduces alarms. YOLO11s has high AP75 but exceeds the budget at its locked cutoff. [Metric audit and mask gallery](docs/showcase/thermal_detection.md)

## Airborne optical sectioning

![O3 registered visible view, raw thermal reference, project thermal integral and geometric box consensus](assets/showcase/aos/observations.jpg)

Different angles expose different canopy gaps. Airborne optical sectioning (AOS) aligns observations on a reference plane. Thermal cameras still need a clear line of sight. Areas hidden in every view remain unknown.

The LogXY integral combines **pixels**. The selected geometric method projects and combines **boxes** from 16 views. The two paths share a scene and differ in how they use it. [See the projection sequence](docs/showcase/aos_multiview.md)

| Thermal model | FROC25 at 0.425 |
| --- | ---: |
| Dino U-Net pseudo mask | 99.48% |
| YOLO11s | 40.63% |
| Frozen Full-MVR FCOS | 19.79% |
| LoRA Full-MVR FCOS | 8.85% |

DINOv3 with the **Dino U-Net pseudo-mask decoder** leads this matched thermal geometry comparison. Its dense FP32 output preserves evidence for connected components before geometric fusion.

## RGB–thermal fusion

![O3 RGB integral detections, thermal consensus and subsequent coordinate refinement](assets/showcase/fusion/boxes.jpg)

A registered DINOv3 LoRA FCOS stream can add candidates missed by thermal consensus or adjust box coordinates. Gold shows an archived **post-consensus** adjustment. The maximum-localization method below applies RGB refinement **before** consensus. [Compare the orders](docs/showcase/multimodal_fusion.md)

## Combined multi-view and multimodal detection

| Method | R25 | AP50 | FROC25 | FP25 |
| --- | ---: | ---: | ---: | ---: |
| Single thermal | 83.52% | 32.64% | 82.29% | 0.367 |
| Thermal consensus | 97.50% | 31.43% | 99.48% | 0.333 |
| RGB rescue | 98.83% | 55.58% | 99.48% | 0.333 |
| Weighted fusion | 98.83% | 58.47% | 99.48% | 0.400 |
| Refine first | 95.41% | 90.80% | 96.88% | 0.467 |

Six leave-one-scene-out folds separate calibration and evaluation. R25 and FP25 are positive-scene means. AP50 and FROC25 pool ranked predictions across 192 repeated annotations. Empty views are audited separately.

* **Maximum recall** uses thermal consensus followed by RGB rescue. Alignment-tolerant weighted boxes fusion (WBF) ties its R25 with more false alarms. The six historical rescue cutoffs were not retained, limiting exact replay.
* **Maximum localization** refines boxes per view before geometric consensus. Its 90.80% AP50 comes with **0.467 FP/image**, above the 0.425 budget at the frozen operating point.

## System architecture

![Conditional pathways from sensor inputs through detectors, geometry, motion and observation states](assets/showcase/architecture/system.svg)

Choose a path for the available sensors and geometry. Keep a detection, an observed area without a detection, an unobserved or occluded area, and a geometrically unreliable observation distinct. [Six detailed diagrams and 20 routing decisions](docs/showcase/architecture.md)

## Selected profiles and benchmark results

| Evidence | Selected path | Outcome |
|---|---|---|
| ForestPersons | YOLO11s | R50 90.62% |
| ForestPersonsIR | LoRA FCOS | R50 99.83% |
| ForestBelongings | YOLO overlap audit | 817 review candidates |
| AOS thermal | Pseudo masks + consensus | FROC25 99.48% |
| AOS recall | RGB rescue | R25 98.83% |
| AOS localization | Refine first | AP50 90.80%, over budget |
| Simulated motion | Synchronized WBF | R25 77.78% |
| Simulated small targets | Tiled rescue | R25 62.96% |
| Simulated tracks | Thermal + Kalman | Observed IDF1 76.51% |

[All 30 profiles](docs/showcase/model_zoo.md) · [Benchmark sources and definitions](docs/showcase/benchmark_results.md)

### Anomaly detection and segmentation

Continuous thermal RX anomaly scores with synthetic aperture imaging serve as a diagnostic. A hot region alone cannot establish identity. Dino U-Net instead learns foreground probabilities from box masks or pseudo masks. Connected components turn those maps into candidate boxes.

### Small-object detection

In nine simulated high-altitude or wide-field scenes, 2 × 2 slicing raised rescue R25 from zero to 62.96%. Tiled thermal consensus alone reached 74.07% but generated 2.444 FP/image. [Inspect the trade-off](assets/showcase/simulation/tiles.svg)

## Simulation and drone swarms

**Synthetic simulation only** · Six matched moving-person scenes, 18 target instances at 1.2 m/s. No physical swarm validation.

![Sequential versus simultaneous acquisition in the simulator](assets/showcase/animations/swarm.gif)

| Method | R25 | AP50 | FP25 |
| --- | ---: | ---: | ---: |
| Sequential thermal | 16.67% | 0.24% | 3.500 |
| Sync thermal | 72.22% | 19.14% | 0.000 |
| Sync WBF | 77.78% | 37.55% | 0.000 |
| Sync refinement | 72.22% | 77.23% | 0.000 |

A moving person can occupy several projected positions during a sweep. Of 18 targets, sequential thermal fusion found three and produced 21 possible motion ghosts. Synchronized thermal fusion found 13 with zero false positives in this slice. At a shared instant the ghost rule has no later positions to match. [Simulation protocol](docs/showcase/drone_swarm.md)

### Moving-person detection and tracking

When synchronized capture is unavailable, the short-window fallback uses four frames. Over two simulated ten-frame episodes, thermal consensus with Kalman tracking reached 76.51% observed IDF1 and RGB rescue with ByteTrack-inspired association reached 76.17%. The detector streams differ and the sample is too small to rank trackers.

## Camera compatibility and limitations

L-BLAST 1000 visible imagery requires compatible decoding and calibration. Thermal fusion needs a separate registered infrared stream. A reference-plane error can erase the geometric gain. Dense canopy and low thermal contrast also produced failures in simulation. [Camera study](docs/reports/mr27b_camera_compatibility_2026-12-13.md) · [Negative findings and limits](docs/showcase/limitations.md)

## Repository structure

[Model and evaluation code](src/forestpersons/) · [Experiment scripts](scripts/) · [Profile configurations](configs/final_selection/) · [Tests](tests/) · [Benchmark exports](docs/benchmarks/) · [Repository map](docs/REPOSITORY_MAP.md)

## Installation

Use native Apple Silicon Python 3.13 for the original MPS environment. See [installation notes](docs/INSTALLATION.md) for alternatives.

```bash
git clone https://github.com/canberkandemir/forest-drones.git
cd forest-drones
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mps.txt -r requirements-dev.txt
export PYTHONPATH="$PWD/src:$PWD"
python scripts/logxy_validate.py environment --device mps
```

### Quick start

Inspect the selected thermal-primary profile and check the published exhibits without downloading images or weights.

```bash
python -m json.tool configs/final_selection/rescue.json
python -m pytest -q tests/test_showcase.py
```

### Checkpoints, data and reproducibility

The [model zoo](docs/showcase/model_zoo.md) maps profiles to 11 verified external checkpoints. Obtain authorized data and weights separately. [Reproduction instructions](docs/showcase/reproducibility.md) cover standalone inference, geometric fusion, simulation and archive verification.

### W&B experiment tracking

Research runs require online Weights & Biases tracking. Authenticate privately and set your project and entity. Keep credentials, raw predictions, images and weights outside Git. The documentation checks above need no tracking run.

## Research documentation

[Gallery](docs/showcase/README.md) · [Dataset guide](docs/DATASETS.md) · [Checkpoints](docs/CHECKPOINTS.md) · [Installation](docs/INSTALLATION.md) · [Repository map](docs/REPOSITORY_MAP.md) · [Claude Code skill](.claude/skills/logxy-cluster/SKILL.md) · [Experiment registry](docs/experiment_registry/experiments.csv) · [Benchmark consolidation](docs/reports/mr13_final_benchmark_consolidation_2026-12-13.md) · [Model selection](docs/reports/final_model_pipeline_selection_2026-12-13.md) · [Evidence map](docs/report_preparation/README.md) · [Technical report record](reports/technical/README.md) · [Scientific review](reports/review/README.md) · [Presentation record](reports/presentation/README.md) · [W&B & benchmark delivery](reports/wandb_delivery/README.md) · [Delivery package record](reports/delivery/README.md)

## Selected references

1. [DINOv3](https://openreview.net/forum?id=2NlGyqNjns)
2. [FCOS](https://doi.org/10.1109/iccv.2019.00972)
3. [LoRA](https://openreview.net/forum?id=nZeVKeeFYf9)
4. [U-Net](https://doi.org/10.1007/978-3-319-24574-4_28)
5. [Dino U-Net](https://doi.org/10.1007/978-3-032-38082-1_10)
6. [DINO-MVR](https://arxiv.org/abs/2605.07221)
7. [ForestPersons paper](https://openreview.net/forum?id=ZC2N9q8USm)
8. [ForestPersons](https://huggingface.co/datasets/etri/ForestPersons)
9. [ForestPersonsIR](https://huggingface.co/datasets/etri/ForestPersonsIR)
10. [ForestBelongings](https://huggingface.co/datasets/etri/ForestBelongings)
11. [Search and rescue with AOS](https://doi.org/10.1038/s42256-020-00261-3)
12. [Autonomous SAR](https://doi.org/10.1126/scirobotics.abg1188)
13. [Weighted boxes fusion](https://doi.org/10.1016/j.imavis.2021.104117)
14. [SAHI](https://doi.org/10.1109/icip46576.2022.9897990)
15. [ByteTrack](https://doi.org/10.1007/978-3-031-20047-2_1)

[Source details](docs/showcase/references.md) · [Full bibliography](docs/literature/references.bib)

## Acknowledgements

Thanks to the ETRI dataset teams, the JKU airborne optical sectioning researchers and the authors of the open research tools used here. AOS imagery by David C. Schedl, Indrajit Kurmi and Oliver Bimber, adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Credits and changes](docs/showcase/ASSET_ATTRIBUTION.md)
