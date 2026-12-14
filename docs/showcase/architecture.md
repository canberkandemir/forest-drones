# Choosing an operating profile

![Modular system](../../assets/showcase/architecture/system.svg)

[PNG version](../../assets/showcase/architecture/system.png)

## Routing matrix

| Condition | Profile | Requirement | Fallback |
| --- | --- | --- | --- |
| RGB only in source domain | rgb | Color image and compatible calibration | selective |
| Thermal only in source domain | thermal | Source-like sensor and contrast | thermal_quiet |
| Registered pair without multiple views | single | Usable thermal frame | rgb |
| Static calibrated thermal views | geometry | Validated depth, poses, timestamps and thermal response | single |
| Static calibrated pairs | rescue | Matched thermal views and same-plane RGB integral | weighted |
| Priority on accurate coordinates | localize | Per-view registration and verified plane | weighted |
| Unknown or missing geometry | single | Thermal frame present | rgb |
| Uncertain reference plane | single | Retain native frame coordinates | rgb |
| Registration unreliable | geometry | Thermal geometry independently valid | single |
| Moving synchronized pair | sync_weighted | Validated common exposure time and poses | sync_localize |
| Moving synchronized thermal | sync | Simultaneous thermal views | kalman |
| Sequential movement | short | Time-ordered short aperture and poses | mono_track |
| Unknown motion | single | Native frame | short |
| Small projected targets | tiles | Validated pixel scale and tile calibration | rescue |
| Dense vegetation | coverage | Pose and footprint model | geometry |
| Low thermal contrast | contrast | Aligned RGB and thermal with verified response | rgb |
| Missing RGB | geometry | Static calibrated thermal observations | single |
| Missing thermal | rgb | Source-compatible RGB | manual |
| Failed score calibration | manual | Preserve provenance and observed area | saai |
| Missing both streams | manual | None | none |

Read the [decision boundaries](../benchmarks/final_selection_20261213/final_pipeline_routing.csv) before using any fallback. Manual review cannot infer that an unseen area is clear. [Configuration keys](model_zoo.md) · [Evidence mapping](../report_preparation/final_architecture_evidence_mapping.csv)

## Visible detector

![Visible detector](../../assets/showcase/architecture/rgb.svg)

[PNG version](../../assets/showcase/architecture/rgb.png)

## Thermal detector

![Thermal detector](../../assets/showcase/architecture/thermal.svg)

[PNG version](../../assets/showcase/architecture/thermal.png)

## Maximum recall

![Maximum recall](../../assets/showcase/architecture/recall.svg)

[PNG version](../../assets/showcase/architecture/recall.png)

## Maximum localization

![Maximum localization](../../assets/showcase/architecture/localization.svg)

[PNG version](../../assets/showcase/architecture/localization.png)

## Motion

![Motion](../../assets/showcase/architecture/moving.svg)

[PNG version](../../assets/showcase/architecture/moving.png)

## Routing guide

![Routing guide](../../assets/showcase/architecture/routing.svg)

[PNG version](../../assets/showcase/architecture/routing.png)

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
