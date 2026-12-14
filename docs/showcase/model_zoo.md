# Model zoo · 30 operating profiles

Choose a configuration by input and objective. These JSON records describe archived experiments and their entry points. They do not execute routing. Reference denotes a selected path within a protocol. Components feed another method. Diagnostic and rejected profiles preserve failure evidence.

| Configuration | Method | Role | Weights |
| --- | --- | --- | --- |
| [rgb](../../configs/final_selection/rgb.json) | YOLO11s train5000 | reference | Y |
| [rgb_frozen](../../configs/final_selection/rgb_frozen.json) | DINOv3 frozen Full-MVR FCOS | comparator | F |
| [rgb_lora](../../configs/final_selection/rgb_lora.json) | DINOv3 LoRA Full-MVR FCOS | component | L |
| [selective](../../configs/final_selection/selective.json) | YOLO11s plus LoRA FCOS rule B | optional | Y S |
| [thermal](../../configs/final_selection/thermal.json) | DINOv3 LoRA Full-MVR FCOS 3000 | reference | T |
| [thermal_quiet](../../configs/final_selection/thermal_quiet.json) | DINOv3 frozen Full-MVR FCOS 3000 | alternative | Q |
| [thermal_compact](../../configs/final_selection/thermal_compact.json) | DINOv3 frozen Full-MVR FCOS 1000 | alternative | C |
| [thermal_lora1000](../../configs/final_selection/thermal_lora1000.json) | DINOv3 LoRA Full-MVR FCOS 1000 | alternative | A |
| [thermal_yolo](../../configs/final_selection/thermal_yolo.json) | Thermal YOLO11s 1000 | diagnostic | U |
| [box](../../configs/final_selection/box.json) | Dino U-Net box mask | alternative | B |
| [pseudo](../../configs/final_selection/pseudo.json) | Dino U-Net pseudo mask | component | P |
| [single](../../configs/final_selection/single.json) | Dino U-Net pseudo single view | fallback | P |
| [geometry](../../configs/final_selection/geometry.json) | Thermal geometric consensus | reference | P |
| [rescue](../../configs/final_selection/rescue.json) | Thermal consensus then RGB rescue | reference | P L |
| [weighted](../../configs/final_selection/weighted.json) | Alignment-tolerant weighted boxes | alternative | P L |
| [localize](../../configs/final_selection/localize.json) | RGB refinement then box consensus | conditional | P L |
| [tiles](../../configs/final_selection/tiles.json) | Tiled thermal consensus and RGB rescue | conditional | P L |
| [contrast](../../configs/final_selection/contrast.json) | Alignment-tolerant weighted boxes in heat | diagnostic | P L |
| [sync_weighted](../../configs/final_selection/sync_weighted.json) | Synchronized weighted boxes | conditional | P L |
| [sync](../../configs/final_selection/sync.json) | Synchronized thermal consensus | conditional | P |
| [sync_localize](../../configs/final_selection/sync_localize.json) | Synchronized per-view refinement | conditional | P L |
| [sync_rescue](../../configs/final_selection/sync_rescue.json) | Synchronized RGB rescue | alternative | P L |
| [sequential](../../configs/final_selection/sequential.json) | Sequential full aperture | reject | P |
| [short](../../configs/final_selection/short.json) | Four-frame thermal prefix | conditional | P |
| [kalman](../../configs/final_selection/kalman.json) | Thermal consensus and Kalman centers | conditional | P |
| [byte](../../configs/final_selection/byte.json) | RGB rescue and ByteTrack-inspired association | alternative | P L |
| [mono_track](../../configs/final_selection/mono_track.json) | Single thermal and ByteTrack-inspired association | fallback | P |
| [saai](../../configs/final_selection/saai.json) | Continuous hot thermal RX SAAI | diagnostic | none |
| [adaptive](../../configs/final_selection/adaptive.json) | Uncertainty-based viewpoint selection | diagnostic | P |
| [coverage](../../configs/final_selection/coverage.json) | Geometric coverage and baseline diversity | diagnostic | P |

## External checkpoint keys

| Key | Identifier | Training data | SHA-256 prefix |
| --- | --- | --- | --- |
| Y | rgb_yolo11s_train5000 | ForestPersons RGB | cf30fae2b6fc |
| F | rgb_frozen_full_mvr | ForestPersons RGB | 6843d1d519ad |
| L | rgb_lora_full_mvr | ForestPersons RGB | 67cca34f29ae |
| T | thermal_lora_full_mvr | ForestPersonsIR | 1c9b9d142676 |
| C | thermal_frozen_full_mvr | ForestPersonsIR | 62f8b89a78b3 |
| U | thermal_yolo11s | ForestPersonsIR | 92258ecd8701 |
| P | dino_unet_pseudo_16c7 | ForestPersonsIR | 2fede9b939e6 |
| B | dino_unet_box_16c7 | ForestPersonsIR | 4810e3633e01 |
| S | selective_b_fcos | ForestPersons RGB | 07f6c38b25f4 |
| Q | train3000_frozen | ForestPersonsIR | 78f64a49e3c1 |
| A | train1000_lora | ForestPersonsIR | d1e7c46dc4a2 |

Obtain authorized copies separately. Validate the **full** digest against the [checkpoint manifest](../benchmarks/final_selection_20261213/final_checkpoint_manifest.csv) before loading a trusted artifact. Download access is not guaranteed. [Calibration](../benchmarks/final_selection_20261213/final_calibration_manifest.csv) · [Routing](architecture.md) · [Reproduction](reproducibility.md)

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
