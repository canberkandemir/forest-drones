# Image credits and publication review

[Per-file manifest with SHA-256 digests](asset_manifest.csv) · [Generation instructions](reproducibility.md)

## Real imagery

David C. Schedl, Indrajit Kurmi and Oliver Bimber, JKU, 2020. [Data: Search and Rescue with Airborne Optical Sectioning, v2](https://zenodo.org/records/4024677), [DOI 10.5281/zenodo.4024677](https://doi.org/10.5281/zenodo.4024677), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The license covers these source images and annotations. The creators have not endorsed the results.

Only training scenes O2 and O3 appear. Raw visible frames come from RAW_lowresRGB, O3/RGB_rect, DSC04234, DSC04239 and DSC04244. Thermal references and projected labels follow the same record. No other AOS record supplied pixels. Review found no recognizable faces, personal identifiers or embedded camera metadata in the public derivatives.

| Archived source under external outputs | Use and changes |
|---|---|
| `mr18c_aos_pose_correction/reconstructed_images` | O3 reference 00, R0_single_view and P_glv_N16_R35_mm. Project reconstruction and intensity scaling. |
| `mr25_geometric_multiview_detection/visualizations/07_qualitative_multiview_projection_and_fusion.png` | O2 reference 00 and neighboring thermal frame 20200108_152947, selected from the 3.5 m aperture. Cropped false-color thermal projection and consensus panels. |
| `mr28_multiview_multimodal/visualizations/01_mr25_vs_mr28_visual_overlays_and_rgb_integral.png` | O3 reference 00. Registered RGB, integral, thermal consensus and post-consensus overlays. |
| `mr30_aos_drone_swarm_simulation/visualizations/02_sequential_vs_synchronized_and_ghosts.png` | Entirely synthetic paired thermal crops. No official swarm dataset images. |

LogXY added registration, model overlays, panel selection, scaling, typography, captions and encoding. The hero combines different observations. The GIFs and overview use timed stills. No intervening observations or predicted boxes were generated. Detailed crop coordinates and frame order are in [media.py](media.py). The diagrams and statistical graphics are original renderings of [selection records](../benchmarks/final_selection_20261213/) and the source exports named in the manifest.

## Local review only

The [ForestPersons](https://huggingface.co/datasets/etri/ForestPersons), [ForestPersonsIR](https://huggingface.co/datasets/etri/ForestPersonsIR) and [ForestBelongings](https://huggingface.co/datasets/etri/ForestBelongings) cards have separate access and noncommercial terms. Permission for redistribution in this public project context was not established. Only aggregate measurements appear publicly. No public grant is inferred from access to local files.

* RGB review uses the four annotated holdout panels from `phase16a17_error_decomposition_20261208_final/visualizations/yolo_vs_dino_holdout1200.jpg`. The panels show both detectors, detector-specific hits and a shared miss.
* Thermal review uses three validation rows from `mr23_joint_dino_unet_fcos/visualizations/06_qualitative_boxes_masks_success_failure.png`. It retains archived segmentation and detection examples.
* No protected TEST materials, external company records, raw prediction files or model parameters are included. Keep local derivatives with the restricted originals.

[Gallery](README.md)
