# Seeing through available canopy gaps

![O3 viewpoints, reconstruction and detections](../../assets/showcase/animations/reveal.gif)

[Record 4024677](https://zenodo.org/records/4024677) supplies the raw observations. Three O3 RGB views illustrate parallax. The following thermal integral is a project-generated 16-view reconstruction at radius 3.5 m, an independent pixel-space example. The RGB frames are illustrative viewpoints, not the list of thermal inputs.

![O3 reference and independent products](../../assets/showcase/aos/observations.jpg)

## From a camera ray to a reference box

Use intrinsics and poses to intersect image rays with a plane estimated from sparse COLMAP structure. Reproject into the reference camera, then group compatible boxes across baselines. The canonical protocol uses 16 selected views and a 5.5 m aperture radius. Repeated projections are correlated observations of the same people.

![O2 reference, reprojection and consensus](../../assets/showcase/animations/geometry.gif)

This earlier O2 illustration uses thermal false color and 16 views at radius 3.5 m. The first pair shows the reference and an independent neighboring view in yellow. The following panels project and combine boxes on the reference. The benchmark below uses the later 5.5 m configuration. Green denotes annotations, orange projected boxes and white consensus. Compare the support from several cameras against the reference on the left.
![Thermal geometric detector ablation](../../assets/showcase/aos/geometry.svg)

[PNG version](../../assets/showcase/aos/geometry.png)

[Source rows 12, 14, 16 and 18](../benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv) · [Fusion study](../reports/mr28_multiview_multimodal_fusion_2026-12-13.md)

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
