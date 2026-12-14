# Where the evidence ends

* The historical partitions have guided model choices. Protected TEST remains outside this work. Independent validation is still required.
* An FP budget is an evaluation constraint. Different operating cutoffs, overlaps, sensors and training sizes limit comparisons. Historical rescue fold cutoffs and some ranked predictions are unavailable.
* Six positive real scenes cannot establish transfer across forests. The same people recur in several references. Static-view gains cannot establish moving-person performance.
* Dense canopy at 95% and hot backgrounds at 310 K produced zero-recall cases in the [simulation study](../reports/mr29_multiview_multimodal_simulation_2026-12-13.md). An unobserved region is unknown.
* Camera specifications establish software requirements only. Color decoding, timestamps, lens calibration, sensor alignment and plane depth require verification. Monochrome conversion is diagnostic. No physical L-BLAST or swarm validation is claimed.

![Effect of changing reference depth on O6](../../assets/showcase/benchmarks/depth.svg)

[PNG version](../../assets/showcase/benchmarks/depth.png)

The [depth study](../reports/mr27b_camera_compatibility_2026-12-13.md) uses five references from one scene. Nominal depth still incurs false alarms. Underestimating depth by 10% loses all hits in this slice.

[Known evidence gaps](../report_preparation/missing_evidence_register.csv) · [Profile limitations](../benchmarks/final_selection_20261213/final_scientific_limitations.csv)

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
