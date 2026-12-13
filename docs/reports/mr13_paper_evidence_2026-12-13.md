# Scientific evidence brief for future review

This is an evidence map for the [consolidation report](mr13_final_benchmark_consolidation_2026-12-13.md). The [claim register](../benchmarks/mr13_consolidation_20261213/mr13_paper_evidence.csv) links supporting studies to unresolved questions.

## Strongest controlled evidence

**Detection and localization answer different questions.** On ForestPersons holdout1200, the paired 50-folder AP75 gap favors YOLO11s over LoRA FCOS by 35.89 percentage points. The coarser FROC25 interval includes zero. A defensible analysis would report acquisition clustering and prior exposure alongside the point estimates.

**Geometric consensus changes which people are detected.** A real six-scene comparison shows a 13.98-point Recall25 gain over single thermal views. Pooling projected boxes and recovering weak detections did not improve every overlap criterion. In particular, single-view thermal AP50 was slightly higher than that of the geometric thermal pipeline.

**Order of multimodal fusion affects localization.** Per-view refinement gave a 37.75-point scene-average Recall50 gain over thermal geometry, with a six-scene resampling range of 26.97 to 47.02 points. The fixed FP target was exceeded. A future validation must compare at a prespecified common operating constraint. The smaller WBF Recall25 gain is uncertain. Rescue lacks separate scene-level pairs in the published breakdown.

**Motion and viewpoint timing interact.** Six paired synthetic worlds hold the view count fixed. Their 10 extra hits and 21 fewer ghosts motivate a test of synchronized capture. The simulator cannot estimate a real swarm effect. The reference-plane stress test separately motivates reporting depth error, view spacing and ground relief.

## What the project adapted

The work reused transformer features, FCOS, LoRA, YOLO, U-Net-style decoders, planar projection, RX anomaly scores, weighted box fusion, tiled inference, Kalman filtering and association heuristics. The project combined these with a common FP budget, tested thermal-primary rescue against confidence-preserving localization, separated image formation from detection fusion, and linked simulated ray visibility to detector failures. These are candidate methodological contributions. Priority and novelty require a dedicated literature comparison and verification against the original implementations.

## Failure evidence and limits

Negative controls include feature averaging and strict RGB agreement, loss of candidate ranking after precision reduction, excess empty-image alerts, dense-canopy blind spots and synchronization errors. The evidence supports reporting observed failures and conditional improvements. It cannot establish universal detector superiority, physical compatibility, field search reliability, a calibrated absence probability or a state-of-the-art result.

A future review needs separate acquisition sites and seasons, track and identity labels, sensor timing and geometry, repeat seeds, predefined primary endpoints and independent replication. Historical splits already examined must be disclosed. No protected files were used to expand the evidence here.
