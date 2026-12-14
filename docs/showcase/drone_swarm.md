# Synchronized acquisition · synthetic study

![Matched moving world](../../assets/showcase/simulation/ghosts.jpg)

The archived thermal panels show a sequential and a simultaneous view set of the same synthetic scene. Green marks initial targets. Dashed boxes are detections. No physical drones flew. The underlying [multi-view simulator](../reports/mr29_multiview_multimodal_simulation_2026-12-13.md) evaluated 102 scenes and 1,632 calibrated viewpoints.

![Motion ghosts in a sequential sweep](../../assets/showcase/animations/swarm.gif)

![Six matched worlds at 1.2 metres per second](../../assets/showcase/simulation/synchronization.svg)

[PNG version](../../assets/showcase/simulation/synchronization.png)

The [swarm protocol](../reports/mr30_aos_drone_swarm_simulation_2026-12-13.md) keeps calibration worlds separate. Match at IoU 0.25 against the first instant. An unmatched detection overlapping a later projected person by at least 0.15 IoU or within 28 pixels of its center can be a motion ghost. Nearby clutter can qualify. Synchronization removes the trail by construction. Check total false positives and hits alongside ghost counts.

The paired thermal gain was 55.6 percentage points with a scene-bootstrap 95% interval of +27.8 to +77.8. Two short tracking episodes measure observed associations only. Predictions between frames do not establish visibility.

![Nine small-target scenes](../../assets/showcase/simulation/tiles.svg)

[PNG version](../../assets/showcase/simulation/tiles.png)

Slicing can recover small people while duplicating clutter. Keep the 0.425 FP/image constraint visible when selecting a route.

[Showcase index](README.md) · [Project overview](../../README.md) · [Credits](ASSET_ATTRIBUTION.md)
