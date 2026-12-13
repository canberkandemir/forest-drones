# MR-30 · AOS Drone Swarm Simulation

13 December 2026 · Apple M4 MPS · Synthetic benchmark

**Synchronized thermal capture recovered ten additional moving people across six matched scenes.** At the calibration-selected threshold, thermal multi-view recall increased by 55.6 percentage points, with a paired scene bootstrap 95% interval of +27.8 to +77.8 points. Sequential capture generated 21 false positives, all classified as possible ghosts. Synchronized capture generated no false positives in this sample. The small scene count makes this a pilot estimate.

## Moving targets at 1.2 m/s

The [candidate comparison](../benchmarks/mr30_aos_drone_swarm_simulation_20261213/mr30_final_candidate_comparison.csv) pools three straight and three turning acquisitions. Each has three people. The first three numeric columns use frozen thresholds.

| Capture and fusion | Hits / 18 | FP/image | Ghosts | FROC25 at 0.425 | AP50 |
|---|---:|---:|---:|---:|---:|
| Single thermal frame | 7 | 0.000 | 0 | 0.4444 | 0.0535 |
| Sequential thermal | 3 | 3.500 | 21 | 0.0556 | 0.0024 |
| Synchronized thermal | 13 | 0.000 | 0 | 0.7778 | 0.1914 |
| Sequential RGB–thermal rescue | 4 | 1.333 | 8 | 0.2222 | 0.0725 |
| Synchronized RGB–thermal rescue | 11 | 0.000 | 0 | 0.7778 | 0.3354 |
| Synchronized weighted box fusion | 14 | 0.000 | 0 | 0.7778 | 0.3755 |
| Synchronized localization fusion | 13 | 0.000 | 0 | 0.7778 | 0.7723 |

The three synchronized RGB–thermal approaches tied thermal FROC25. At the locked operating point weighted box fusion gained one hit, rescue lost two, and localization fusion preserved the thermal hit count while raising AP50 by 0.5809. The one-hit difference is too small to rank recall reliably. Across the six static control scenes, sequential and synchronized thermal FROC25 both measured 0.6667.

## Timing, motion and visibility

* **Count and time.** On straight paths at 1.2 m/s, one, two, four, eight and sixteen cameras at fixed 16 views produced thermal FROC25 of 0, 0.6667, 0.8889, 0.8889 and 0.8889. Limiting a single camera to its first four frames raised FROC25 to 0.6667. The shorter collection window explains part of the improvement. The three-scene comparison cannot establish an optimal camera count.
* **Motion compensation.** At the same speed, estimated sequential compensation lifted straight-path FROC25 from 0 to 0.3333, with 2.3333 FP/image at the locked threshold. The trajectory oracle reached 0.8889. On turns, estimated compensation reached 0.4444 and synchronized thermal reached 0.6667. At 0.5 m/s the sequential and synchronized arms tied at 0.8889. At 3 m/s the corresponding scores were 0.1111 and 1.0000.
* **Jitter.** Straight-path thermal FROC25 stayed at 0.8889 across the five tested bounds from 0 to 300 ms. AP50 fell from 0.2277 to 0.1914 at 300 ms. The clipping rule and small sample preclude a hardware timing tolerance claim.
* **Visibility.** At 60% nominal occlusion, the linear, baseline disk and square grid left 57.75%, 46.08% and 38.33% of cells blind. All seven formations scored thermal FROC25 of 0.6667. Better grid coverage need not expose the particular people in a scene. At 85% nominal occlusion, widening the baseline disk from 2 to 9 m reduced blindness from 88.92% to 68.25%. Even the wider aperture left most cells unobserved.
* **Uncertainty.** The inherited image-based risk estimator had mean blind-cell AUROC of only 0.0915–0.1360 across formations. The positive class is zero clear rays. The estimator treats persistent cool pixels as evidence of canopy, while the nominal simulator sets tree tops to 296 K and ambient temperature to 286 K. This mismatch is a plausible contributor. The score was neither inverted nor retuned on evaluation scenes. It is unsuitable for certifying that an area has been searched.

## Additional checks

All 15 [pair and profile calibrations](../benchmarks/mr30_aos_drone_swarm_simulation_20261213/mr30_pair_calibration.csv) had a nontrivial feasible threshold. On the three straight-path synchronized scenes, localization AP50 with the pseudo-mask thermal model reached 0.8812 with RGB LoRA, 0.6634 with frozen RGB and 0.3366 with RGB YOLO11s. Symmetric LoRA and symmetric YOLO11s measured 0.2444 and 0.5363. These three-scene comparisons do not include turning paths.

The [tracking comparison](../benchmarks/mr30_aos_drone_swarm_simulation_20261213/mr30_temporal_tracking_analysis.csv) averages two episodes. Thermal Kalman association reached observed IDF1 0.7651, HOTA 0.7448 and moving recall 0.7750 with 0.05 FP/frame. The RGB–thermal ByteTrack-inspired arm reached 0.7617, 0.7265 and 0.6750 respectively with zero observed false positives and identity switches. These approaches change both association and detector inputs, so the difference cannot be attributed to association alone. The untracked arms assign fresh identities each frame. The stationary-camera IAOS reference detected one of four moving targets at the initial timestamp.

## Stress conditions

At 50 m the three full-frame pipelines all returned zero FROC25. [Overlapping tiles](../benchmarks/mr30_aos_drone_swarm_simulation_20261213/mr30_sahi_comparison.csv) raised each to 0.7778. At their frozen thresholds, tiled thermal and tiled localization each produced 2.3333 FP/image. Tiled RGB–thermal rescue retained 0.7778 recall with zero false positives and AP50 of 0.6478. Its advantage here depends on the false-positive constraint.

Warm rocks produced 1.3333 FP/image for all four moving profiles at the locked thresholds. RGB rescue and weighted fusion attained FROC25 of 0.6667, while thermal and localization fusion scored zero. Under 310 K low contrast all four profiles had zero FROC25. Synchronization did not recover missing thermal contrast. The environment and altitude sweeps each have only three scenes per condition.

## Design and interpretation

The [Zenodo release](https://doi.org/10.5281/zenodo.7472380) documents sequential sampling, a parallel camera array, three swarm sizes, several forest densities and two motion paths. The [release README](https://zenodo.org/api/records/7472380/files/README.md/content) and record metadata were checked. The archive is 11,659,528,890 bytes with published MD5 `9b41784bcc94dcfbf310b9740a15c161`. The archive was not downloaded or scored. The inventory includes nine scenarios and one separate field-study reference. Archive contents beyond that documentation were not independently inspected.

All detection results here come from the internal MR-22/MR-29 simulator. They measure synthetic person detection under occlusion. They cannot establish real swarm performance, autonomous search efficiency or a reproduction of the published anomaly detector.

### Matched observations

The design contains 41 configurations with three replicates each, sharing 36 distinct world seeds. Each acquisition has 16 calibrated, paired 512 × 512 RGB and thermal views. The default condition uses a 35 m altitude, 50° field of view, 5.5 m aperture and 40% nominal occlusion. Corresponding schedules share the same world seed, poses and reference frame. The timing grid uses 150 ms between rounds. One simulated camera spans 2.25 s. Four cameras span 0.45 s. Sixteen simultaneous cameras have zero span. This compares sampling schedules without flight dynamics, collision avoidance, travel time or radio costs.

The static count control deliberately shares one render. Its agreement across drone counts is by construction. The duration comparison limits capture to 0.45 s, giving 4, 8, 16 and 16 views at 1, 2, 4 and 16 cameras. Prefixes use only the selected frames and their timestamps. The jitter sweep pins view zero and clips negative offsets at zero. The requested jitter is a bound. Each speed, environmental regime and trajectory has its own seeds, so cross-regime differences are descriptive.

### Detection and scoring

* MR-29 supplied 12 calibration scenes including empty negatives. Their seeds are disjoint from all acquisition and tracking seeds. Calibration reused the cached RGB and primary thermal predictions. Only the missing secondary thermal calibration views required new inference.
* The primary thermal detector uses exact FP32 sigmoid maps, mask threshold 0.30, minimum area 64 and component p90 confidence. Tiled inference uses the existing 2 × 2 overlapping Hann blend. The persistent prediction caches store extracted boxes and scores. No probability-map quantization was introduced.
* MR-25 performs canonical geometric projection and consensus. The primary thermal floor is 0.50 and rescue confidence is 0.995. MR-28 supplies the RGB integral, thermal-first rescue, weighted box fusion and localization paths. The existing implementations remain unchanged. The five pair comparisons have separate calibration results. Motion compensation and tiled stress tests transfer the corresponding baseline thresholds.
* Score calibration and atomic threshold selection use calibration labels only and the 0.425 FP/image limit at IoU 0.25. With 12 scenes this permits at most five calibration false positives. R25 and FP25 use the frozen threshold. FROC25 reports attainable recall along the ranked curve at the budget. AP50 measures localization across scores. A method can have high FROC and exceed the budget at its frozen threshold.
* The primary moving comparison has six matched scenes, split equally between straight and turning motion at 1.2 m/s. Six static scenes complete the 12-scene pooled comparison. Confidence intervals use 2,000 paired scene bootstrap samples. Three replicates per condition limit precision. The adaptive candidate uses baseline geometry for the turning scenes.
* Ghost attribution first matches detections at IoU 0.25 against the initial frame. An unmatched detection counts as a possible motion ghost if it overlaps a later projected target by at least 0.15 IoU or lies within 28 pixels of its center. Observations within 20 ms of the reference are excluded. This heuristic can include nearby clutter. At zero time span there is no trail to match, so the synchronized ghost count is structurally zero. Total false positives and recall are essential for interpreting this comparison.
* Geometric visibility uses a 20 × 20 ground grid. A blind cell has no clear ray. The geometry selector uses camera coverage and baseline diversity. The oracle selector sees true visibility and the oracle motion arm sees trajectories. Both are diagnostics. The square grid uses 5.5 m half-width per axis, so its corners extend beyond the circular aperture.
* Tracking covers two ten-frame sequences sampled at 2 Hz, each with two straight-moving people and one stationary person. Frames are scored at reference time. Successive sequential windows overlap. Observed tracks exclude extrapolated boxes. The single-output IAOS reference integrates reversed frames toward the initial timestamp and has no identity metrics. All annotated people are scored, including occluded people.

## Continuation and reproducibility

The handoff contained the simulator and four tests in `29c7de0` plus an untracked runner. No MR-30 predictions or active run were present. The MR-29 calibration cache and 75-sheet workbook were retained. Online [run jjwsydnc](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/jjwsydnc) completed primary inference before a variable-name error in the export loop. This failed run is retained for provenance. The corrected runner in `be4a0b6` reused all six primary caches. The summary duration covers the successful invocation only.

The final [online run](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/zqkt5yzp) logged aggregate metrics, tables and charts. Eight checkpoint hashes were checked and six detector checkpoints were used. All new detector inference used MPS. CPU simulation, geometry and scoring are separate from neural inference. No training, real TEST access, field experiments or camera compatibility work took place.

The [benchmark directory](../benchmarks/mr30_aos_drone_swarm_simulation_20261213/) contains 16 CSVs and [the summary](../benchmarks/mr30_aos_drone_swarm_simulation_20261213/mr30_summary.json). The external directory `$LOGXY_OUTPUT_ROOT/mr30_aos_drone_swarm_simulation` contains prediction caches, ten synthetic PNGs and `LogXY_Benchmark_20261213_mr30.xlsx`. The two appended sheets cover scheduling and motion, then formation, tracking, tiled inference and calibration. The workbook preserves the 75 earlier sheets.

For an interrupted run with the external MR-29 inputs and the same fixed seed, use the repository environment and the following command. The runner refuses to replace a completed workbook or summary. A fresh reproduction requires an isolated output location and checkout without completed MR-30 exports.

```bash
PYTHONPATH=src:. WANDB_CONSOLE=off python scripts/run_mr30_aos_drone_swarm_simulation.py \
  --data-root "$LOGXY_DATA_ROOT/.." --device mps --wandb-mode online \
  --wandb-project logxy --wandb-group mr30_aos_drone_swarm_simulation \
  --wandb-run-name mr30_swarm_resume --tracking-phase mr30_aos_drone_swarm_simulation \
  --tracking-local-root "$LOGXY_OUTPUT_ROOT/experiment_tracking"
```

Local regression validation covered the maintained `tests/` suite in two disjoint batches, with 806 passes and three skips. The eight MR-30 tests also passed separately. The integration fixture uses isolated temporary storage and stub detectors. It verifies control flow independently of research measurements. The primary cache checksums were preserved across the continuation.

MR-30 ends here. Camera compatibility and final pipeline selection remain unstarted.
