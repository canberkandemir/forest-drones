# AOS camera compatibility, geometric robustness and multimodal integration

13 December 2026 · MR-27B · Software investigation · [Online experiment](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/05035byl) · [Tables and summary](../benchmarks/mr27b_camera_compatibility_20261213/)

**The documented color camera can feed existing RGB checkpoints after conversion. The proposed kit alone cannot supply the evidence required for thermal or synchronized multimodal detection.** The most consequential issue in this study was geometry. On five real validation viewpoints, biasing the assumed plane distance by −10% reduced thermal consensus recall from 22/22 to 0/22. Nominal consensus also produced 1.0 FP/image at the frozen threshold, above the 0.425 calibration budget. Neither format compatibility nor high recall qualifies a field operating point.

## Evidence and scope

The named sources were located directly. The original supervisor correspondence could not be authenticated. This study does not identify a specific purchased camera, firmware revision or installed lens. AOS Technologies is the camera vendor. Airborne optical sectioning is the computational method.

* [Quantum Design product page](https://qd-europe.com/hu/en/product/high-speed-cameras-for-drones/) and [L-BLAST 1000 and MAP2 leaflet, pages 1–2](https://qd-europe.com/fileadmin/Mediapool/products/AOS/pdf/L-BLAST_1000.pdf) identify a visible CMOS camera with color and monochrome variants, 4/3-inch format, 10 µm pitch, 1920 × 1080 at up to 1,000 fps, global exposure down to 2 µs and 10-bit dynamic range. Cropping vertically increases the rated ceiling, for example 1,500 fps at 720 rows. The sheet gives three gain settings and automatic exposure compensation. The color ISO values conflict within the leaflet. See the [specification audit](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_camera_specifications.csv).
* MAP2 is a mounting and remote-control kit. The camera has a recording trigger, sync in/out, CFast, Gigabit Ethernet and HDMI monitoring. A trigger event cannot establish exposure midpoint correspondence. No reviewed specification establishes calibrated dual streams, per-frame absolute timestamps, skew bounds, GPS/IMU records, lens parameters, distortion, radiometry or the effective precision of saved frames.
* [AOS Imaging Studio V4](https://www.aostechnologies.com/fileadmin/user_upload/accessories_leaflets/AOS_Imaging_Studio_V4.pdf) describes AVI, MP4 and individual image export. Verify file encoding, black and white levels, color order, Bayer conversion if applicable, overlays, exposure and retained bit depth on actual files. Do not divide blindly by 1023. The 10-bit claim concerns dynamic range. C mount and an optional F adapter do not specify FoV. A hypothetical 20 mm rectilinear lens on a 19.2 mm active width implies 2 atan(19.2/40) ≈ 51.3° horizontally. This is a calculation, not a measured FoV.

## Protocol

The [official audit](mr27a_official_aos_dataset_audit_2026-12-13.md) established the [Zenodo 4024677](https://doi.org/10.5281/zenodo.4024677) Sony A6000 and FLIR proxy. All observations here use the existing virtual 512 × 512 rectification. Calibration used 35 TRAIN reference images from O1–O5, F8 and F10 including empty controls. Only O6 VALID was evaluated, with five reference images and 22 person annotations. These are repeated flight observations, not necessarily different people. No protected TEST files were opened. This fixed holdout differs from the earlier six-fold pooled study, so the scores are not directly comparable.

The simulation uses 12 independent calibration scenes and six static evaluation scenes at 35 m, evenly split between 40% and 60% nominal occlusion, with 18 person instances. Input transformations and terrain comparisons use the three 40% scenes. The separate synchronization check reuses two synthetic tracking episodes. No native L-BLAST captures were available. All perturbations, including those applied to real data, are software interventions.

The runner verified eight checkpoint hashes against registered prefixes and recorded full hashes. It reused thermal, tiled thermal, registered RGB and matched integral predictions. New MPS detector work was limited to changed inputs and terrain. Thermal probability maps stayed FP32 through sigmoid and component extraction. The inherited operating mask is 0.30 with minimum area 64 and p90 scores. New caches store extracted predictions. RGB and thermal calibration transforms and per-method atomic thresholds use only clean calibration scenes and remain fixed. A failed nontrivial calibration is marked infeasible and defaults to abstention. Actual FP25 is the number of unmatched predictions per image at that threshold. FROC25 and FROC50 summarize the ranked curve at 0.425 FP/image. On five images at most two false positives fit the budget. This is a coarse and unstable estimate. No threshold was selected on O6.

### Nominal real validation

| Pipeline | R25 | FP/image | FROC25 | FROC50 | AP50 | Matched IoU25 |
|---|---:|---:|---:|---:|---:|---:|
| Thermal single | .7273 | 1.0 | .3636 | .0455 | .0611 | .4344 |
| Thermal geometric consensus | 1.0000 | 1.0 | .3182 | .0000 | .2510 | .4697 |
| Thermal-primary geometric RGB rescue | 1.0000 | 1.0 | .3182 | .2727 | .4146 | .5304 |
| Thermal-primary matched RGB integral rescue | 1.0000 | 1.0 | .3182 | .1364 | .3198 | .5373 |
| RGB refinement before geometric consensus | .9545 | 1.0 | .3182 | .2727 | .7570 | .6437 |
| Alignment-tolerant weighted boxes | 1.0000 | 1.0 | .3182 | .2273 | .4098 | .5379 |
| Tiled thermal consensus | .8636 | 1.0 | .5455 | .1818 | .3596 | .4998 |

The [full comparison](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_final_candidate_comparison.csv) includes AP and recall at IoU 25/50/75, COCO AP, AR100, actual false positives, FROC and matched localization. Extra and lost hits use matched annotation IDs against thermal consensus or thermal single for image tests. Here the primary benefit of RGB was tighter localization. Refinement lost one thermal hit. Tiled inference had higher ranked FROC25, yet its fixed threshold also exceeded budget. Simulated thermal consensus and localization refinement both attained .7778 recall with zero FP/image, but AP50 changed from .0099 to .5949.

## Answers to the twelve engineering questions

### 1–2. Which inputs work and how should they be processed?

[Input compatibility](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_model_input_compatibility.csv) distinguishes tested transformations from code review. YOLO11s uses the existing 640 inference setting, aspect-preserving stride padding and model channel scaling. Frozen and LoRA DINOv3 Full-MVR FCOS use RGB, bicubic short side 672, patch multiples of 16 and processor mean/std. A 1920 × 1080 input becomes 1200 × 672, or 75 × 42 patches. Full-MVR extracts multiple transformer layers from one frame. It does not create physical viewpoints. For a canvas transformation u′ = sx u + left, v′ = sy v + top, invert both axes independently, clip boxes and reject padding-only detections. Apply the same transform to K when projecting in resized coordinates.

A separate thermal imager is required for thermal FCOS, Dino U-Net and continuous thermal SAAI. For the real proxy the historical preprocessing clips the scene at the 0.5 and 99.5 percentiles and applies frame min–max normalization. The pseudo-mask model uses grayscale, bilinear 320 × 256, division by 255 and triplication. Thermal FCOS uses repeated gray and the FCOS grid. Continuous SAAI uses normalized thermal anomaly maps and calibrated projection. It is a diagnostic fallback. Replicating visible luma is only a channel compatibility check. RGB LoRA failed to find a nontrivial calibration point at the budget. Neither color nor monochrome is validated for autonomous RGB-only operation here.

[Canvas experiments](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_resolution_sensitivity.csv) used real reference frames and paired simulation. Real median box short edge was 32.91 px, 16.45 after halving, 19.56 after 512 × 288 stretching and 18.51 after preserving shape with side padding. Thermal AP25 was .6803, .6593, .6803 and .5168 respectively. The 1920 × 1080 stretched proxy enlarged the apparent edge to 73.36 px and yielded .6803 AP25. Upsampling adds no optical detail. The model's fixed internal resize can undo much of a stretch. On three simulated scenes padding reduced thermal FROC25 from .4444 to zero. This does not establish a universal resize preference. Preserve the calibrated grid and separately validate crop, pad and scale. For small targets the existing 2 × 2, 20% overlap, Hann-stitched thermal path is conditional on its own FP validation.

### 3. What geometry is required?

For every exposure retain modality, frame identifier, image transform, calibrated K with fx, fy, cx, cy, distortion model, focus and crop state, timestamp and uncertainty, world-to-camera [R|t] and a common length convention. C = −Rᵀt. Resolve the rig lever arm, boresight, navigation-to-camera transform, clock drift, reference normal and distance, and vertical datum before using navigation heights. GPS/IMU are optional if another source supplies consistent per-exposure poses. See the [metadata contract](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_camera_metadata_requirements.csv).

The proxy uses fx = fy = 512/0.95 and principal point (256,256). With coincident modeled centers and the audited 0.8896° orientation offset, sample RGB at Kᵣ Rᵣ Rₜᵀ Kₜ⁻¹ uₜ. Real lever arms require depth-aware registration. In the reference camera let nᵀX = d n_z. Relative source rotation is RₛRᵣᵀ and translation is tₛ − RₛRᵣᵀtᵣ. Reference-to-source sampling uses Kₛ(Rrel + trel nᵀ/(d n_z))Kᵣ⁻¹. Detection coordinates travel in the inverse direction. Explicit ray-plane back-projection and the rig check disagreed by at most 0.000011 px on the sample points. This verifies implementation direction, not physical registration accuracy.

### 4–6. Depth, sparse terrain and camera errors

The [depth sweep](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_altitude_depth_robustness.csv) distinguishes shared scale bias, additive focus error, plane tilt and terrain. The altitude proxy scales plane distance while holding poses fixed. It is mathematically a depth error, not an independent navigation measurement. A common vertical translation of both cameras and plane changes nothing. Independent camera height noise appears in the pose sweep. COLMAP distances are reconstruction units without verified metric scale.

| O6 depth bias | Thermal R25 | Thermal FP/image | Thermal FROC25 | RGB localization AP50 |
|---|---:|---:|---:|---:|
| −10% | .0000 | .0 | .0455 | .0429 |
| −5% | .6364 | 1.0 | .2273 | .4598 |
| 0 | 1.0000 | 1.0 | .3182 | .7570 |
| +5% | .8182 | 1.0 | .1818 | .3857 |
| +10% | .0455 | .2 | .1364 | .1515 |

At −0.5 and +0.5 reconstruction units thermal recall fell to .2273 and .4545. The simulated 35 m disk was less sensitive. Its thermal FROC25 stayed .7778 through ±4 m, while localization AP50 moved from .5949 to .4659 at −4 m and .5242 at +4 m. The projected disparity residual scales approximately as f B |1/d − 1/d′|. The ratio of baseline to depth differs sharply between the two domains. Replacing only the ground grid with a sinusoidal ±2 m surface on three matched scenes left thermal R25 at .7778 and changed localization AP50 from .5182 to .5545. Terrain truth supplied rendering and labels only. No detector received the true height grid. This small result does not establish DEM independence.

**Sparse plane.** A deterministic sample of 32,806 O6 COLMAP points supplied a five-pass trimmed least-squares plane z = ax + by + c without person labels. The median absolute vertical residual was .0697 reconstruction units. Rotating the normal into each camera yielded distances 6.688–7.233, differing from the historical image-based focus by .139 units on average. Thermal recall remained 1.0 with 1.0 FP/image and AP50 fell from .2510 to .1768. Localization AP50 fell from .7570 to .6244. This is a useful candidate initialization on a nearly planar field. Check spatial support, residuals and image alignment before acceptance. Canopy points may follow vegetation rather than terrain. No independent survey or ground-truth DEM was available.

**Pose and intrinsics.** [Camera sensitivity](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_camera_pose_robustness.csv) uses one fixed Gaussian direction pattern with the reference anchored. Magnitudes are per-axis standard deviations. At 1° local x/y angular noise, thermal recall was .6364 and localization recall .8182. At 2° thermal recall was zero. At .2 lateral reconstruction units thermal recall was .1818 and localization .4545. The same .2 vertical noise gave .9545 thermal recall. In simulation 1 m lateral noise cut thermal FROC25 to .1667 and 2° cut it to .0556. Shared ±5% focal length error reduced O6 thermal recall to .8182. Shifting every principal point horizontally by ±16 px left that arm unchanged. A shared shift can cancel in relative projection. It does not justify uncalibrated individual cameras. These are perturbation examples, not engineering tolerances.

### 7–8. Fusion, timing and fallback

[Registration and timing](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_cross_modal_alignment.csv) shifts RGB boxes after inference. At −16 px O6 localization AP50 fell to .4395, still above thermal .2510. Geometric RGB rescue fell to .2510 and weighted fusion to .2324. The +16 px outcome differed, so no symmetric tolerance was inferred. The simulated localization path fell to .2665 at +16 px. The matched RGB integral is held clean during pose/depth tests. Its results isolate thermal geometry error and do not estimate rerendered integral degradation.

The [swarm study](mr30_aos_drone_swarm_simulation_2026-12-13.md) addressed inter-camera capture jitter. Here we advanced RGB independently by 0, 500 or 1,000 ms on six matched timestamps across two simulated sequences, leaving thermal time and labels fixed. Localization AP50 was .5726, .5998 and .4663. A short-lag increase is not evidence that delay helps. Record exposure midpoints, pair by a common clock, compensate offsets and measure skew, drift and dropped frames. For lateral speed v, uncompensated target displacement is approximately fx v Δt / Z pixels before ego-motion. Determine usable skew from measured residuals relative to target size. Do not infer a guaranteed timing bound from three lag settings.

Use thermal-only when color is missing, unregistered or unreliable. Use a single thermal frame and tracking when pose, depth or temporal consistency fails. If only validated color exists, use its own operating point. With no valid operating point abstain or supply explicitly unverified candidates for review. RGB rescue or weighted fusion may help when thermal contrast is weak. In the prior warm-rock simulation these profiles improved ranked recall, yet all four profiles failed at 310 K low contrast. Never silently substitute visible monochrome for thermal.

### 9–10. Frame rate and view selection

At 1,000 fps and an illustrative 5 m/s, consecutive camera centers are only 5 mm apart. A 16-frame burst spans 75 mm. Repeated rays offer little new visibility. [The bounded comparison](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_viewpoint_selection.csv) uses index proximity inside an existing 16-view pool, greedy farthest baseline and adaptive angular/baseline diversity. Indices are a proximity proxy without verified exposure times. Synthetic indices follow disk generation order. Neither represents a measured 1,000 fps flight.

For 1, 2, 4, 8, 12 and 16 views, O6 thermal FROC25 by index proximity was .3636, .3182, .5909, .4545, .1818 and .3182. At four views the baseline and geometry policies both scored .3636. At two they both scored .4545, above index proximity. On the simulation, index proximity reached .7778 at 12 and 16 views. The one-view sweep applies the consensus threshold to the raw frame for a fixed-threshold ablation. Use the separately calibrated single-frame row for fallback. No policy consistently won. Use a temporal window, reject nearly duplicate poses, then select diverse valid rays subject to overlap, motion and uncertainty. Prefer synchronized observations for moving targets. Reuse earlier visibility evidence to label blocked regions unknown.

### 11. Blur and exposure

[Software image stress](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_motion_blur_exposure.csv) applied horizontal 5- and 15-pixel box averages, clipped intensity gains of 0.6 and 1.4 and half contrast about the channel mean. These are software perturbations of processed pixels, not sensor exposure, radiometric or shutter measurements. O6 thermal single recall fell from .7273 to .6364 and .4091 under increasing blur. At 15 px, FP/image also fell to .2 and FROC25 rose to .5909. Ranked and locked results moved differently. Brightening reduced locked recall to zero, while half contrast lowered FROC25 from .3636 to .1364. Real RGB AP25 was .0338 clean, .0788 and .0595 blurred, .0409 darkened, .0332 brightened and .0369 with half contrast. Replicated luma reached .0606, with no usable locked RGB threshold. Small score increases do not establish robustness.

### 12. Recommended modular integration

![Camera-compatible architecture](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_architecture.svg)

Keep acquisition and calibration separate from model inference. Preserve native image coordinates and exposure provenance through each transformation. Use the [routing contract](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_pipeline_requirements.csv) to select a validated branch. The recall profile projects thermal detections first and permits calibrated RGB rescue. The localization profile uses RGB to refine per-view thermal boxes before geometric consensus. Keep original thermal confidences. Distinguish observed and predicted tracks, independent viewpoints and repeated frames, and unobserved areas and actual negatives. Require independent validation on the installed sensor before operational use. This design makes no final model selection.

## Reproduction and safeguards

Use the repository DINOv3 environment, existing external checkpoints, MR-18B focus table, MR-25/MR-28 caches, MR-29 simulation caches and MR-30 tracking caches. New inference is guarded by MPS and online W&B. The completed local results file blocks accidental reruns. The following commands show the original invocation pattern and offline export checks. Use an isolated output directory for regenerated tables and figures.

```bash
export PYTHONPATH=src:.
WANDB_CONSOLE=off python scripts/run_mr27b_camera_compatibility.py \
  --data-root "$LOGXY_DATA_ROOT/.." --wandb-mode online --wandb-project logxy \
  --wandb-group mr27b_camera_compatibility --wandb-run-name mr27b_camera_20261213_1 \
  --tracking-phase mr27b_camera_compatibility --tracking-local-root "$LOGXY_OUTPUT_ROOT/experiment_tracking"
python scripts/export_mr27b_camera_compatibility.py "$LOGXY_OUTPUT_ROOT/mr27b_camera_compatibility/results.json" "$NEW_CSV_DIR"
python scripts/plot_mr27b_camera_compatibility.py "$NEW_FIGURE_DIR"
python -m pytest -q tests/test_mr27b_camera_compatibility.py
```

The [summary](../benchmarks/mr27b_camera_compatibility_20261213/mr27b_summary.json) records hashes, thresholds, feasibility, plane estimates and table counts. The eight quantitative CSVs include 1,294 rows including derived differences and repeated controls. Five further CSVs record documentary evidence and interface requirements. The local workbook `LogXY_Benchmark_20261213_mr27b.xlsx` appends four sheets and retains the original 77 worksheet XML files unchanged. The derived fusion-difference table remains CSV-only. Eleven local PNGs accompany the SVG. No model training, hardware test or protected evaluation was performed.
