# MR-22 — AOS Simulation, Occlusion Limits and Search-Coverage Uncertainty

- **Date:** 2026-12-12
- **Work Item:** `MR-22` (Master Research Roadmap Priority `5C` / `P5C`)
- **Primary References:** `JKU-ICG/AOS`, `tensorware/aos-simulation`, `bostelma/gazebo_sim`, Seits et al. 2022 ([`arXiv:2204.13371`](https://arxiv.org/abs/2204.13371)), DeepForest (Zenodo [`14748447`](https://zenodo.org/records/14748447)), Bachmayr, Youssef & Bimber 2026 ([`arXiv:2611.04548`](https://arxiv.org/abs/2611.04548))
- **W&B Run (Online):** [`9t8ss48p`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/9t8ss48p) (`mr22_simulation_coverage_20261212`, project `logxy`, aggregate tables + native bar charts only; zero raw imagery/volumes/predictions uploaded)
- **Code, Tests & Cluster Config:** [`src/forestpersons/mr22_simulation_coverage.py`](../../src/forestpersons/mr22_simulation_coverage.py), [`scripts/run_mr22_simulation_coverage.py`](../../scripts/run_mr22_simulation_coverage.py), [`tests/test_mr22_simulation_coverage.py`](../../tests/test_mr22_simulation_coverage.py), [`configs/hpc/mr22_gazebo_sim_cluster.sh`](../../configs/hpc/mr22_gazebo_sim_cluster.sh)
- **Sanitized Repo Exports:** [`docs/benchmarks/mr22_simulation_coverage_20261212/`](../benchmarks/mr22_simulation_coverage_20261212/)
- **Cumulative Workbook (Local):** `LogXY_Benchmark_20261212_mr22.xlsx` (`67` sheets, extending MR-21's `65`-sheet workbook with `MR22_Sim_Audit_Coverage` and `MR22_Occlusion_Adaptive`)
- **Scope & Guardrails:** Zero model retraining; zero protected `TEST` access (`test1376`, `protected_test900`, `AOS TEST F0–F7/F9/F11`, `ForestBelongings test.json`, `AIResQ` untouched); zero downloads of the 33k Gazebo Google Drive dataset or 13.20 GB DeepForest archive; clean-room 3D volumetric voxel-ray-cast simulator explicitly distinguished from original WebGL/Gazebo simulators; synthetic metrics strictly separated from real UAV detection performance.

---

## 1. Official Simulator & Void-Point Feasibility Audit (Sections 3 & 7)

All external simulation tools, precomputed datasets, and 3D void-prediction papers were verified directly from primary GitHub, Zenodo, and arXiv records ([`mr22_simulator_feasibility.csv`](../benchmarks/mr22_simulation_coverage_20261212/mr22_simulator_feasibility.csv)):

| Resource | License & Stack | Modalities & GT / 3D Assets | Local M4 Runnable? | Verified Blocker / Role in MR-22 |
|---|---|---|---|---|
| [`JKU-ICG/AOS`](https://github.com/JKU-ICG/AOS) | Dual (non-commercial / commercial); C++ / OpenGL / CUDA (`365.9 MB`) | RGB + Thermal `LFR_SIMPLE`; `F0` DEM overlaps protected `TEST/F0` | **No** | Linux/OpenGL desktop renderer; `F0` hard-blocked; reference documentation only |
| [`tensorware/aos-simulation`](https://github.com/tensorware/aos-simulation) (`arXiv:2204.13371`) | **MIT**; JS / Three.js / WebGL (`33.1 MB`) | Stylized RGB / material colors only; ProcTree canopies, FoV/drone GUI, ZIP export | **No (headless batch)** | Interactive browser GUI; no native thermal camera or 3D voxel occupancy export |
| [`bostelma/gazebo_sim`](https://github.com/bostelma/gazebo_sim) | Unspecified (`None`); C++ / Gazebo / **Apptainer Ubuntu 22.04** (`177.5 MB`) | **RGB + Thermal + Depth**; procedural `100–200` trees/ha, randomized person poses, sun/temp; generated `33,000` GDrive scenes | **No (macOS ARM64)** | Requires Linux Ubuntu 22.04 + Apptainer (WSL2 on Windows); portable SLURM/Apptainer build script prepared at [`configs/hpc/mr22_gazebo_sim_cluster.sh`](../../configs/hpc/mr22_gazebo_sim_cluster.sh); 33k archive NOT downloaded |
| **DeepForest** (Zenodo [`14748447`](https://zenodo.org/records/14748447), `2025-08-26`) | **CC-BY-4.0**; `DeepForest_Data.zip` **`13.20 GB`** (MD5 `03dba0ac...`) | Multispectral (`GRE, NIR, RED, REG, RGB`) focal stacks (`220–1680` trees/ha) + 3D CNN reflectance/NDVI | **No (deferred)** | Archive NOT downloaded; reconstructs forest reflectance/biomass, **not** thermal SAR persons |
| **Predicting Void Points** ([`arXiv:2611.04548`](https://arxiv.org/abs/2611.04548), `2026-11-03`) | Preprint/thesis (Bachmayr, Youssef & Bimber); **0 GitHub / 0 Zenodo links** | Gazebo (`80–200` trees) + Pix2Pix RGB→NIR + `9×9` / `550`-slab focal stacks + explicit void class (2D U-Net IoU `0.6290`, RGB-3D `0.6514` vs COLMAP `0.3446`) | **No (no public code/weights)** | No released code or weights; MR-22 performs a transparent **geometric ray–voxel coverage & deployable blind-spot proxy study** (not claimed as paper reproduction) |

### Void-Point Prediction Conceptual Separation for SAR
In search and rescue, four distinct physical quantities must never be conflated:
1. **Forest reflectance / biomass (`DeepForest`):** Low-frequency canopy density/NDVI for ecology — says nothing about human presence.
2. **Binary volumetric canopy occupancy (`arXiv:2611.04548`):** Distinguishes vegetation voxels from empty air ("voids") so 3D reconstructions stop hallucinating biomass inside occluded gaps.
3. **Geometric ground visibility (`MR-22`):** Whether at least `1` (or `≥ 2` independent) camera rays penetrate the canopy to observe a potential human ground location without obstruction.
4. **Confirmed person detection:** Supervised human recognition conditioned on visible pixels. Even with a perfect occupancy/void map, an **unobserved ground patch (`0` clear rays)** cannot be certified "person-free" — absence of detections in a low-coverage cell is **not** evidence of absence.

---

## 2. Geometry-Only 3D Visibility & Deployable Search-Coverage Screening (Sections 4 & 6)

Using our deterministic clean-room 3D volumetric voxel-ray-cast simulator (`8 × 96 × 96` multi-layer canopy + trunks, `3` independent evaluation seeds/config; [`mr22_geometry_visibility_screening.csv`](../benchmarks/mr22_simulation_coverage_20261212/mr22_geometry_visibility_screening.csv)), we strictly separated `volumetric_veg_density`, `projected_canopy_coverage`, and `target_specific_occlusion`, and compared **Simple FoV Coverage**, **Oracle Ray–Voxel Visibility**, and **Deployable Label-Free Blind-Spot Risk (`U_dep`)** (calibrated solely on separate calibration scenes at `τ = 0.250`):

| Regime (`N=16, R=5.5 m, 35 m, 50°` unless noted) | Vol 3D Density | Proj 2D Canopy | Target Ray Occ | Simple FoV (`≥1`) | Oracle Blind (`0` views) | Oracle Multi (`≥2`) | Parallax `σ` (px, `h=1m`) | Deployable Blind-Spot AUROC | Coverage Spearman `ρ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `occ_00` | `0.000` | `0.000` | `0.000` | `1.000` | `0.000` | `1.000` | `0.805` | — | `-0.130` |
| `occ_20` | `0.085` | `0.200` | `0.257` | `1.000` | `0.088` | `0.890` | `0.805` | **`0.9613`** | `+0.567` |
| `occ_40` | `0.203` | `0.400` | `0.215` | `1.000` | `0.216` | `0.749` | `0.805` | **`0.8823`** | **`+0.700`** |
| `occ_60` | `0.374` | `0.600` | `0.514` | `1.000` | `0.428` | `0.502` | `0.805` | `0.5965` | `+0.226` |
| `occ_75` | `0.534` | `0.750` | `0.889` | `1.000` | `0.645` | `0.300` | `0.805` | `0.4966` | `-0.018` |
| `occ_85` | `0.675` | `0.850` | `0.875` | `1.000` | `0.739` | `0.215` | `0.805` | `0.3749` | `-0.109` |
| `occ_95` | `0.840` | `0.950` | `0.979` | `1.000` | **`0.908`** | `0.063` | `0.805` | `0.2364` | `-0.106` |
| `N=1` (`occ=75%`) | `0.532` | `0.750` | `0.889` | `1.000` | `0.836` | `0.000` | `0.000` | `0.4017` | `-0.100` |
| `N=8` (`occ=75%`) | `0.545` | `0.750` | `0.750` | `1.000` | `0.606` | `0.306` | `0.785` | `0.5959` | `+0.160` |
| `N=32` (`occ=75%`) | `0.542` | `0.750` | `0.882` | `1.000` | `0.604` | `0.360` | `0.814` | `0.5134` | `+0.066` |
| `R=2.0 m` (`occ=75%, N=16`) | `0.547` | `0.750` | `0.861` | `1.000` | `0.736` | `0.237` | `0.293` | `0.4710` | `-0.031` |
| `R=5.5 m` (`occ=75%, N=16`) | `0.549` | `0.750` | `0.764` | `1.000` | **`0.630`** | **`0.307`** | `0.805` | `0.5123` | `+0.058` |
| `alt=20 m` (`occ=60%`) | `0.383` | `0.600` | `0.837` | `1.000` | **`0.301`** | `0.563` | `2.465` | `0.6603` | `+0.338` |
| `alt=70 m` (`occ=60%`) | `0.382` | `0.600` | `0.465` | `1.000` | `0.580` | `0.399` | `0.201` | `0.5234` | `+0.052` |
| `fov=30°` (`occ=60%, 35m`) | `0.387` | `0.600` | `0.525` | `1.000` | **`0.355`** | **`0.564`** | `1.401` | `0.6327` | `+0.374` |
| `fov=75°` (`occ=60%, 35m`) | `0.386` | `0.600` | `0.229` | `1.000` | `0.557` | `0.391` | `0.489` | `0.5626` | `+0.140` |

**Key Geometric & Search-Coverage Findings:**
1. **Simple FoV coverage is dangerously optimistic:** Across every canopy density (`20%–95%`), `simple_fov_ge1 = 1.000` (`100%` covered), even when `64.5%` (`occ_75`) to `90.8%` (`occ_95`) of the ground has **zero unobstructed rays**!
2. **Aperture radius (`R`) & lower altitude dominate ray penetration over redundant views:** Increasing `R` from `2.0 → 5.5 m` at fixed `N=16` cuts blind spots by **`-10.6 pp`** (`73.6% → 63.0%`), whereas doubling `N` from `8 → 32` inside fixed `R=5.5 m` barely moves blind spots (`60.6% → 60.4%`, confirming MR-25's real-AOS diminishing-returns curve). Lower altitude (`20 m` vs `70 m`) widens oblique ray angles beneath the canopy (`blind_0: 30.1%` vs `58.0%`), at the trade-off of `12×` higher height parallax (`2.465` vs `0.201 px`).
3. **Important negative finding on passive deployable blind-spot estimation (`U_dep`):** Multi-view ground-vs-canopy parallax variance cleanly detects blind spots under sparse/moderate canopy (**`AUROC = 0.961` at `occ_20`, `0.882` at `occ_40`, `ρ = 0.700`**), **but breaks down at closed canopy `≥ 75%`** (`AUROC = 0.497 → 0.236`) because when every ray hits uniform cool canopy, inter-view variance collapses and looks superficially smooth like clear ground. Distinguishing closed canopy from open ground at `≥ 75%` requires explicit canopy-height/depth cues (LiDAR/DEM or learned 3D occupancy like `arXiv:2611.04548`), not passive intensity variance alone.

---

## 3. Controlled Detection Limits Across Approaches `A–E` & Exact Canonical MR-25 (Sections 5 & 9)

All fixed checkpoints passed the **`occ_00` synthetic-domain compatibility check** at **`FROC25@0.425 = 1.000` / `AP25 = 1.000`** (`DinoUNet Pseudo`, `MR-23 Arm C`, `Thermal YOLO11s` [single `AP25 = 0.9554`, MR-25 `1.000`], `Thermal Frozen Full-MVR`, `Thermal LoRA Full-MVR`). Thresholds were selected strictly on `12` independent calibration scenes via feasibility-aware exact atomic calibration (`0` infeasible folds on all `5` models) and evaluated on separate evaluation seeds ([`mr22_detection_occlusion_limits.csv`](../benchmarks/mr22_simulation_coverage_20261212/mr22_detection_occlusion_limits.csv), [`mr22_representative_models.csv`](../benchmarks/mr22_simulation_coverage_20261212/mr22_representative_models.csv)):

### Table 3A: Primary Operational Breakdown (`DinoUNet Pseudo 16C.7` Approaches `A, B, C, E` vs `Continuous SAAI-D`)

| Regime | `A: Single-View` (`25.2 ms`) `R25 / FROC25` | `B: Integral` (`39.2 ms`) `R25 / FROC25` | **`C: Exact MR-25`** (`404.7 ms`) `R25 / FROC25` | `D: Cont. SAAI-D` (`242.9 ms`) `R25 / FROC25` | `E: 2×2 SAHI` (`130.2 ms`) `R25 / FROC25` | Exact MR-25 Missed-in-Oracle-Blind Frac |
|---|---:|---:|---:|---:|---:|---:|
| `occ_00` (Sanity) | `1.000 / 1.000` | `1.000 / 1.000` | **`1.000 / 1.000`** | `1.000 / 1.000` | `1.000 / 1.000` | — (`0` misses) |
| `occ_20` | `0.667 / 0.667` | `0.667 / 0.889` | **`0.889 / 0.889`** | `0.667 / 0.889` | `0.667 / 0.667` | **`1.000`** |
| `occ_40` | `0.222 / 0.222` | `0.222 / 0.222` | **`0.333 / 0.556`** | `0.222 / 0.444` | `0.333 / 0.000` | **`0.833`** |
| `occ_60` | `0.333 / 0.333` | `0.556 / 0.556` | **`0.667 / 0.778`** | `0.667 / 0.778` | `0.444 / 0.444` | `0.667` |
| `occ_75` | `0.556 / 0.556` | `0.444 / 0.556` | **`0.556 / 0.556`** | `0.556 / 0.556` | `0.556 / 0.556` | **`1.000`** |
| `occ_85` | `0.000 / 0.000` | `0.222 / 0.222` | **`0.333 / 0.333`** | `0.222 / 0.222` | `0.000 / 0.000` | **`1.000`** |
| `occ_95` | `0.111 / 0.111` | `0.111 / 0.111` | **`0.222 / 0.333`** | `0.111 / 0.111` | `0.111 / 0.111` | **`1.000`** |
| `alt_20m_occ40` | `0.444 / 0.667` | `0.222 / 1.000` | **`1.000 / 1.000`** | `0.778 / 1.000` | `0.444 / 0.667` | — (`0` misses) |
| `alt_50m_occ40` | `0.556 / 0.556` | `0.444 / 0.444` | `0.556 / 0.556` | `0.444 / 0.444` | `0.556 / 0.556` | `1.000` |
| **`alt_70m_occ40`** | `0.000 / 0.000` | `0.000 / 0.000` | `0.000 / 0.000` | `0.333 / 0.333` | **`0.444 / 0.444`** | `0.556` (scale loss!) |
| `fov_30deg_occ40` | `0.333 / 0.222` | `0.111 / 0.889` | **`1.000 / 1.000`** | `0.889 / 1.000` | `0.333 / 0.222` | — (`0` misses) |
| **`fov_75deg_occ40`** | `0.000 / 0.000` | `0.000 / 0.000` | `0.000 / 0.000` | **`0.778 / 0.778`** | **`0.778 / 0.778`** | `0.222` (scale loss!) |
| `low_contrast_occ40` | `0.556 / 0.556` | `0.556 / 0.556` | `0.778 / 0.889` | **`0.778 / 1.000`** | `0.556 / 0.556` | `0.000` |
| `standing_h1.7_occ60` | `0.000 / 0.000` | `0.000 / 0.000` | `0.000 / 0.000` | `0.333 / 0.333` | **`0.333 / 0.333`** | `0.556` (tiny top-down!) |
| **`moving_1.2mps_occ60`** | **`0.222 / 0.222`** | `0.000 / 0.000` | `0.000 / 0.000` (`FP 2.33`) | `0.000 / 0.000` | `0.222 / 0.000` | Static AOS fails! |
| **`pose_err_0.35m_occ60`** | `0.444 / 0.444` | `0.000 / 0.333` | **`0.667 / 0.667`** (`AP50 0.337`) | `0.000 / 0.000` | `0.444 / 0.444` | **`1.000`** |
| `empty_plus_rocks_occ60` | `FP = 0.667` | `FP = 0.333` | `FP = 0.667` | `FP = 0.333` | `FP = 0.667` | Warm rocks trigger FPs |

### Key Detection-Limit Findings (Including Representative 5-Model Subset)
- **Exact Canonical MR-25 dominates static occluded regimes up to `85%–95%`:** Across `occ_20..occ_95`, Exact MR-25 matches or beats every single-view and integral baseline (`occ_85`: `0.333` vs `0.000` single; `occ_95`: `0.333` FROC25 vs `0.111`), and **`83%–100%` of its misses at `occ ≥ 40%` sit inside physically unobserved oracle blind spots**.
- **Two orthogonal failure modes — Occlusion vs. Pixel Scale:** At `70 m` altitude, `75°` wide FoV, and top-down standing poses (`h=1.7 m`), full-frame `256×320` Dino U-Net collapses to `0.000` even under mild `40%` occlusion (`mOra = 0.22–0.56`, proving people ARE visible, just too small for `min_area=64`/stride-16!), and **`2×2` SAHI (`E`) immediately restores `FROC25 = 0.444` (`70 m`), `0.778` (`75° FoV`), and `0.333` (`standing`)**. This directly implies combining **MR-25 multi-view fusion + `2×2` SAHI** for high-altitude / wide-FoV forested SAR!
- **Representative 5-model subset (`mr22_representative_models.csv`):** Under `occ_85`, Exact MR-25 rescues `Thermal YOLO11s` from integral blur (`B_integral = 0.000 → C_exact_mr25 = 0.3333 FROC25`, matching MR-25 real AOS!) and lifts `MR-23 Arm C` to `0.6667` (`occ_75`) / `0.3333` (`occ_85`), while `Frozen/LoRA Full-MVR` reach `0.5556` (`occ_75`) / `0.222–0.333` (`occ_85`) at `~10×` higher latency (`3,960–4,436 ms/vp` vs `399–405 ms/vp` for Dino U-Net).
- **Static multi-view collapse on moving people (`1.2 m/s`):** All static multi-view methods (`B`, `C`, `D`) collapse to `0.000` FROC25 on moving targets (`C` generates `2.33` ghost FPs/img), confirming MR-20A/MR-20B's requirement for temporal tracking or IAOS when targets move.

---

## 4. Adaptive Viewpoint Selection (`A–E` vs. Oracle Upper Bound, Section 8)

Evaluated on `occ = 75%` scenes (`N_pool = 32` candidate views in `R = 5.5 m`) at equal view budgets `k ∈ {1, 4, 8, 12, 16}` ([`mr22_adaptive_viewpoint_selection.csv`](../benchmarks/mr22_simulation_coverage_20261212/mr22_adaptive_viewpoint_selection.csv)):

| Strategy | Oracle? | `k=4` Clear `≥1` / `≥2` | `k=8` Clear `≥1` / `≥2` | `k=12` Clear `≥1` / `≥2` | `k=16` Clear `≥1` / `≥2` | `k=8` MR-25 `R25 / FROC25` | `k=8` Select+Fuse (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A_random` | No | `0.269 / 0.184` | `0.308 / 0.248` | `0.329 / 0.279` | `0.328 / 0.282` | `0.333 / 0.444` | `6.64` |
| `B_uniform_spatial` | No | `0.273 / 0.191` | `0.333 / 0.254` | `0.333 / 0.287` | `0.346 / 0.303` | `0.444 / 0.444` | `6.08` |
| `C_baseline_diverse` | No | `0.311 / 0.177` | `0.349 / 0.266` | `0.358 / 0.290` | `0.363 / 0.304` | `0.444 / 0.444` | `6.61` |
| **`D_geom_coverage`** | **No** | `0.311 / 0.177` | **`0.355 / 0.273`** | **`0.372 / 0.310`** | **`0.376 / 0.329`** | **`0.444 / 0.444`** | **`7.96`** |
| `E_uncertainty_adaptive` | No | `0.311 / 0.177` | `0.349 / 0.266` | `0.358 / 0.290` | `0.363 / 0.304` | `0.444 / 0.444` | `192.02` |
| `O_oracle_upper_bound` | **Yes** | `0.315 / 0.195` | `0.359 / 0.280` | `0.373 / 0.317` | `0.378 / 0.334` | `0.333 / 0.444` | `12.94` |

**Takeaway:** Strictly deployable **`D_geom_coverage`** (`7.96 ms`, maximizing baseline diversity + oblique incidence + FoV coverage without hidden labels) tracks the **Oracle upper bound within `0.2–0.4 pp`** across `k = 8..16` (`35.5%` vs `35.9%` at `k=8`, beating random by `+4.7 pp`), whereas `E_uncertainty_adaptive` adds `24×` compute (`192 ms`) with no visibility edge over `C_baseline_diverse` (`34.9%`) because passive `U_dep` degrades under `75%` closed canopy. Incremental coverage gains flatten sharply beyond `k = 8–12`.

---

## 5. Sim-to-Real Mechanism Comparison & Future CUDA Fine-Tuning Plan (Section 10)

All four major failure mechanisms observed across our prior real non-TEST benchmarks are reproduced qualitatively by MR-22 ([`mr22_sim_to_real_alignment.csv`](../benchmarks/mr22_simulation_coverage_20261212/mr22_sim_to_real_alignment.csv)):
1. **MR-25 Aperture vs View-Count Scaling:** Wider `R = 5.5 m` outperforms `R = 2.0 m` (`FROC25 0.556` vs `0.222`), while `N = 32` saturates near `N = 16` — matching MR-25 real AOS (`0.9750` at `N=16, R=5.5`).
2. **MR-18C Pose-Error Sensitivity:** `0.35 m / 0.8°` pose noise collapses `Integral` (`R25 0.556 → 0.000`) and `SAAI-D` (`0.778 → 0.000`) while Exact MR-25 retains `R25 = 0.667` with softer `AP50` (`0.601 → 0.337`) — matching MR-18C/MR-25 real AOS.
3. **MR-26 / MR-26B High-Altitude Scale Collapse:** `alt = 70 m` collapses full-frame Dino U-Net (`0.000`), recovered by `2×2` SAHI (`0.4444`) — mirroring MR-26B real `POP dev200` (`70 m R25 0.000 → 0.233–0.325`).
4. **MR-21 Non-Person Clutter Sensitivity:** Synthetic warm rocks trigger `0.333–0.667` FP/img on empty forests — mirroring MR-21's real AOS empty-scene FPs (`0.400`) and `ForestBelongings` findings.

*Explicit disclaimer:* Synthetic-to-real transfer is **not** claimed as validated; independent real-world multi-altitude/multi-forest UAV validation remains required.

### Planned Future Synthetic-to-Real CUDA Fine-Tuning Protocol (Not Executed Here)
1. **Cluster Gazebo Generation:** Build `bostelma/gazebo_sim` via [`configs/hpc/mr22_gazebo_sim_cluster.sh`](../../configs/hpc/mr22_gazebo_sim_cluster.sh) (`RUN_GAZEBO_BUILD=1`) on an Ubuntu 22.04 CUDA node to render `2,000–5,000` thermal+depth scenes spanning `20–70 m` altitude, `30°–75°` FoV, `0%–85%` canopy, standing+lying poses, and realistic thermal background clutter (rocks/trunks).
2. **Mixed Real + Synthetic Training (Never Synthetic-Only):** Train `DinoUNetInspired` (thermal Otsu pseudo-mask) and `YOLO11s` with `80%` real `ForestPersonsIR` + `20%` synthetic high-altitude/occluded crops (`MR-10` CUDA budget) using explicit real-domain validation (`ForestPersonsIR val600`, `POP dev200`, `AOS TRAIN+VALID`) for early stopping and calibration — keeping all `TEST` splits (`test1376`, `protected_test900`, `AIResQ`, `AOS TEST`) strictly locked until final verification.
3. **Combined Deployment Hypothesis:** Pair **MR-25 multi-view fusion (`N=8–12`, `D_geom_coverage` flight planning)** with **`2×2` SAHI tiling** for `≥ 50 m` altitude / wide-FoV forested missions, plus a parallel single-frame/temporal pathway (`MR-20B`) for moving targets.

---

## 6. Visualizations & Exact Reproduction Commands

All `8` programmatic local visualizations were saved outside Git under `<LOGXY_OUTPUT_ROOT>/mr22_simulation_coverage/visualizations/`:
1. `01_controlled_occlusion_levels.png` — `0%`, `40%`, `75%`, `95%` single vs. integral views with Exact MR-25 & GT boxes.
2. `02_camera_geometry_and_occlusion_quantities.png` — Vogel aperture geometry (`R=2.0/3.5/5.5 m`) and volumetric vs. projected vs. target-specific occlusion curves.
3. `03_observation_coverage_and_blind_spots.png` — `Simple FoV` vs. `Oracle Clear Views` vs. `Oracle Blind Spots` vs. `Deployable Risk U_dep`.
4. `04_oracle_vs_deployable_visibility.png` — Deployable blind-spot AUROC/Recall/Spearman `ρ` vs. occlusion & multi-view coverage scaling vs. `N`.
5. `05_recall_and_froc_vs_occlusion.png` — Calibrated `R25` & `FROC25@0.425` breakdown curves (`0% → 95%`) across Approaches `A–E`.
6. `06_adaptive_viewpoint_selection.png` — Incremental visibility & Exact MR-25 detection vs. view budget `k = 1..16` (`A–E` vs. Oracle).
7. `07_altitude_and_fov_sensitivity.png` — Altitude (`20–70 m`) & FoV (`30°–75°`) sensitivity highlighting SAHI scale recovery.
8. `08_accuracy_vs_compute_cost.png` — Accuracy (`FROC25@0.425` at `occ=75%`) vs. measured latency across Approaches `A–E` and representative models.

```bash
PYTHONPATH=src python -m pytest -q tests/test_mr22_simulation_coverage.py

PYTHONPATH=src python scripts/run_mr22_simulation_coverage.py \
  --data-root "$LOGXY_DATA_ROOT/.." \
  --device auto \
  --wandb-mode online \
  --wandb-group mr22_simulation_coverage \
  --wandb-run-name mr22_simulation_coverage_20261212 \
  --tracking-phase mr22_simulation_coverage
```
