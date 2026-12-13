# Multi-View + Multi-Modal RGB–Thermal Simulation Technical Report (`MR-29`)

**Date:** 2026-12-13
**Research Stage:** `MR-29` — Multi-View + Multi-Modal RGB–Thermal Volumetric AOS Simulation
**Online W&B Run (Aggregate-Only):** [`r8w4sb31`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/r8w4sb31) (`mr29_mv_mm_simulation_20261213_final`, group `mr29_multiview_multimodal_simulation`; 5 aggregate tables + 3 native bar charts, zero image/weight uploads)
**Cumulative Benchmark Workbook:** `LogXY_Benchmark_20261213_mr29.xlsx` (**75 sheets**; preserved all 73 prior sheets from `LogXY_Benchmark_20261213_mr28.xlsx`, adding `MR29_MV_MM_Simulation` and `MR29_Env_Geom_SAHI_Vis`)
**Code & Tests:** [`src/forestpersons/mr29_multiview_multimodal_simulation.py`](../../src/forestpersons/mr29_multiview_multimodal_simulation.py), [`scripts/run_mr29_multiview_multimodal_simulation.py`](../../scripts/run_mr29_multiview_multimodal_simulation.py), [`tests/test_mr29_multiview_multimodal_simulation.py`](../../tests/test_mr29_multiview_multimodal_simulation.py)
**Sanitized Exports:** [`docs/benchmarks/mr29_multiview_multimodal_simulation_20261213/`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/) (`14` CSVs + `mr29_summary.json`)
**Guardrails:** Zero retraining; SHA-256 verified fixed checkpoints; exact FP32 thermal probability maps preserved; canonical `MR-25` and `MR-28` implementations strictly unmodified; protected real-world `TEST` partitions strictly hard-blocked; **all metrics below are explicitly labeled synthetic and are never claimed as real-world dense-canopy UAV validation.** Stopped after `MR-29` without starting `MR-30` (AOS Drone Swarm Simulation).

---

## 1. Primary-Source Audit of Official AOS Simulation Resources

Full inventory: [`mr29_official_sim_inventory.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_official_sim_inventory.csv).

Direct inspection of Davide's official AOS Training Database (`README.txt`, rev `27_10_2023`, Google Drive folder `1UC6sGGWkRpJjqyYOnqByaa_mxeucFmqJ`) revealed a decisive primary-source finding:
- The release comprises **6 monolithic `.7z` archives** (`batch_20230912_part{1,2}.7z`, `batch_20230919_part{1,2}.7z`, `batch_20231027_part{1,2}.7z`, `5,500` simulations each = `33,000` total).
- **It is strictly THERMAL-ONLY:** each simulation writes `13` files — `R_S_pose_0..10_thermal.png` (11 nadir thermal views along a 1D linear `-5..+5 m` aperture at fixed `35 m` altitude), `R_S_GT_pose_0_thermal.png` (forest-free thermal reference image), and `R_S_Parameters.txt` (`0/100/200` trees/ha, `laying`/`sitting`/`idle`/`no person`, `(x,y,z,rot)`, ambient light `0.5–1.0`, sun azimuth `0–45°`, ground temp `260–312 K`, tree-top temp `295–312 K`).
- **Zero RGB images, zero depth maps, zero 2D bounding-box files, and no tiny downloadable slice** exist in the 33k Google Drive release. Meanwhile `bostelma/gazebo_sim` requires Ubuntu 22.04 + Apptainer (unsupported natively on Apple M4 macOS ARM64), `tensorware/aos-simulation` is an interactive WebGL stylized-RGB GUI without thermal, and `JKU-ICG/AOS` `LFR` requires Windows Visual Studio / C++ / Python 3.7.9 with `F0` overlapping protected `TEST/F0`.
- **Action taken:** We did **not** download the 33k `.7z` archives. Instead, we extended our verified `MR-22` 3D volumetric forest simulator (`mr29_multiview_multimodal_simulation.py`) with **physically independent paired RGB + Thermal rendering** (mottled humus/leaf-litter/moss forest floor, 3D canopy cast shadows from directional sunlight, realistic non-neon outdoor clothing vs. camouflage, articulated lying/sitting/standing human limbs, warm sunlit rocks rendered as grey boulders in RGB, RGB logs/packs clutter, `100`/`200` trees/ha stands, terrain relief, and `270–310 K` ambient temperature) directly mirroring the official Gazebo environmental ranges.

---

## 2. Synthetic-Domain Compatibility Verification (7 Fixed Checkpoints)

Before running the full benchmark, all 7 SHA-256-verified fixed checkpoints (zero retraining) were evaluated on `6` independent unobstructed & low-occlusion (`occ_00` + `occ_20`, `18` person GTs) single-view paired `512×512` scenes ([`mr29_synthetic_compatibility.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_synthetic_compatibility.csv)):

| Model (Fixed SHA-256) | Modality | Source Thr | `AP25` | `AP50` | `FROC25@0.425` | `R25@src` | `FP25@src` | `Cand R25` Ceiling | Compatible? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rgb_lora_full_mvr` (`67cca34f`) | RGB | `0.59` | **`0.542`** | `0.471` | **`0.500`** | `0.500` | `0.333` | `0.611` | **Yes** |
| `rgb_frozen_full_mvr` (`6843d1d5`) | RGB | `0.59` | `0.516` | **`0.504`** | `0.444` | `0.444` | `0.667` | `0.611` | **Yes** |
| `rgb_yolo11s_train5000` (`cf30fae2`) | RGB | `0.04` | **`0.574`** | `0.427` | `0.389` | **`0.722`** | `2.667` | **`0.778`** | **Yes** |
| `dino_unet_pseudo_16c7` (`2fede9b9`) | Thermal | `0.99` | **`0.723`** | `0.162` | **`0.722`** | **`0.722`** | `0.000` | **`0.722`** | **Yes** |
| `thermal_lora_full_mvr` (`1c9b9d14`) | Thermal | `0.58` | **`0.723`** | **`0.723`** | **`0.722`** | `0.611` | `0.000` | `0.722` | **Yes** |
| `thermal_frozen_full_mvr` (`62f8b89a`) | Thermal | `0.61` | `0.662` | `0.662` | `0.667` | `0.556` | `0.000` | `0.722` | **Yes** |
| `thermal_yolo11s` (`92258ecd`) | Thermal | `0.02` | `0.661` | `0.584` | `0.667` | **`0.722`** | `0.000` | `0.722` | **Yes** |

*Compatibility interpretation:* All 7 fixed checkpoints passed the synthetic-domain compatibility gate without retraining (note that in `occ_20`, `5/18` persons sit behind canopy in nadir view 0, placing the single-view thermal physical ceiling at `13/18 = 0.722`). Compared to real `AOS 4024677` raw RGB (`AP25 = 0.030`), synthetic clean-floor RGB yields higher raw RGB compatibility (`AP25 = 0.516–0.574`) while still collapsing sharply once canopy occlusion rises (`AP25 = 0.037` across `20%–85%` occlusion), preserving the authentic thermal-primary / RGB-integral operational dynamic observed in real `MR-27A` and `MR-28`.

---

## 3. Pooled Synthetic Benchmark (20%–85% Canopy Occlusion, Systems A–H)

Calibrated strictly on `12` separate calibration scenes (`<= 0.425 FP/image`, `0` infeasible systems) and evaluated on `15` matched positive evaluation scenes (`occ ∈ {20%, 40%, 60%, 75%, 85%}`, `45` person GTs) plus `3` empty-forest + warm-rock distractor scenes (`occ = 60%`). Primary model pair: **`RGB LoRA Full-MVR + Thermal DinoUNet Pseudo (16C.7)`** ([`mr29_final_candidate_comparison.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_final_candidate_comparison.csv)).

| System (SYNTHETIC 20%–85% Occlusion) | `AP25` | `AP50` | `AP75` | `R25` | `FP25` | `FROC25@0.425` | `FROC50@0.425` | `Empty+Rock FP` | `ΔR25 vs MR-25 [95% CI]` | `ΔR50 vs MR-25 [95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A:** RGB Single-View | `0.037` | `0.007` | `0.000` | `0.022` | `0.467` | `0.022` | `0.000` | `0.333` | `-0.511 [-0.689, -0.333]` | `-0.133 [-0.267, -0.022]` |
| **B:** Thermal Single-View | `0.317` | `0.080` | `0.000` | `0.244` | `0.000` | `0.311` | `0.089` | `0.333` | `-0.289 [-0.467, -0.111]` | `-0.044 [-0.156, +0.044]` |
| **C:** RGB Geometric Multi-View | `0.068` | `0.007` | `0.002` | `0.000` | `0.400` | `0.000` | `0.000` | `0.000` | `-0.533 [-0.711, -0.356]` | `-0.133 [-0.267, -0.022]` |
| **C2:** RGB Matched AOS Integral | `0.376` | `0.254` | `0.000` | `0.156` | `0.133` | `0.267` | `0.178` | `0.333` | `-0.378 [-0.578, -0.178]` | `+0.000 [-0.111, +0.111]` |
| **D:** Thermal Geometric MV — **Exact MR-25** | `0.524` | `0.054` | `0.000` | `0.533` | `1.000` | `0.444` | `0.067` | `1.333` | `0.000 [ref]` | `0.000 [ref]` |
| **E:** Single-View RGB–Thermal Fusion | `0.327` | `0.185` | `0.030` | `0.244` | `0.000` | `0.311` | `0.200` | `0.333` | `-0.289 [-0.467, -0.111]` | `+0.044 [-0.089, +0.178]` |
| **F:** **Max-Recall MV+MM Thermal-Primary Rescue** | `0.548` | `0.305` | **`0.036`** | `0.422` | **`0.000`** | **`0.533`** | `0.311` | **`0.667`** | `-0.111 [-0.244, +0.000]` | `+0.178 [+0.022, +0.333]` |
| **G:** **Alignment-Tolerant WBF MV+MM** | **`0.564`** | `0.307` | **`0.036`** | **`0.556`** | `1.133` | **`0.533`** | `0.311` | `1.333` | **`+0.022 [-0.022, +0.089]`** | `+0.222 [+0.067, +0.378]` |
| **H:** **Max-Localization MM→MV Box Consensus** | `0.530` | **`0.417`** | `0.016` | `0.533` | `0.933` | `0.511` | **`0.400`** | `1.333` | `0.000 [0.000, 0.000]` | **`+0.311 [+0.133, +0.489]`** |

**Core Synthesis:**
- Every Multi-View + Multi-Modal pipeline (`F`, `G`, `H`) **beat Thermal Geometric Multi-View (`D: Exact MR-25`) on pooled `FROC25@0.425` (`+6.7` to `+8.9 pp`), `AP25` (`+0.6` to `+4.0 pp`), `AP50` (`5.6×` to `7.7×`), and `FROC50@0.425` (`4.6×` to `6.0×`)**.
- **`F` (Maximum-Recall MV+MM)** achieved **`FP25 = 0.000`** on positive occluded forests AND **halved warm-rock empty-forest FP (`1.333 → 0.667`)** while raising `FROC25` from `0.444 → 0.533`; **`G` (Alignment-Tolerant WBF)** matched `FROC25 = 0.533` with highest `AP25 = 0.564` and `R25 = 0.556`; **`H` (Maximum-Localization MM→MV)** led strict localization across the board (**`AP50 = 0.417 [7.7× MR-25]`, `FROC50 = 0.400 [6.0×]`, `ΔR50 = +0.311 [+0.133, +0.489]`**).
- Across secondary model pairs ([`mr29_model_pair_comparison.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_model_pair_comparison.csv)), **`RGB LoRA Full-MVR + Thermal DinoUNet Pseudo`** led `AP25` (`G: 0.836`) and `AP50`/`FROC50` (`H: 0.394 / 0.407`), ahead of `RGB Frozen Full-MVR + DinoUNet Pseudo` (`G: 0.817`, `H: 0.295 / 0.333`) and `RGB YOLO11s + DinoUNet Pseudo` (`G: 0.784`, `H: 0.069 / 0.000`, though YOLO11s matched `FROC25 = 0.704` on `F`/`G`).

---

## 4. Key Sensitivity Findings Across Controlled Stress Regimes

### 4.1 Occlusion, Vegetation Stands (`100` & `200` Trees/ha), View Count & Aperture
- **Occlusion (`0% → 95%`, [`mr29_occlusion_sensitivity.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_occlusion_sensitivity.csv)):** `FROC25` holds steady at `0.667–1.000` through `0%–60%` canopy (with `H` sustaining `AP50 = 0.518–0.663` vs. `MR-25` `0.000–0.059`), then drops sharply at `75%` (`0.333`), `85%` (`0.222`), and `95%` (`0.000`, `target_ray_occ = 1.000`).
- **Discrete Tree Stands ([`mr29_vegetation_sensitivity.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_vegetation_sensitivity.csv)):** On official-density `100 trees/ha` (`proj_cov = 0.229`) and `200 trees/ha` (`proj_cov = 0.384`, uniform & clumped), `FROC25 = 0.778–0.889` across `D/F/H`, while **`H` surges `AP50` to `0.772` (`100/ha`) and `0.881` (`200/ha` uniform & clumped)** versus `MR-25`'s `0.119–0.228`.
- **View Count & Aperture ([`mr29_view_aperture_sensitivity.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_view_aperture_sensitivity.csv)):** At `occ = 60%`, `FROC25` climbs `0.556 (k=1) → 0.667 (k=2..12) → 0.778 (k=16)`; wider aperture `R = 5.5 m` (`FROC25 = 0.778`) clearly outperforms `R = 2.0 m` and `3.5 m` (`0.556`), and **`H` reaches `AP50 = 0.663` already at `k = 4` views**.

### 4.2 Environmental Stress: Temperature (`270–310 K`), Camouflage, Shadows, Warm Rocks & Pose
Full table: [`mr29_environmental_sensitivity.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_environmental_sensitivity.csv).
- **Ambient Temperature (`270 K → 304 K → 310 K`):** From cold winter (`270 K`) to warm summer (`304 K`), `D/F/G/H` stay strong (`FROC25 = 0.778 → 0.667`, `H AP50 = 0.772 → 0.462`). At **hot near-isothermal `310 K` + low contrast**, thermal visibility collapses (`0.691` geometric → `0.219` thermal vs. `0.654` RGB), causing thermal-anchored `D`, `F`, and `H` to score **`0.000`** — whereas **`G` (`E_wbf_align_tol`) rescues detection via RGB (`AP25 = 0.711`, `AP50 = 0.488`, `FROC25@0.425 = 0.444`)!**
- **Warm Sunlit Rocks (`warm_rocks_occ40` & `empty_forest_warm_rocks_occ60`):** Hot boulders tie/outrank humans in thermal confidence, collapsing thermal-confidence-ranked `D` and `H` to **`FROC25 = 0.000`** (`FP25 = 1.667`), whereas **`F` and `G` jump to `FROC25 = 0.444`** (`AP25 0.542 → 0.714`) because RGB corroborates humans while ignoring boulders — and `F` cuts empty-forest warm-rock FPs in half (`1.333 → 0.667`).
- **RGB Camouflage & Low Sun Shadows:** Under olive-drab RGB camouflage (`rgb_camouflage_occ40`), thermal preserves recall (`D/F/H FROC25 = 0.556`, `G = 0.667`) while RGB still improves `5/5` matched boxes (`H AP50 = 0.555` vs. `MR-25 0.000`). Under low `22°` sun + heavy canopy shadows, `H` achieves **`AP50 = 0.945 / FROC50 = 1.000`**.
- **Honest Negative — Upright Pose Scale Collapse (`sitting` / `standing` at `35 m`):** Top-down sitting/standing cross-sections shrink below full-frame `256×320` `DinoUNet Pseudo` (`min_area = 64`), collapsing `D/F/H` to `0.000` (`G` recovers minor `AP25 = 0.131` on `sitting` via RGB).

### 4.3 Geometry, Alignment, Terrain Relief & Bounded `2×2` SAHI Recovery
- **Geometry & Alignment ([`mr29_geometry_alignment_robustness.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_geometry_alignment_robustness.csv)):** `F` (`MV→MM`) is nearly invariant to `2–4 px` RGB shift (`AP50 = 0.480`, `FROC25 = 0.889`) and loses only `-7.8 pp AP50` at `8 px`, while `H` (`MM→MV`) drops `-10.9 pp AP50` at `2–8 px` (still `0.409` vs `MR-25 0.059`). Under `0.35 m / 0.8°` pose noise, `F` cuts `FP25` by `5×` (`1.667 → 0.333`) while maintaining `FROC25 = 0.667`; under `2.0 m` terrain relief, `H` preserves `AP50 = 0.536` (`FROC50 = 0.556`) vs `MR-25 0.168`.
- **High-Altitude & Wide-FoV `2×2` SAHI ([`mr29_sahi_high_altitude.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_sahi_high_altitude.csv)):** Pooled across `50 m`, `70 m`, and `75° FoV` (`27` GTs), full-frame pipelines collapse (`FROC25 = 0.000–0.037`). Fixed `2×2` SAHI rescues all three pipelines:
  - `MR-25 + 2×2 SAHI`: `FROC25 0.037 → 0.667`, `AP50 0.000 → 0.046`, **`FP25 = 2.444`** (`101 ms/view`).
  - **`Max-Recall (F) + 2×2 SAHI`:** **`FROC25 0.000 → 0.667`**, **`AP50 0.000 → 0.330` (`7.2×` MR-25+SAHI)**, **`R25 = 0.630 @ FP25 = 0.000` (eliminates 100% of SAHI's thermal FP explosion!)** (`774 ms/view`).
  - **`Max-Loc (H) + 2×2 SAHI`:** **`FROC25 0.037 → 0.667`**, **`AP50 0.000 → 0.526` (`11.5×`)**, **`FROC50 0.000 → 0.556` (`15×`)**, with `FP25 = 2.444`.

### 4.4 Visibility, Blind Spots & Moving-Person Stress (Feeding `MR-30` Drone Swarm Simulation)
- **Blind Spots vs. Detector Failures ([`mr29_visibility_blindspot_analysis.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_visibility_blindspot_analysis.csv)):** Simple FoV falsely claims `1.000` coverage even when `67.7%` (`occ_75`) to `94.0%` (`occ_95`) of ground cells are physical blind spots. At `occ_20`, `occ_60`, `occ_75`, and `occ_95`, **`100%` (`3/3`), `100%` (`2/2`), `85.7%` (`6/7`), and `100%` (`9/9`)** of MR-25 misses sit in **oracle physical blind spots**, whereas at `alt_70m` (`6/9` visible misses) and `310 K` hot thermal (`9/9` visible misses) the failures are **detector scale/contrast failures**, not physical occlusion.
- **Moving-Person Collapse ([`mr29_moving_person_sensitivity.csv`](../benchmarks/mr29_multiview_multimodal_simulation_20261213/mr29_moving_person_sensitivity.csv)):** Sequential multi-view AOS (`dt = 0.15 s/view`) drops from `FROC25 0.778–0.889` (`0 m/s`) → `0.556` (`0.6 m/s`) → **`0.000–0.111` (`1.2 m/s`)** with `FP25` exploding to **`1.33–2.67` ghost boxes** (while single-view thermal `B` keeps `FROC25 = 0.667 @ 0.000 FP`). This directly motivates **simultaneous multi-drone swarm capture (`MR-30`)** where synchronized drones capture multi-view geometry at `Δt ≈ 0`!

---

## 5. Explicit Answers to All 12 Main Scientific Questions (Section 13)

1. **Does Multi-View + Multi-Modal Fusion outperform thermal-only Geometric Multi-View under controlled simulation?**
   **Yes.** Across pooled `20%–85%` canopy occlusion, `F` and `G` improve `FROC25@0.425` by **`+8.9 pp` (`0.444 → 0.533`)**, `F` eliminates positive-scene FPs (`1.000 → 0.000`) and halves warm-rock empty FPs (`1.333 → 0.667`), and `H` boosts `AP50` **`7.7×` (`0.054 → 0.417`)** and `FROC50` **`6.0×` (`0.067 → 0.400`)**.
2. **How quickly does performance degrade as vegetation and occlusion increase?**
   Detection remains high from `0%` to `60%` projected canopy (`FROC25 1.000 → 0.778`), then degrades steeply once multi-view blind spots exceed `60%` (`75%`: `0.333`; `85%`: `0.222`; `95%`: `0.000`).
3. **Does RGB remain useful under dense vegetation, or does thermal dominate?**
   **Thermal dominates raw recall above `60%` occlusion**, while matched-integral / multi-view RGB continues providing **strict localization gains (`+22–31 pp AP50`) up to `85%` occlusion** whenever at least partial viewing gaps exist.
4. **Under which conditions is RGB most useful for localization?**
   At `20–35 m` altitude, `0%–60%` canopy (including `100` and `200` trees/ha stands and low-sun shadow scenes), and under `2×2` SAHI at `50–70 m` / `75°` FoV — where RGB expands tight thermal cores to full-body extent (`H AP50 0.518–0.945`, `mean ΔIoU +0.061 to +0.136`, `29:1` box improvements across `occ 0%–75%`).
5. **Can multimodal fusion recover genuinely missed persons?**
   **Yes — specifically when thermal contrast degrades (hot `310 K` near-isothermal summer),** where `G` (`E_wbf_align_tol`) recovers `AP25 = 0.711 / FROC25 = 0.444` vs. `0.000` for thermal-only `MR-25`. Under normal cool/moderate thermal contrast (`270–286 K`), multi-view thermal already hits the physical visibility ceiling (`0` additional RGB-only recoveries at fixed operating point).
6. **Does multimodal fusion reduce or increase false positives caused by warm objects and vegetation?**
   **`F` (Thermal-Primary RGB Rescue) REDUCES warm-rock FPs** (`empty_FP 1.333 → 0.667`, pooled `FP25 1.000 → 0.000`, `pose_err FP25 1.667 → 0.333`, and `warm_rocks FROC25 0.000 → 0.444`) because RGB corroborates humans but not boulders. Conversely, `G` and `H` inherit MR-25's thermal FP rate (`1.333` on empty warm-rock scenes) because they do not down-rank uncorroborated thermal peaks.
7. **Does the maximum-recall pipeline (`F`) remain preferable for search and rescue?**
   **Yes for balanced SAR FP control, warm-rock resilience, and SAHI high-altitude operation** (`FROC25 = 0.533`, `FP25 = 0.000`, `SAHI FP25 = 0.000`), **provided an adaptive hot-ambient (`≥ 305 K`) fallback to `G` (`E_wbf_align_tol`) is enabled** so RGB-only rescues are not suppressed when thermal contrast vanishes.
8. **Does the maximum-localization pipeline (`H`) retain its advantage under difficult environmental conditions?**
   **Yes across every static regime where thermal remains active** (`AP50`: `0.518` at `occ40`, `0.663` at `occ60`, `0.772/0.881` at `100/200` trees/ha, `0.945` low-sun shadows, `0.555` RGB camouflage, `0.536` `2 m` terrain relief, `0.526` `2×2` SAHI) — failing only when thermal contrast itself vanishes (`310 K`) or targets move rapidly (`1.2 m/s`).
9. **Does SAHI mitigate high-altitude pixel-scale limitations?**
   **Dramatically:** on pooled `50 m`, `70 m`, and `75°` FoV, `2×2` SAHI lifts `FROC25` from `0.000–0.037 → 0.667` across all three pipelines, and pairing `2×2` SAHI with `F` (`Max-Recall MV+MM`) suppresses thermal SAHI's FP explosion (`2.444 → 0.000`) while lifting `AP50` `7.2×` (`0.046 → 0.330`).
10. **How sensitive are the pipelines to camera geometry and alignment errors?**
    `F` tolerates `2–8 px` RGB misalignment cleanly (`FROC25 = 0.889`, `AP50 -0.0 to -7.8 pp`), `±1.0 m` focal error (`FROC25 = 0.778`), `0.35 m / 0.8°` pose noise (`FP25 5×` lower than MR-25), and `2.0 m` terrain relief; `H` loses `-10.9 pp AP50` at `2–8 px` RGB shift yet stays `7×` above MR-25 (`0.409` vs `0.059`).
11. **Which misses are attributable to physical blind spots rather than detector limitations?**
    In `occ_20/60/75/95`, `86%–100%` of MR-25 misses are **physical blind spots (`0` clear rays)**. In contrast, `alt_70m` (`6/9` visible misses), `sitting`/`standing` top-down poses (`35 m`), and `310 K` hot thermal (`9/9` visible misses) are **detector scale or thermal-contrast failures** solvable by `2×2` SAHI or RGB fallback (`G`).
12. **What findings should be carried directly into AOS Drone Swarm Simulation (`MR-30`, `doi:10.5281/zenodo.7472380`)?**
    1. **Synchronized multi-drone capture (`Δt ≈ 0`)** directly eliminates the sequential-view motion ghost failure (`1.2 m/s`: `FROC25 0.000`, `2.67 FP/img`) measured in MR-29.
    2. **Wide baseline spacing (`R ≥ 5.5 m`) and oblique viewing geometry (`D_geom_coverage`)** beat dense redundant views for penetrating `≥ 75%` canopy blind spots (`86%–100%` of dense misses are physical blind spots).
    3. **Carry both MR-28/MR-29 multimodal profiles (`F` + hot-ambient `G` fallback, and `H` for strict localization) plus conditional `2×2` SAHI at `≥ 50 m` / `75°` FoV** into multi-drone swarm fusion.
    4. **Audit Zenodo `7472380` (`11.66 GB`) structure & modality/GT metadata before any full download**, applying the same primary-source rigor used in MR-27A and MR-29.

---

## 6. Visualizations & Portable Reproduction

All `10` synthetic-labeled PNG visualizations are saved locally under `<LOGXY_OUTPUT_ROOT>/mr29_multiview_multimodal_simulation/visualizations/` (never uploaded to W&B):
1. `01_paired_synthetic_rgb_and_thermal_views.png`
2. `02_multiview_geometry_and_prediction_overlays.png`
3. `03_multimodal_rescue_and_failure_cases.png`
4. `04_recall_and_froc_vs_occlusion.png`
5. `05_ap50_and_froc50_vs_occlusion.png`
6. `06_environmental_temperature_and_fp_sensitivity.png`
7. `07_altitude_and_view_count_scaling.png`
8. `08_visibility_and_blindspot_maps.png`
9. `09_geometry_robustness_and_sahi_recovery.png`
10. `10_max_recall_vs_max_localization_comparison.png`

```bash
PYTHONPATH=src python -m pytest -q tests/test_mr29_multiview_multimodal_simulation.py

PYTHONPATH=src python scripts/run_mr29_multiview_multimodal_simulation.py \
  --data-root "$LOGXY_DATA_ROOT/.." \
  --device auto \
  --wandb-mode online \
  --wandb-group mr29_multiview_multimodal_simulation \
  --wandb-run-name mr29_mv_mm_simulation_20261213_final \
  --tracking-phase mr29_multiview_multimodal_simulation \
  --tracking-local-root "$LOGXY_OUTPUT_ROOT/experiment_tracking"
```
