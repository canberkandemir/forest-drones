# MR-20B — Through-Foliage Tracking with Airborne Optical Sectioning

- **Date:** `2026-12-12`
- **Roadmap Track:** `MR-20` (`MR-20B`, following completed `MR-25` geometric multi-view detection and `MR-20A` IAOS moving-person detection)
- **Primary Reference:** Nathan, R. J., Kurmi, I., Schedl, D. C., & Bimber, O. (2022), *Through-Foliage Tracking with Airborne Optical Sectioning*, *Journal of Remote Sensing* 2022, DOI `10.34133/2022/9812765`
- **Official Dataset Audited:** Zenodo `5680949` (`data.zip`, `360,635,032` bytes / `360.64 MB`, MD5 `74d4f2613b2dabba4d17c3bc7bd86345`, SHA-256 `78eeea71429c92d13b789f4a7fee3ce3e0138e3048c63311aead2b082f88f511`, CRC `OK`)
- **Implementation:** [`src/forestpersons/mr20b_tracking.py`](../../src/forestpersons/mr20b_tracking.py), [`scripts/run_mr20b_through_foliage_tracking.py`](../../scripts/run_mr20b_through_foliage_tracking.py), [`tests/test_mr20b_tracking.py`](../../tests/test_mr20b_tracking.py)
- **W&B Run (Online, Aggregate-Only):** [`ef2ldz30`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ef2ldz30) (`state: finished`, 3 logged aggregate tables + 5 native bar charts; zero raw media, datasets, checkpoints, or raw predictions uploaded)
- **Sanitized Repo Exports:**
  - [`docs/benchmarks/mr20b_summary_2026-12-12.json`](../benchmarks/mr20b_summary_2026-12-12.json)
  - [`docs/benchmarks/mr20b_synthetic_tracking_2026-12-12.csv`](../benchmarks/mr20b_synthetic_tracking_2026-12-12.csv)
  - [`docs/benchmarks/mr20b_real_set20_rx_rgb_2026-12-12.csv`](../benchmarks/mr20b_real_set20_rx_rgb_2026-12-12.csv)
  - [`docs/benchmarks/mr20b_real_set20_per_set_2026-12-12.csv`](../benchmarks/mr20b_real_set20_per_set_2026-12-12.csv)
- **Local Artifacts (outside Git):** `LogXY_Benchmark_20261212_mr20b.xlsx` (`59` sheets, extending MR-20A's `57`-sheet workbook with `MR20B Syn_Track_SAR_MOT` and `MR20B Real_SET20_RX_RGB`) and `8` PNG visualizations under `outputs/mr20b_through_foliage_tracking/visualizations/`
- **Hard Guardrails Honored:** Zero new model training, zero protected `TEST` partition access, zero fabricated annotations on real unannotated imagery, zero manual annotation, action-free DINO-WM not repeated, `trACT`/`MR-19`/`MR-21`/`MR-22` not started.

---

## 1. Executive Summary & Core Research Answer

**Does combining spatial multi-view detection and temporal tracking outperform MR-25 geometric multi-view detection alone?**

**Yes — decisively on trajectory continuity and modestly on detector-supported SAR recall, with two honest operational caveats:**

1. **Spatial multi-view parallax (`MR-25`) remains the dominant recall engine (`+50.5 pp`):** On our controlled 10-camera 1D-array synthetic spatiotemporal benchmark (`4` calibration → `4` held-out evaluation sequences, `96` eval frames, `216` GT person-frames, crossing trajectories, prolonged canopy occlusion, wind, calibration jitter, static colorful non-person clutter, empty-scene controls), moving from single-view `T0_single` (`obs_R25 = 0.3889`, `FP = 0.438/frame`) to independent MR-25 multi-view fusion `T0_mv_rescue` jumps detector-supported recall to **`0.8935`** (`+50.5 pp`, `FP = 0.344/frame`, `FROC25@0.425 = 0.9074`), far exceeding single-view temporal tracking (`T3_single_bytetrack`: `obs_R25 = 0.4861`, `IDF1 = 0.6148`). However, independent per-frame multi-view detection has **zero identity continuity** (`IDF1 = 0.0420`, `HOTA = 0.1846`, `MOTA = -0.0509`, `IDSW = 184`).
2. **Adding ByteTrack-inspired temporal tracking on top of MR-25 (`T4`/`T5`) wins on BOTH SAR recall and MOT quality:** At the exact same held-out false-positive rate (`0.344 FP/frame`, calibrated strictly on `cal <= 0.425`), **`T5_mv_rescue_track`** lifts **strictly detector-supported (`observed_only`)** recall from `0.8935 → 0.9120` (**`+1.85 pp`** via two-stage low-confidence track recovery; moving recall `0.847 → 0.882`, stationary recall preserved at `0.972`), while transforming tracking continuity: **`obs_IDF1 = 0.9121`** (`+87.0 pp` over `T0_mv_rescue` and `+29.7 pp` over `T3_single_bytetrack`), **`obs_HOTA = 0.8734`**, **`obs_MOTA = 0.8241`**, **`IDSW = 4`** (down from `184`), **`Frag = 7`** (halved from `14`), **`100.0%` occlusion reacquisition**, and false tracks cut `6.67 → 0.67/seq` at just **`1.40 ms/frame`** total fusion + tracking overhead.
3. **Strict separation of Kalman extrapolation (`obs_plus_pred`) prevents inflated recall claims:** Including Kalman-predicted states across occluded frames raises `T3_single` from `obs_R25 = 0.4861` to `pred_R25 = 0.8241` (`+33.8 pp`) and `T5` from `0.9120` to `pred_R25 = 0.9583` (`pred_IDF1 = 0.9380`, `pred_HOTA = 0.9221`). Reporting both separately guarantees unsupported Kalman extrapolations never masquerade as observed person detections.
4. **Honest negative/nuanced findings:**
   - **Real Zenodo `5680949` contains zero videos, zero camera calibration, zero timestamps, and zero GT annotations** (`20` independent spatial snapshot sets only), so quantitative MOT metrics cannot be computed on real `SET1`–`SET20` without fabricating ground truth.
   - **Unsupervised pixel-level RX color-anomaly tracking (`RX_Single_Kalman`, `RX_Integral_Kalman`) fails SAR false-positive budgets** (`FP = 4.260` and `1.052/frame`; `empty_FP = 1.917` and `0.958/frame`) because static colorful non-person clutter creates long-lived false tracks (`16.3`-frame mean persistence on `RX_Integral_Kalman`).
   - **Real frozen DINOv3 ViT-S/16 crop appearance (`T6`, `+6.27 ms/frame` on M4 MPS)** added **zero `IDSW` gain** over `T5` on clean 10-camera multi-view tracks (`IDSW = 4` vs `4`, `obs_IDF1 = 0.9121`) and slightly degraded single-view tracking (`0.5929` vs `0.6148`) when crops were corrupted by overlying foliage.
   - **Temporal persistence slightly raises empty-scene FP (`0.542 → 0.750` at `min_hits=1`)** whenever a static clutter FP receives multi-view support; tightening to `cal <= 0.30` selects `min_hits=2` (`empty_FP = 0.667`, `obs_R25 = 0.8889`, `obs_IDF1 = 0.8577`).

---

## 2. Official Zenodo `5680949` Dataset Acquisition & Feasibility Audit

We downloaded and verified the official Zenodo `5680949` release (`README.md`: `3,194` bytes, MD5 `e5f3fb5a953486c7e884c9f1eabe1246`; `data.zip`: `360,635,032` bytes, MD5 `74d4f2613b2dabba4d17c3bc7bd86345`, CRC `OK`) directly via `zipfile.ZipFile` with zero duplicate extraction.

| Audit Dimension | Verified Finding on `Zenodo 5680949 / data.zip` |
|---|---|
| **Archive structure** | `20` synchronized snapshot folders (`SET1`–`SET20`), each containing `C0.png`–`C9.png` (`10` synchronized 1D-array RGB cameras, `1 m` baseline spacing on a `9 m` rig) + `1` AOS `Integral.png`/`.PNG` = **`220` PNG files total**, `0` non-PNG files |
| **Image resolutions** | `16/20` sets are `1024×1024`; `4` cropped sets use uppercase `Integral.PNG` (`SET7: 900×950`, `SET10: 950×1024`, `SET13: 960×1024`, `SET14: 980×1024`) |
| **Lighting regimes** | Cleanly bimodal: **`10` shaded / low-light sets** (`SET1, 4–9, 18–20`; `mean_lum = 42.6–50.5`) and **`10` bright / sunlit sets** (`SET2–3, 10–17`; `mean_lum = 118.4–127.3`) |
| **Center-view vs. Integral geometry** | Label-free FFT phase cross-correlation between `C4.png` and `Integral.png` is **`0.00 px`** across all `20/20` sets (confirming center-camera perspective rectification) |
| **Temporal continuity test** | Consecutive inter-set normalized cross-correlation (`SET_k` vs `SET_{k+1}`) has median **`0.1529`** (max `0.8259`), confirming independent/sparse snapshots rather than continuous video |
| **Missing assets (confirmed `0`)** | **`0` videos** (raw or integral), **`0` camera calibration / extrinsic matrices**, **`0` timestamps**, **`0` EXIF records**, **`0` person bounding-box / identity / track annotations** |

**Feasibility consequence:** Because `Zenodo 5680949` provides synchronized 10-camera RGB spatial snapshots with no videos, camera poses, or GT person/track labels, we strictly restrict real-data evaluation to **unannotated spatial comparisons** (pixel-level RX reproduction + 3 fixed verified RGB person detectors) and conduct all **quantitative GT-based SAR + MOT tracking evaluation (`T0`–`T6`)** on the controlled 10-camera 1D-array synthetic spatiotemporal benchmark.

---

## 3. Real `SET1`–`SET20` Spatial Comparison: Pixel-Level RX vs. Fixed Verified RGB Detectors

### 3.1 Strict Distinction from Published Paper Metric
Nathan et al. (2022) reported an improvement from **`42%` to `97%`** when moving from single-camera RGB images to 10-camera AOS integral images using **pixel-level Reed–Xiaoli (RX) color anomaly detection** on colored target patches. That metric is **pixel/blob-level anomaly precision** under controlled target-vs-forest color contrast — **not** supervised person-detection recall, COCO AP, or multi-object tracking accuracy (MOTA/IDF1/HOTA).

### 3.2 Checkpoint Availability & Provenance (Zero Retraining)
All three verified `ForestPersons` RGB detectors were loaded verbatim (SHA-256 verified):
- **`rgb_yolo11s_train5000`** (`cf30fae2b6fc...`, source-locked `thr = 0.04`)
- **`rgb_frozen_full_mvr`** (`6843d1d519ad...`, source-locked `thr = 0.59`)
- **`rgb_lora_full_mvr`** (`67cca34f29ae...`, source-locked `thr = 0.59`)
- **RGB Dino U-Net status:** Confirmed **no ForestPersons RGB Dino U-Net checkpoint exists** in the local inventory (only thermal `ForestPersonsIR` and medical `ISIC2016` exist). Thermal pseudo-mask checkpoints were **not** assumed to transfer to RGB.

### 3.3 Unannotated Spatial Results Across All 20 Sets (`Single C4` vs. `AOS Integral`)

| Method (Source-Locked Thr) | View | All 20 Sets: Mean Alerts/Img | `%` Sets w/ `>=1` Det | Shaded (`10`) Alerts/Img (`%` w/ Det) | Bright (`10`) Alerts/Img (`%` w/ Det) | Mean Top Conf | RX IoU25 Overlap | Latency (`ms/img`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **RX Color Anomaly** (`chi2>=16.27`) | Single `C4` | **12.10** | 100.0% | 18.60 (100%) | 5.60 (100%) | 0.816 | 1.000 | 170.36 |
| **RX Color Anomaly** (`chi2>=16.27`) | **AOS Integral** | **2.05** (`-5.9×`) | 100.0% | 1.90 (100%) | 2.20 (100%) | 0.739 | 1.000 | 170.36 |
| **RGB YOLO11s** (`thr=0.04`) | Single `C4` | 2.65 | 90.0% | 2.20 (80%) | 3.10 (100%) | 0.157 | 0.113 | 116.71 |
| **RGB YOLO11s** (`thr=0.04`) | **AOS Integral** | 3.30 | **100.0%** | 4.30 (**100%**) | 2.30 (100%) | **0.564** (`3.6×`) | 0.091 | 116.71 |
| **RGB Frozen Full-MVR** (`thr=0.59`) | Single `C4` | 0.50 | 50.0% | 0.30 (30%) | 0.70 (70%) | 0.327 | 0.300 | 186.05 |
| **RGB Frozen Full-MVR** (`thr=0.59`) | **AOS Integral** | **1.60** | **95.0%** | 1.40 (**90%**) | 1.80 (**100%**) | **0.663** (`2.0×`) | 0.188 | 186.05 |
| **RGB LoRA Full-MVR** (`thr=0.59`) | Single `C4` | 0.55 | 55.0% | 0.40 (40%) | 0.70 (70%) | 0.374 | 0.273 | 181.80 |
| **RGB LoRA Full-MVR** (`thr=0.59`) | **AOS Integral** | **2.05** | **95.0%** | 2.00 (**90%**) | 2.10 (**100%**) | **0.669** (`1.8×`) | 0.122 | 181.80 |

**Verified spatial takeaways:**
1. **RX clutter collapse reproduced:** AOS integration reduces pixel-level RX connected-component clutter **5.9×** (`12.10 → 2.05` components/img; **9.8×** in shaded sets `18.60 → 1.90`) and lifts bright-set RX SNR (`12.46 → 14.31`).
2. **AOS RGB Integral strongly unlocks ForestPersons RGB person detectors without retraining:** Moving from Single `C4` to `Integral` raises the fraction of sets with `>=1` person detection from `50% → 95%` (Frozen MVR), `55% → 95%` (LoRA MVR), and `90% → 100%` (YOLO11s, with `3.6×` top-confidence gain `0.157 → 0.564`), with the largest lift in low-light shaded forest sets (`30%/40% → 90%`).
3. **RX color blobs and supervised person detections rarely coincide (`9.1%–18.8%` IoU25 overlap on Integral):** Confirming that pixel-level RGB color anomaly detection fires mostly on non-person chromatic outliers rather than human geometry.

---

## 4. Controlled 10-Camera 1D-Array Synthetic Spatiotemporal Tracking Benchmark (`T0`–`T6`)

### 4.1 Benchmark Design & Calibration Isolation
We constructed `8` deterministic sequence-disjoint 10-camera 1D-array RGB sequences (`1 m` spacing, `9 m` bar, `35 m` altitude, `10 m` canopy height generating exact 3D foliage parallax; `24` frames each; `4` calibration sequences = `96` frames; `4` held-out evaluation sequences = `96` frames, `216` GT person-frames):
- **Positive scenes (`3 cal`, `3 eval`):** Two moving people with crossing trajectories & distinct clothing colors + one stationary person under `60%–74%` foliage occlusion, prolonged center-camera occlusion (`frames 9–13`), sinusoidal wind sway (`2.0–3.5 px`), camera calibration jitter (`0.12 m` translation / `0.5°` rotation on non-anchor cameras), and static colorful non-person anomalies (orange trail barrel + cyan tarp).
- **Empty-scene controls (`1 cal`, `1 eval`):** Zero people + static colorful anomalies + wind + calibration jitter.
- **Calibration discipline:** For all `12` pipelines, `(high_thr, min_hits, max_age)` were selected strictly on the `4` `cal` sequences under `<= 0.425` and `<= 0.30` observed FP/frame budgets, then locked and evaluated on the `4` held-out `eval` sequences.
- **Real DINOv3 appearance embeddings (`T6`):** Extracted and cached real frozen **DINOv3 ViT-S/16** (`facebook/dinov3-vits16-pretrain-lvd1689m`) `384-d` CLS embeddings on `112×112` RGB crops on Apple M4 MPS (**`6.27 ms/frame`** batched overhead).

### 4.2 Held-Out Evaluation Results (`Cal <= 0.425 FP/frame`, Observed-Only vs. Kalman-Extrapolated Strictly Separated)

| Pipeline | Stream + Tracker | Cal `(thr, mh, ma)` | **Obs `R25`** | **Obs `FP25/f`** | **Obs `R50`** | Stream `FROC25 @0.425` | **Obs `MOTA`** | **Obs `IDF1`** | **Obs `HOTA`** | **`IDSW`** | **`Frag`** | Mov `R25` | Stat `R25` | Reacq | False Trk (Persist) | Empty `FP/f` | *Pred `R25`* | *Pred `IDF1`* | Overhead (`ms/f`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `RX_Single_Kalman` | RX `C4` + `T1` | `(0.80, 2, 4)` | 0.6759 | 4.260 | 0.3056 | 0.0139 | -1.1620 | 0.2813 | 0.3647 | 34 | 21 | 0.535 | 0.958 | 0.917 | 6.67 (12.9f) | 1.917 | *0.7176* | *0.2441* | 21.69 |
| `RX_Integral_Kalman` | RX `Int` + `T1` | `(0.80, 2, 6)` | 0.5602 | 1.052 | 0.5324 | 0.1250 | 0.1806 | 0.5301 | 0.5399 | 4 | 12 | 0.361 | 0.958 | 1.000 | 1.67 (16.3f) | 0.958 | *0.6806* | *0.5450* | 21.10 |
| `T0_single` | Single `C4` (No Trk) | `(0.45, 1, 0)` | 0.3889 | 0.438 | 0.3889 | 0.3843 | -0.0880 | 0.0550 | 0.1193 | 75 | 36 | 0.319 | 0.528 | 0.750 | 9.33 (1.0f) | 0.583 | *0.3889* | *0.0550* | 0.02 |
| `T0_mv_strict` | MR-25 Strict (No Trk) | `(0.45, 1, 0)` | 0.8935 | 0.344 | 0.8565 | 0.9074 | -0.0509 | 0.0420 | 0.1846 | 184 | 14 | 0.847 | 0.986 | 0.900 | 6.67 (1.0f) | 0.542 | *0.8935* | *0.0420* | 1.50 |
| `T0_mv_rescue` | MR-25 Rescue (No Trk) | `(0.45, 1, 0)` | 0.8935 | 0.344 | 0.8565 | 0.9074 | -0.0509 | 0.0420 | 0.1846 | 184 | 14 | 0.847 | 0.986 | 0.900 | 6.67 (1.0f) | 0.542 | *0.8935* | *0.0420* | 1.37 |
| `T1_single_kalman_center` | Single `C4` + `T1` | `(0.25, 2, 6)` | 0.4907 | 0.375 | 0.4907 | 0.3843 | 0.3889 | 0.6056 | 0.4652 | 4 | 40 | 0.430 | 0.611 | 0.933 | 2.00 (3.1f) | 0.750 | *0.8380* | *0.7820* | 0.07 |
| `T2_single_iou_gated` | Single `C4` + `T2` | `(0.25, 2, 6)` | 0.4815 | **0.281** | 0.4815 | 0.3843 | 0.4028 | 0.6103 | 0.4715 | **3** | 39 | 0.417 | 0.611 | 0.933 | 1.33 (3.5f) | 0.542 | *0.8194* | *0.7906* | 0.06 |
| `T3_single_bytetrack` | Single `C4` + `T3` | `(0.25, 2, 6)` | 0.4861 | **0.281** | 0.4861 | 0.3843 | 0.4074 | 0.6148 | 0.4745 | **3** | 39 | 0.424 | 0.611 | 0.933 | 1.33 (3.5f) | 0.542 | *0.8241* | *0.7949* | 0.07 |
| `T6_single_dinov3_app` | Single `C4` + `T6` | `(0.25, 2, 6)` | 0.4907 | 0.344 | 0.4907 | 0.3843 | 0.4028 | 0.5929 | 0.4582 | **3** | 39 | 0.438 | 0.597 | 0.933 | 1.67 (3.2f) | 0.708 | *0.8241* | *0.7575* | 6.35 |
| `T4_mv_strict_track` | MR-25 Strict + `T3` | `(0.55, 1, 4)` | **0.9120** | 0.344 | **0.8704** | **0.9074** | **0.8241** | **0.9121** | **0.8734** | 4 | **7** | **0.882** | 0.972 | **1.000** | **0.67** (7.5f) | 0.750 | *0.9583* | *0.9380* | 1.53 |
| **`T5_mv_rescue_track`** | **MR-25 Rescue + `T3`** | `(0.55, 1, 4)` | **0.9120** | 0.344 | **0.8704** | **0.9074** | **0.8241** | **0.9121** | **0.8734** | 4 | **7** | **0.882** | 0.972 | **1.000** | **0.67** (7.5f) | 0.750 | *0.9583* | *0.9380* | **1.40** |
| `T6_mv_rescue_dinov3_app` | MR-25 Rescue + `T6` | `(0.55, 1, 4)` | **0.9120** | 0.344 | **0.8704** | **0.9074** | **0.8241** | **0.9121** | **0.8734** | 4 | **7** | **0.882** | 0.972 | **1.000** | **0.67** (7.5f) | 0.750 | *0.9583* | *0.9380* | 7.70 |

*(At the tighter conservative budget `cal <= 0.30 FP/frame`, `T4/T5/T6` select `(thr=0.45, min_hits=2, max_age=4)` on `cal`, yielding held-out `obs_R25 = 0.8889`, `obs_IDF1 = 0.8577`, `obs_HOTA = 0.8149`, `obs_MOTA = 0.7083`, `IDSW = 4`, `empty_FP = 0.667`, while `T0_single` drops to `obs_R25 = 0.2361` at `FP = 0.219`; full 24-row table in `docs/benchmarks/mr20b_synthetic_tracking_2026-12-12.csv`.)*

### 4.3 Positive, Negative, and Architectural Findings
1. **Spatial + Temporal (`T5`) beats spatial-only (`T0_mv_rescue`) AND temporal-only (`T3_single`):** Combining MR-25 multi-view detection with ByteTrack-inspired temporal association gains `+1.85 pp` detector-supported `obs_R25` (`0.8935 → 0.9120`, `+3.5 pp` moving recall) at the exact same `0.344 FP/frame`, cuts track fragmentation in half (`14 → 7`), achieves `100%` occlusion reacquisition, preserves stationary people (`0.972` recall vs. `0.000` for pure motion-based IAOS in MR-20A!), and lifts `obs_IDF1` to `0.9121` at `1.40 ms/frame`.
2. **Unsupervised RX anomaly tracking fails false-positive control:** Even though `RX_Integral_Kalman` dramatically improves on `RX_Single_Kalman` (`FP 4.26 → 1.05`, `IDF1 0.281 → 0.530`, `MOTA -1.162 → +0.181`), static non-person colored objects remain persistently tracked (`16.3`-frame mean false-track persistence, `empty_FP = 0.958/frame`), confirming that **an anomaly tracker must never replace a supervised person detector**.
3. **Why `T6` DINOv3 appearance did not beat `T5` here:** On clean 10-camera consensus detections, Kalman velocity + IoU gating already keeps `IDSW = 4`, so `T6`'s `+6.27 ms/frame` crop embedding overhead brings zero extra identity benefit on this 3-person benchmark; on heavily occluded single-view crops (`T6_single`), green foliage occluding the person's torso makes appearance embeddings noisier (`IDF1 0.5929` vs `0.6148` for `T3_single`). Appearance matching should be reserved for crowded multi-person crossings with unoccluded integral crops.
4. **Why `T4 == T5` on the 10-camera 1D array:** With 10 viewpoints across a 9 m baseline, nearly every ground person visible in `C4` is visible in `>=2` views, so single-view rescue rarely triggers; however, preserving `T5`'s rescue pathway remains essential for sparser drone trajectories (`N = 4–8`, MR-25) where a person may only peek through a single canopy gap.

---

## 5. Deferred Future Study Registration (`MR-26`, Not Executed)

Per the MR-20B protocol (motivated by MR-20A's observation that `DinoUNetInspired (16C.7)` `min_area = 64` suppressed tiny `20×20` real IAOS targets while `MR-23 Arm C` at `min_area = 32` recovered them), we registered a separate bounded future study **`MR-26` — Small-Target Connected-Component Area & Post-Processing HPO for `DinoUNetInspired`** in `docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md` and `docs/benchmarks/master_research_roadmap_2026-12-10.csv` (`status = PLANNED_DEFERRED`, **not executed during MR-20B**), scoping:
- Calibration-only sweep over `min_area ∈ {4, 8, 16, 24, 32, 48, 64}` px,
- Resolution-normalized area thresholds (`area / (H · W)`),
- Confidence-dependent component area gating (allowing small high-confidence blobs while rejecting low-confidence noise), and
- Multi-view (`MR-25`) / temporal (`MR-20B`) support for suppressing tiny single-frame background noise without losing small high-altitude people (`ForestPersonsIR`, `POP`, `AOS`, `WiSARD`).

---

## 6. Visualizations, Workbook & Reproducibility

### Local Visualizations (`outputs/mr20b_through_foliage_tracking/visualizations/`)
1. `01_real_set20_single_vs_integral_rx_and_rgb.png` — Shaded (`SET1`) & sunlit (`SET2`) `C4` vs. `Integral` + RX anomaly maps + YOLO11s/Frozen MVR overlays
2. `02_real_set20_rx_vs_rgb_detectors_summary.png` — `SET1`–`SET20` pixel-level RX SNR & unsupervised RX vs. supervised RGB alert volume
3. `03_multiview_projected_detections_and_trajectories.png` — 10-camera parallax views, `T5` detections during prolonged occlusion, and `T6` crossing + stationary trajectories
4. `04_sar_recall_and_froc_T0_to_T6.png` — Observed-only vs. Kalman-extrapolated `R25` and held-out `FP/frame` across `RX` and `T0`–`T6`
5. `05_mot_metrics_idf1_hota_mota_idsw.png` — `IDF1`, `HOTA`, `IDSW`, and `Frag` across `RX` and `T0`–`T6`
6. `06_occlusion_recovery_and_stationary_preservation.png` — Moving vs. stationary `R25`, occlusion reacquisition rate, and initiation delay
7. `07_false_tracks_and_empty_scene_persistence.png` — False tracks/seq, mean persistence, and empty-scene `FP/frame`
8. `08_performance_vs_compute_tradeoff.png` — `Observed IDF1` & `Observed R25` vs. per-frame runtime (`ms/frame`, log scale)

### Exact Reproducibility Command
```bash
PYTHONPATH=src "$LOGXY_PYTHON" scripts/run_mr20b_through_foliage_tracking.py \
  --data-root "$LOGXY_DATA_ROOT" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr20b_through_foliage_tracking" \
  --repo-root . \
  --yolo-python "$LOGXY_YOLO_PYTHON" \
  --base-workbook "$LOGXY_OUTPUT_ROOT/mr20a_iaos_moving_person/LogXY_Benchmark_20261212_mr20a.xlsx" \
  --device auto \
  --wandb-mode online \
  --wandb-group mr20b_through_foliage_tracking \
  --wandb-run-name mr20b_through_foliage_tracking_v1
```
