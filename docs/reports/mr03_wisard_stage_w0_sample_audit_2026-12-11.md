# MR-03 Stage W0 — WiSARD Single-Flight Sample Dataset & RGB–Thermal Spatial Alignment Audit

**Date:** 2026-12-11  
**Roadmap ID:** `MR-03` Stage W0 (WiSARD official `971.6 MB` single-flight sample audit; full `40.54 GB` `WiSARDv1` NOT downloaded)  
**Status:** `completed_sample_audit_unregistered_gate` (zero detector training; zero generalization benchmarking on this single flight)  
**Online W&B Run:** [`3wt0ga3q`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/3wt0ga3q) (`project=logxy`, `group=mr03_wisard_stage_w0`; 4 structured aggregate tables + 3 native bar charts; zero raw images, annotations, or archives uploaded; earlier attempt `6e2bwj4y` failed on `wandb.Table` mixed-type coercion prior to string-casting fix)  
**Version-Controlled Benchmark Exports:**
- [`docs/benchmarks/mr03_wisard_stage_w0_audit_2026-12-11.json`](../benchmarks/mr03_wisard_stage_w0_audit_2026-12-11.json)
- [`docs/benchmarks/mr03_wisard_stage_w0_summary_2026-12-11.csv`](../benchmarks/mr03_wisard_stage_w0_summary_2026-12-11.csv)
- [`docs/benchmarks/mr03_wisard_stage_w0_alignment_bins_2026-12-11.csv`](../benchmarks/mr03_wisard_stage_w0_alignment_bins_2026-12-11.csv)
- [`docs/benchmarks/mr03_wisard_stage_w0_registration_eval_2026-12-11.csv`](../benchmarks/mr03_wisard_stage_w0_registration_eval_2026-12-11.csv)  
**Local Outputs (outside Git):** `$LOGXY_OUTPUT_ROOT/mr03_wisard_stage_w0/` (`pairs_sample.jsonl`, `rgb_thermal_feasibility_record.json`, 7 CSVs, 4 visualizations under `visualizations/`, and 45-sheet cumulative workbook `LogXY_Benchmark_20261211_mr03_w0.xlsx`)

---

## 1. Executive Summary

This Stage W0 audit inspected the official **971.6 MiB** single-flight WiSARD multimodal sample (`WiSARD_Multi_Modal_Sample.zip`, flight `210417_MtErie_Enterprise`, read directly via `zipfile.ZipFile` with zero duplicate extraction on a `14 GiB`-free local volume). Key verified findings:

1. **Archive & Dataset Integrity (`264` RGB + `264` Thermal Frames):**
   - Exact bytes `1,018,780,195` (`971.58 MiB`), MD5 `4e0c4a8678420ff6e95f894d7a7d8e8f`, SHA-256 `fd9bd786d53dc6fb9fcec20f2ae8f38df96db15c7edac348ba5a303c2285fc04`, ZIP CRC `OK`.
   - Clean single-class YOLO labels (`class 0 = human`; `0` malformed lines, `0` out-of-bounds boxes): **`1,022` VIS boxes** (`3` empty frames) and **`1,006` IR boxes** (`3` empty frames).
   - **Zero** EXIF tags, **zero** YAML metadata, **zero** camera intrinsics/extrinsics, and **zero** README/LICENSE files inside the sample archive (only `count.txt` in each modality folder).
2. **Critical Synchronization Indexing Catch (0-Based VIS vs. 1-Based IR):**
   - `210417_MtErie_Enterprise_VIS_0003` uses **0-based** frame IDs (`00000000..00000263`), while `210417_MtErie_Enterprise_IR_0004` uses **1-based** frame IDs (`00000001..00000264`).
   - A lag sweep across `-3..+3` proved **`lag = -1` (`IR_k ↔ VIS_{k-1}`, synchronized sequence order)** is the true pairing (`264/264` pairs, **`3/3` empty-frame matches** `VIS 202–204 ↔ IR 203–205`, lowest residual `4.48 px` vs. `6.55 px` at `lag = 0`). Naive integer-suffix joining silently introduces a 1-frame desynchronization and drops 2 valid frames.
3. **Temporal Synchronization ≠ Pixel-Level Registration (Three Independent Failure Modes):**
   - **Aspect Ratio & FoV Mismatch:** VIS is **`3840×2160` (`16:9`)** vs. IR **`640×512` (`5:4`, 100% white-hot, `R==G==B` exact grayscale JPEG)**. Across `1,005` matched person annotations, normalized box size ratios `IR / VIS` are **`1.500×` width** (`IQR 1.316–1.692`), **`1.100×` height** (`IQR 1.032–1.200`), and **`1.655×` area**. Raw normalized box IoU is **`0.0000` median** (`0.0461` mean; **`78.1%` zero overlap**; only `0.60%` ≥ `0.50`), with raw median center displacement **`22.08 IR px`** (`p95 = 72.13 px`) / **`121.41 VIS px`** (`p95 = 402.95 px`).
   - **Motion-Induced Temporal Sync Jitter (`r = 0.9252`):** Even an **oracle post-hoc static-rig affine** (diagnostic upper bound only, NOT an independent registration method) exhibits **`p95 = 39.24 IR px`** (up to `66.2 px` on rapid-motion frames vs. `2.03 px` median / `3.96 px` p95 while hovering in frames `88–131`). Frame-to-frame IR centroid speed correlates with static-rig residual at **Pearson `r = 0.9252` (`n = 257`)**, with the residual vector anti-parallel to velocity (**median cosine `-0.996`** across `59` moving frames), proving a physical **`~0.45`-frame temporal offset** between the VIS and IR streams.
   - **Label-Free Image Registration Gate (`0 / 6` Passed):** All 5 off-the-shelf `rgbt_registration.py` methods failed completely on directly resized VIS→IR (`med IoU = 0.0000`, `med err = 22.1–47.9 px`). Our strictly label-free multi-scale NMI+Edge probe (`label_free_multiscale_nmi_edge`, zero GT boxes used) substantially improved alignment (**`med err 22.12 → 3.76 IR px`**, **`med IoU 0.0000 → 0.5582`**, `IoU≥0.50` **`1.5% → 67.7%`**), **but still failed the `p95 <= 16 px` coordinate-fusion gate (`p95 = 34.51 px`) at `18.8 s/pair` CPU** due to motion jitter and cross-spectral clutter.
4. **Canonical Feasibility Gate Verdict:**
   - Validated via [`src/forestpersons/rgb_thermal_feasibility.py`](../../src/forestpersons/rgb_thermal_feasibility.py): `pairing_status = "verified_paired_unregistered"`, `common_coordinate_frame = False`, **`supports_coordinate_level_fusion == False`**. Pixel-level and feature-level RGB–thermal fusion are **BLOCKED** without verified per-pair registration; **WiSARD does NOT provide AOS single+integral geometry** for Bimber's AOS fusion.

---

## 2. Dataset Structure, Imagery, Labels & Duplicates Audit

| Audit Dimension | VIS (RGB) Stream | IR (Thermal) Stream | Audit Notes |
|---|---|---|---|
| Directory inside ZIP | `210417_MtErie_Enterprise_VIS_0003/` | `210417_MtErie_Enterprise_IR_0004/` | Single flight (`210417_MtErie_Enterprise`), Mt. Erie wilderness |
| Image count & format | `264` `.jpeg`, `RGB`, `uint8` | `264` `.jpeg`, `RGB`, `uint8` (`R==G==B`, `max diff = 0`) | `0` corrupt images; `0` exact SHA-256 duplicates |
| Resolution & aspect ratio | `3840 × 2160` (`16:9 = 1.778`) | `640 × 512` (`5:4 = 1.250`) | `6.0×` wider, `4.22×` taller in pixels |
| Thermal polarity | N/A | **100.0% white-hot** (`inner − outer` med `+42.06`, mean `+42.98`) | Consistent across all `1,006` boxes |
| Frame ID range | `00000000 .. 00000263` (**0-based**) | `00000001 .. 00000264` (**1-based**) | Constant offset `VIS − IR = -1` |
| Label files & validity | `264` `.txt` + `count.txt` (`0` malformed, `0` OOB) | `264` `.txt` + `count.txt` (`0` malformed, `0` OOB) | Single class `{0}` (`human`) |
| Total boxes & empty frames | `1,022` boxes (`3` empty: `202, 203, 204`) | `1,006` boxes (`3` empty: `203, 204, 205`) | `14` count-mismatch frames (`VIS > IR`: `13`, `IR > VIS`: `1`) |
| Native person box size (`px`) | Med `57.0 × 90.0` (`sqrt(A)` med `66.7`, `p10–p90`: `45.3–94.7`) | Med `13.0 × 22.8` (`sqrt(A)` med `17.2`, `p10–p90`: `12.6–24.2`) | Native VIS: `0%` small / `93.5%` med / `6.5%` large |
| COCO-small (`<32² px`) | `0.0%` native (**`100.0%` if downscaled to `640×360`**, `med 11.1 px`) | **`98.8%` (`994/1,006`)** small, `1.2%` med, `0%` large | **SAHI tiling essential** for both IR and downscaled 4K VIS |
| Adjacent `dHash` Hamming (`/64`) | Med `1.0` (`175/263` adjacent pairs `<= 4`) | Med `1.0` (`174/263` adjacent pairs `<= 4`) | **Severe intra-flight correlation** → flight-disjoint splits mandatory |
| Calibration / EXIF / YAML / License | `0` EXIF, `0` YAML, `0` calib, `0` license | `0` EXIF, `0` YAML, `0` calib, `0` license | Must verify folder YAMLs & license in full `WiSARDv1` |

### Synchronization Lag Verification (`IR_k ↔ VIS_{k + lag}`)

| `lag (VIS − IR)` | Paired Frames | Exact Count Matches | Empty Matches (`/3`) | Diagnostic Affine Med Err (`IR px`) | Diagnostic Affine `p95` (`IR px`) |
|---:|---:|---:|---:|---:|---:|
| `-3` | 262 | 237 | 1 | 15.88 | 143.93 |
| `-2` | 263 | 244 | 2 | 11.95 | 114.91 |
| **`-1` (Verified)** | **264** | **250** | **3** | **4.48** | **37.37** |
| `0` (Naive exact ID) | 263 | 249 | 2 | 6.55 | 53.73 |
| `+1` | 262 | 242 | 1 | 15.47 | 120.45 |
| `+2` | 261 | 235 | 0 | 21.41 | 159.10 |
| `+3` | 260 | 231 | 0 | 26.29 | 161.31 |

---

## 3. RGB–Thermal Spatial Alignment & Registration Audit

### 3.1 Flight-Wide Consistency (6 Equal Temporal Bins of 44 Frames)

| Temporal Bin | Matched Persons | Raw Med IoU | Raw Med Shift (`IR px`) | Oracle Static-Rig Med Err (`IR px`) | Oracle Static-Rig `p95` (`IR px`) | Flight Regime |
|---|---:|---:|---:|---:|---:|---|
| `frames_000_043` | 175 | 0.0000 | 25.84 | 5.24 | 17.39 | Moderate flight motion |
| `frames_044_087` | 163 | 0.0000 | 15.35 | 3.87 | **43.75** | Pitch/pan burst (`46–55`) |
| `frames_088_131` | 175 | 0.0000 | 18.03 | **2.03** | **3.96** | Hovering / steady dwell |
| `frames_132_175` | 160 | 0.0000 | 26.18 | 5.28 | **39.52** | Motion transition (`171–175`) |
| `frames_176_219` | 156 | 0.0000 | 34.40 | **12.36** | **50.13** | Fast pan & exit/re-entry |
| `frames_220_263` | 176 | 0.0000 | 21.94 | 4.48 | 12.10 | Moderate return motion |
| **All (`0..263`)** | **1,005** | **0.0000** | **22.08** (`p95 72.13`) | **4.53** | **39.24** (`max 66.2`) | **`r(speed, err) = 0.9252`, `med cos = -0.996`** |

### 3.2 Strictly Label-Free Image-Only Registration Evaluation (`17` Stratified Pairs / `68` Persons)
*(Zero bounding boxes used to estimate transforms; evaluated strictly post-hoc against independent GT boxes; gate requires `≥80%` success, `med ≤ 8.0 IR px`, `p95 ≤ 16.0 IR px`.)*

| Label-Free Method (`rgbt_registration` + `wisard`) | Success Rate | Content `Δ` | Post-Hoc Med Err (`IR px`) | Post-Hoc `p95` (`IR px`) | Post-Hoc Med IoU | Post-Hoc Mean IoU | Frac `IoU≥0.50` | Latency (`ms/pair`) | Passes Gate? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `identity_resized_baseline` | 100.0% | `0.0000` | 22.12 | 93.95 | 0.0000 | 0.0489 | 1.5% | 81 | Baseline |
| `phase_translation` | 70.6% | `+0.0024` | 24.03 | 92.65 | 0.0000 | 0.0474 | 2.9% | 256 | **FAIL** |
| `mutual_information_translation` | 64.7% | `+0.0013` | 47.85 | 108.26 | 0.0000 | 0.0397 | 1.5% | 16,691 | **FAIL** |
| `feature_translation` | 0.0% | `0.0000` | 22.12 | 93.95 | 0.0000 | 0.0489 | 1.5% | 1,244 | **FAIL** |
| `feature_affine` | 0.0% | `0.0000` | 22.12 | 93.95 | 0.0000 | 0.0489 | 1.5% | 1,115 | **FAIL** |
| `feature_homography` | 0.0% | `0.0000` | 22.12 | 93.95 | 0.0000 | 0.0489 | 1.5% | 977 | **FAIL** |
| **`label_free_multiscale_nmi_edge`** | **100.0%** | **`+0.0986`** | **`3.76`** | **`34.51`** | **`0.5582`** | **`0.5249`** | **`67.7%`** | `18,817` | **FAIL (`p95 > 16`)** |

---

## 4. Downstream Capability Verdicts

| Downstream Capability | Verdict | Technical Justification |
|---|---|---|
| **1. Independent RGB & Thermal Detection** | **SUPPORTED (Full `WiSARDv1` only)** | Clean native-frame YOLO labels (`0` malformed/OOB). Use **SAHI tiling** on `640×512` IR (`98.8%` COCO-small, med `13×23 px`) and on 4K RGB (`3840×2160` shrinks to `11 px` at `640w`). Single flight is **not** a generalization benchmark. |
| **2. Detection-Level Fusion** | **CONDITIONAL (No naive same-coord IoU)** | Naive same-coordinate IoU fusion is invalid (`raw med IoU = 0.0000`, `78.1%` zero overlap). Permissible only via geometry-tolerant matching, scene-level alerting, or per-pair label-free multi-scale warp with motion/outlier gating. |
| **3. Pixel-Level Fusion** | **BLOCKED** | VIS `16:9` vs. IR `5:4` FoV mismatch (`1.55× H / 1.08× V`), zero camera calibration, `0/6` label-free methods passing `8px/16px` gate, and `~0.45`-frame motion sync jitter (`r = 0.9252`, up to `66 px` error). |
| **4. Feature-Level Fusion** | **BLOCKED** | Rejected by `rgb_thermal_feasibility.supports_coordinate_level_fusion == False` (`verified_paired_unregistered`). Even an oracle static affine has `p95 = 39.24 IR px` (`>2.4` DINOv3 stride-16 cells). |
| **5. Future Flight-Disjoint Fine-Tuning & Eval** | **SUPPORTED (Full `WiSARDv1` only)** | Implemented and unit-tested in `wisard.assign_flight_disjoint_splits(...)` + `rgb_thermal_feasibility.validate_pair_manifest(...)`, explicitly rejecting `<4` flights. |
| **6. Bimber AOS Single + Integral Fusion** | **NOT SUPPORTED** | WiSARD lacks calibrated multi-view camera poses, DEM/focal-plane geometry, and AOS integral renderings. |

---

## 5. Full `WiSARDv1` Acquisition & Flight-Disjoint Benchmark Protocol (Prepared — NOT Executed)

Do **not** download the full `40.54 GB` `WiSARDv1` release (`Google Drive ID 1PKjGCqUszHH1nMbXUBTwPSDqRabAt_ht`) on the `14 GiB`-free local laptop. Execute on external HPC storage only after:
1. **Explicit supervisor & storage gate:** Confirm **`>= 110 GiB` free** on shared/scratch cluster storage (`40.54 GB` archive + `~45 GB` extracted or direct-zip manifests + `~20 GB` feature/eval headroom) and verify the imagery license file inside `WiSARDv1` (or obtain written confirmation from `afsl@uw.edu` for internship/company use). Note that anonymous `HEAD` on `WiSARDv1` returns an HTML confirmation/access page, so cluster download may require `gdown` or authenticated transfer.
2. **Per-flight ingestion & lag check:** Run `src/forestpersons/wisard.py` across every flight folder in `Visual_Only`, `Thermal_Only`, and `Multi_Modal`; verify per-flight `frame_index_offset` (never assume `0` without checking `0-based` vs. `1-based` indexing!), archive all folder `.yaml` metadata (terrain, season, lighting, camera view), and verify exact/near-duplicate boundaries.
3. **Strict Flight-Disjoint Partitioning (`seed = 20261211`, zero cross-split flight leakage enforced by `validate_pair_manifest`):**
   - **50% `train`** — whole flights only (stratified by terrain/lighting/season/sensor from folder YAMLs).
   - **15% `calibration`** — whole disjoint flights strictly for threshold & SAHI inference HPO (`<=0.425` and `<=0.30` FP/image).
   - **15% `val`** — whole disjoint flights for model selection and ablation comparison (`MR-05`/`MR-06`).
   - **20% `test_locked`** — whole disjoint flights kept strictly unread until protocols and thresholds are frozen.
   - **Zero fabricated visibility labels:** Report verified YAML terrain/season/lighting/canopy-view slices and COCO person-size bins instead of ForestPersons `R20/R40`.
4. **Sequential Evaluation Order on Full `WiSARDv1`:**
   - **Stage W2 (`MR-05`):** Source-locked zero-shot RGB (`YOLO11s`, `Frozen MVR`, `LoRA MVR` — both full-frame and `2×2` SAHI) and Thermal (`Frozen MVR`, `LoRA MVR`, `YOLO11s`, `DinoUNet 16C.7` — full-frame and `2×2` SAHI) on native modality frames.
   - **Stage W3 (`MR-06`):** Calibration-only threshold + SAHI HPO on disjoint `calibration` flights, followed by progressive fine-tuning (`Frozen → LoRA → DinoUNet → YOLO11s → mixed replay`) with mandatory `ForestPersons` / `ForestPersonsIR` source-retention tracking.
   - **Stage W5 (`MR-07`):** Only if full `WiSARDv1` includes camera calibration or low-motion filtered pairs passing the `8 px med / 16 px p95` gate; otherwise restrict multimodal experiments to late/confidence-weighted detection alerting vs. strongest single modality.

---

## 6. Exact Reproducibility Commands & Local Visualizations

```bash
cd "/path/to/forest-drones"
export LOGXY_ROOT="/path/to/LogXY"
export LOGXY_DATA_ROOT="$LOGXY_ROOT/data"
export LOGXY_OUTPUT_ROOT="$LOGXY_ROOT/outputs"
export LOGXY_EXPERIMENT_TRACKING_ROOT="$LOGXY_ROOT/experiment_tracking"

# 1. Run focused MR-03 Stage W0 unit tests
PYTHONPATH="$PWD/src:$PWD" "$LOGXY_ROOT/.venv-dinov3/bin/python" -m pytest -q \
  tests/test_wisard_stage_w0.py tests/test_rgb_thermal_feasibility.py tests/test_rgbt_registration.py

# 2. Reproduce full online-tracked Stage W0 sample audit (no duplicate zip extraction)
PYTHONPATH="$PWD/src:$PWD" "$LOGXY_ROOT/.venv-dinov3/bin/python" \
  scripts/run_mr03_wisard_sample_audit.py \
  --sample-zip "$LOGXY_DATA_ROOT/wisard/downloads/WiSARD_Multi_Modal_Sample.zip" \
  --output-dir "$LOGXY_OUTPUT_ROOT/mr03_wisard_stage_w0" \
  --source-workbook "$LOGXY_OUTPUT_ROOT/mr08_mr17_aos_single_integral_fusion/LogXY_Benchmark_20261211_mr08_mr17.xlsx" \
  --reg-stride 16
```

### Local Visualizations Generated (Outside Git)
- `$LOGXY_OUTPUT_ROOT/mr03_wisard_stage_w0/visualizations/wisard_w0_side_by_side_raw_misalignment.png`
- `$LOGXY_OUTPUT_ROOT/mr03_wisard_stage_w0/visualizations/wisard_w0_hover_vs_motion_jitter.png`
- `$LOGXY_OUTPUT_ROOT/mr03_wisard_stage_w0/visualizations/wisard_w0_alignment_diagnostics_summary.png`
- `$LOGXY_OUTPUT_ROOT/mr03_wisard_stage_w0/visualizations/wisard_w0_label_free_registration_comparison.png`
