# MR-18 Stage 18A — AOS Optical/Geometric Image-Formation Sensitivity Analysis (Thermal Integral `TRAIN` + `VALID`)

**Date:** 2026-12-11  
**Status:** Completed zero-shot sensitivity audit on already-local `Zenodo 6382373` `SARAOS_thermal/AOS/{TRAIN,VALID}` (**`TEST` split strictly untouched**; zero downloads; zero retraining; zero target threshold tuning)  
**Online W&B Run:** [`2kqnb1f6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2kqnb1f6) (`group=mr18a_aos_image_formation_sensitivity`, 6 structured tables + 6 native aggregate bar charts; zero raw images, caches, or checkpoints uploaded)

---

## 1. Verified Metadata Convention, Units & Scientific Scope

All `4,266` filenames across the 8 `TRAIN`+`VALID` scenes in `SARAOS_thermal/AOS` matched the official `Zenodo 6382373` naming regex (`0` unmatched). Units and coordinate conventions were verified directly against `Zenodo 6382373 README_v2.md` and **Schedl, Kurmi & Bimber (2020)** (*Nature Machine Intelligence*, `arXiv:2009.08835v1`):

| Token | Values Verified in `TRAIN+VALID` | Official Unit & Definition |
|---|---|---|
| `fpH` | `-0.25`, `0.00`, `+0.25` | Focal-plane altitude offset in **meters (`±0.25 m`)** around scene optimal ground focal plane |
| `rx` | `-2.0`, `0.0`, `+2.0` | Focal-plane X-axis tilt in **degrees (`±2.0°`)** about virtual camera horizontal axis |
| `ry` | `-2.0`, `0.0`, `+2.0` | Focal-plane Y-axis tilt in **degrees (`±2.0°`)** about virtual camera vertical axis |
| `rot` | `000` + `8–9` scene-specific angles (`3°–340°`) | Virtual camera up-vector rotation in **degrees (`°`)** about `512×512` image center (`000` = canonical) |
| `conAHE` | `False` (`noAHE`), `True` (`_conAHE`) | Adaptive Histogram Equalization applied to single-precision integral image |
| Labels | `512×512` YOLO boxes (`class 0`) | Re-projected axis-aligned 2D bounding boxes derived from original 3D person contours (verified to shift with `fpH/rx/ry`) |

**Acquisition inventory (`TRAIN+VALID` only; `TEST` 10 scenes `F0–F7, F9, F11` strictly excluded):**
- `TRAIN` (7 scenes, `37` unique people): `O1` (`TS20200108F1`, 10), `O2` (`TS20200108F2`, 10), `O3` (`TS20200122F1`, 6), `O4` (`TS20200122F2`, 6), `O5` (`TS20200207F1`, 5), plus **empty forest negative controls** `F8` (`KW20200117emptyF1`, 0) and `F10` (`KW20200410S2empty`, 0).
- `VALID` (1 scene, `5` unique people): `O6` (`TS20200207F2`, 5).
- **Canonical GT box size distribution (`42` people at `512×512`):** `min = 728.0 px²`, `median = 1,273.6 px²`, `max = 2,279.2 px²` (`6` COCO small `<1024 px²`, `36` COCO medium `1024–9216 px²`, `0` COCO large).

**Critical methodological boundaries:**
1. **Not raw-image reconstruction or optical optimization:** This stage measures downstream sensitivity across pre-rendered official integral augmentations; true ray-level optical rendering belongs to `MR-18 Stage 18B` (Flight `F0` DEM + `LFR_SIMPLE`).
2. **Correlated views, not independent scenes:** Augmented renderings share the same 8 acquisitions (`42` unique people). Every parameter contrast uses exact matched-scene comparisons to separate parameter effects from scene, vegetation, and target-size variation.
3. **Prespecified orthogonal evaluation slices (`574` unique images total, locked before execution):**
   - **Slice A (`432` images):** Exact balanced `3×3×3×2` optical factorial (`fpH × rx × ry × AHE`) at `rot=000` across all 8 scenes (`2,268` positive GT boxes + `108` empty negative-control images) — zero confounding between optical parameters and scene/rotation.
   - **Slice B (`158` images):** Exact matched rotation sweep (`fpH=0.00, rx=0.0, ry=0.0`) across all 8 scenes × `9–10` rotations × `2` AHE.

---

## 2. Models & Source-Locked Operating Protocols (SHA-256 Verified, Zero Target Tuning)

| Model | Verified SHA-256 (prefix) | Source Threshold | Preprocessing | Latency (`ms/img`) | Peak MPS (`MiB`) | Max RSS (`MiB`) |
|---|---|---:|---|---:|---:|---:|
| `thermal_frozen_full_mvr` (`train1000`) | `62f8b89a...e6650` | `0.61` | Identity thermal RGB-rep, short-side `672`, NMS `0.50` | `296.2` | `1322.9` | `567.9` |
| `thermal_lora_full_mvr` (`train3000`) | `1c9b9d14...0e383` | `0.58` | Identity thermal RGB-rep, short-side `672`, NMS `0.50` | `193.9` | `1330.9` | `567.9` |
| `thermal_yolo11s` (`train1000`, `.venv-yolo`) | `92258ecd...e9245` | `0.02` | Ultralytics `imgsz=640`, NMS `0.50` | `36.6` | `1125.8` | `1160.9` |
| `dino_unet_pseudo_mask_p16c7` (`ir400`) | `2fede9b9...66161` | `0.99` (`mthr 0.30, area 64, p90`) | Grayscale bilinear `256×320` → 3ch FP32 | **`25.5`** (`24.7+0.8`) | `1232.8` | `760.9` |

---

## 3. Overall Zero-Shot Slice A (`432` imgs) & Slice B (`158` imgs) Performance (`pycocotools`-Verified)

| Slice | Model | Ranked `AP` | `AP50` | `AP75` | `AR@100` | Locked `Recall` | `Recall_small` (`<1024`) | `Recall_med` | `Precision` | Locked `FP/img` | Empty `F8+F10` `FP/img` | FROC `IoU50 @0.425` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Slice A (432)** | `thermal_frozen_full_mvr` | 0.0539 | 0.2085 | 0.0137 | 0.1830 | 0.2024 | 0.003 | 0.236 | 0.4465 | 1.317 | 0.556 | 0.0503 |
| **Slice A (432)** | **`thermal_lora_full_mvr`** | **0.0710** | 0.2645 | **0.0147** | **0.2008** | 0.2690 | 0.009 | 0.312 | **0.4868** | 1.488 | **0.287** | 0.0401 |
| **Slice A (432)** | `thermal_yolo11s` | 0.0001 | 0.0007 | 0.0000 | 0.0086 | 0.0044 | 0.000 | 0.005 | 0.0039 | 5.880 | 6.833 | 0.0000 |
| **Slice A (432)** | `dino_unet_pseudo_mask_p16c7` | 0.0525 | **0.2952** | 0.0014 | 0.1466 | **0.5573** | **0.522** | **0.563** | 0.4131 | 4.157 | 5.296 | **0.0679** |
| **Slice B (158)** | `thermal_frozen_full_mvr` | 0.0686 | 0.2468 | 0.0132 | 0.2143 | 0.2143 | 0.019 | 0.243 | 0.4865 | 1.177 | — | 0.0702 |
| **Slice B (158)** | **`thermal_lora_full_mvr`** | **0.0920** | **0.3119** | **0.0138** | **0.2414** | 0.2845 | 0.019 | 0.323 | **0.5457** | 1.259 | — | 0.0548 |
| **Slice B (158)** | `thermal_yolo11s` | 0.0000 | 0.0002 | 0.0000 | 0.0036 | 0.0036 | 0.000 | 0.004 | 0.0035 | 5.361 | — | 0.0000 |
| **Slice B (158)** | `dino_unet_pseudo_mask_p16c7` | 0.0391 | 0.2302 | 0.0016 | 0.1194 | **0.4893** | **0.349** | **0.510** | 0.3852 | 4.152 | — | **0.0619** |

*(All 4 source-locked detectors remain far above the `0.425` FP/image budget zero-shot on AOS integral thermal imagery; `Thermal YOLO11s` suffered near-total cross-domain collapse (`AP 0.0001`), whereas DINOv3 architectures retained non-trivial zero-shot person sensitivity.)*

---

## 4. Optical/Geometric Parameter Sensitivity (Exact Balanced Matched-Scene Factorial)

### 4.1 Contrast Adjustment (`conAHE`: `False` vs `True`, 216 paired images each) — Largest Effect, Model-Opposite!

| Model | `noAHE` (`AP / AP50 / R / FP / FROC50`) | `conAHE` (`AP / AP50 / R / FP / FROC50`) | Paired Positive-Scene `ΔAP` (`mean [min, max]`, sign) | Paired `ΔFP` (Pos / Empty `F8+F10`) |
|---|---|---|---|---|
| `thermal_frozen_full_mvr` | `0.0696 / 0.2562 / 0.2169 / 1.171 / 0.0159` | `0.0468 / 0.1944 / 0.1878 / 1.463 / 0.0820` | `-0.0235 [-0.0612, +0.0626]` (`1/6+`) | `+0.241` / `+0.444` |
| `thermal_lora_full_mvr` | `0.0841 / 0.2873 / 0.2566 / 1.190 / 0.0247` | `0.0626 / 0.2528 / 0.2813 / 1.787 / 0.0776` | `-0.0187 [-0.0580, +0.0562]` (`2/6+`) | `+0.691` / `+0.315` |
| `thermal_yolo11s` | `0.0009 / 0.0067 / 0.0088 / 0.750 / 0.0044` | `0.0000 / 0.0001 / 0.0000 / 11.009 / 0.0000` | `-0.0043 [-0.0110, +0.0000]` (`1/6+`) | `+10.951` / `+8.185` |
| **`dino_unet_pseudo_mask_p16c7`** | `0.0392 / 0.2510 / 0.4859 / 3.810 / 0.0758` | **`0.1136 / 0.4893 / 0.6287 / 4.505 / 0.2998`** | **`+0.0731 [-0.0059, +0.1684]` (`5/6+`)** | `-0.333` / **`+3.778`** |

- **`conAHE` is the single strongest lever in `Zenodo 6382373`**, boosting `DinoUNetInspired` ranked `AP` by **`2.90×`** (`0.0392 → 0.1136`), `AP50` by **`+23.8` pp** (`0.2510 → 0.4893`), and descriptive `FROC50@0.425` by **`3.95×`** (`0.0758 → 0.2998`) — hitting **`AP50 0.5418 / Recall 0.6429 / FROC50 0.3571`** on `Canonical_8_conAHE` — **at the cost of `+3.778` extra FP/image on empty forest scenes (`F8`/`F10`)** where histogram equalization amplifies background canopy noise.
- Conversely, `conAHE` **degraded ranked AP** on both Full-MVR FCOS detectors (`5/6` scenes negative for Frozen, `4/6` negative for LoRA) and triggered a **`14.7×` FP explosion** on `Thermal YOLO11s` (`0.750 → 11.009`).

### 4.2 Focal-Plane Height (`fpH` in meters, 144 imgs/level) & Composite Defocus

| Parameter / Level | `Frozen MVR` (`AP / AP50 / R / FP`) | `LoRA MVR` (`AP / AP50 / R / FP`) | `DinoUNet 16C.7` (`AP / AP50 / R / FP`) |
|---|---|---|---|
| `fpH = -0.25 m` | `0.0599 / 0.2421 / 0.2302 / 1.271` | `0.0809 / 0.3052 / 0.3122 / 1.431` | `0.0597 / 0.3093 / 0.5714 / 4.194` |
| `fpH =  0.00 m` (optimal) | **`0.0614`** `/ 0.2173 / 0.1958 / 1.319` | **`0.0836`** `/ 0.2857 / 0.2659 / 1.417` | `0.0514 / 0.2908 / 0.5489 / 4.181` |
| `fpH = +0.25 m` | `0.0444 / 0.1732 / 0.1812 / 1.361` | `0.0523 / 0.2081 / 0.2288 / 1.618` | `0.0510 / 0.2989 / 0.5516 / 4.097` |
| **Paired `fpH!=0 − 0.00 m`** | `ΔAP = -0.0147` (**`0/6+`** scenes) | `ΔAP = -0.0246` (**`0/6+`** scenes) | `ΔAP = +0.0013` (`4/6+` scenes) |
| **Defocus `0` → `1` → `2` → `3` params** | `0.0687 → 0.0584 → 0.0535 → 0.0520` (`-24.3%`) | `0.0926 → 0.0825 → 0.0703 → 0.0644` (`-30.5%`) | `0.0509 → 0.0517 → 0.0530 → 0.0535` (flat) |

- **High-consistency optical signal (`6/6` scenes):** Perturbing `fpH` away from `0.00 m` reduced ranked AP on **every single positive scene (`0/6` improved)** for both `Frozen MVR` and `LoRA MVR`, with a clear asymmetric drop at `+0.25 m` (at `untilt`, LoRA falls `-36%` from `0.0926` to `0.0590`). Composite 3-parameter defocus degraded `LoRA MVR` monotonically by `-30.5%` and `Frozen MVR` by `-24.3%`.
- **Architecture-dependent defocus tolerance:** `DinoUNetInspired` (`256×320`) was nearly invariant to `±0.25 m` height and `±2°` tilt shifts (`AP 0.0509–0.0535`), because coarse segmentation blurs out sub-meter focus perturbations while losing `AP75` sharpness (`0.0014`).
- **Signed tilt (`rx`, `ry`):** Full-MVR showed slightly higher AP at `+2°` vs `-2°` (`LoRA rx: 0.0569 → 0.0842`; `ry: 0.0609 → 0.0819`), reflecting shared terrain-slope orientation across the 6 `O1–O6` hillside flights rather than a generalizable optical law.

### 4.3 Rotation Sensitivity (Slice B, `158` imgs) & Per-Scene Dominance
- Within-scene paired `rot_nonzero − rot_000` varied widely in sign across the 6 scenes (`Frozen ΔAP = -0.0101 [−0.091, +0.084]`, `2/6+`; `LoRA ΔAP = -0.0155 [−0.166, +0.088]`, `3/6+`; `DinoUNet ΔAP = -0.0175 [−0.053, +0.022]`, `3/6+`). Because non-zero angles are scene-specific random draws, aggregate rotation-quadrant differences (`Q1–Q4`) are **partially confounded with scene identity** and are not claimed as causal orientation laws.
- **Scene/vegetation variance dominates optical variance:** Across the 6 positive scenes (`Slice A`), `DinoUNetInspired` AP ranged **`19×`** from `0.0079` (`VALID/O6`, `FP 5.41`) to `0.1539` (`TRAIN/O4`, `AP50 0.6880`, `Recall 0.7963`, `FP 1.67`), and `LoRA MVR` ranged from `0.0458` (`VALID/O6`) to `0.1696` (`TRAIN/O5`, `AP50 0.5770`).

---

## 5. Explicit `DinoUNetInspired` `min_area = 64` Small-Target Suppression Audit

Directly inspecting all 8-connected components (`>= 4 px`, `mask_threshold = 0.30`, `p90 >= 0.99`) across all `432` Slice A `256×320` FP32 probability maps **answers this question definitively with zero speculation**:

- **Measured TP connected-component area at `256×320` (`n = 1,271` all-score TPs; `1,264` above `p90 >= 0.99`):** **`min = 83 px`**, `p25 = 144 px`, `median = 175 px`, `p75 = 215 px`, `max = 451 px`.
- **True positives suppressed by `min_area = 64`:** **`0 / 1,264` (`0.0%`)**!
- **False positives removed by `min_area = 64`:** **`102 / 1,898` (`5.37%`)** of locked FPs were `< 64 px` (`min = 25 px`).

| `DinoUNetInspired` Post-Processing Variant (Slice A, `432` imgs) | `AP` | `AP50` | `AP75` | Locked `Recall` | `Recall_small` (`<1024`) | `Recall_med` | `Precision` | Locked `FP/img` | FROC `IoU50@0.425` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p90 / 0.99 / min_area = 8` | 0.0513 | 0.2882 | 0.0014 | 0.5573 | 0.5216 | 0.5633 | 0.3997 | 4.3935 | 0.0679 |
| `p90 / 0.99 / min_area = 32` | 0.0513 | 0.2882 | 0.0014 | 0.5573 | 0.5216 | 0.5633 | 0.4008 | 4.3750 | 0.0679 |
| `p90 / 0.99 / min_area = 48` | 0.0516 | 0.2898 | 0.0014 | 0.5573 | 0.5216 | 0.5633 | 0.4050 | 4.2986 | 0.0679 |
| **`p90 / 0.99 / min_area = 64` (Phase 16C.7)** | **0.0525** | **0.2952** | 0.0014 | 0.5573 | 0.5216 | 0.5633 | **0.4131** | **4.1574** | 0.0679 |
| Reference: `p16c6_orig (mean / 0.60 / area 8)` | 0.0596 | 0.3335 | 0.0014 | 0.5604 | 0.5216 | 0.5669 | 0.2565 | 8.5301 | 0.1411 |

- **Interpretation:** On `Zenodo 6382373` AOS integral imagery, `min_area = 64` did **NOT** suppress any small AOS targets (even COCO-small boxes `<1024 px²` at `512×512` still projected to `>= 227 px²` boxes and produced `>= 83 px` warm integral blobs at `256×320`). Phase 16C.7 post-processing halved cross-domain FP/img relative to Phase 16C.6 (`8.53 → 4.16`) while keeping `99.4%` of recall — yet `4.16` FP/img (`5.30` on empty scenes) confirms that cross-domain calibration (and smaller `min_area` on truly tiny-target benchmarks like `AIResQ`/`POP`) remains mandatory.

---

## 6. Artifacts & Next Recommended Bounded Experiments

- **Version-controlled artifacts:** `scripts/run_mr18a_aos_image_formation_sensitivity.py`, `tests/test_mr18a_aos_image_formation_sensitivity.py`, `docs/benchmarks/mr18a_aos_image_formation_sensitivity_2026-12-11.json`, `docs/benchmarks/mr18a_aos_image_formation_{overall,params}_2026-12-11.csv`, `docs/benchmarks/mr18a_dino_unet_min_area_ablation_2026-12-11.csv`.
- **Local outputs (outside Git):** `$LOGXY_OUTPUT_ROOT/mr18a_aos_image_formation_sensitivity/` (`frozen_protocol.json`, `manifest.csv`, `aggregate.json`, 5 CSVs, cached `DinoUNetInspired` FP32 probs, 4 charts, and 41-sheet cumulative workbook `LogXY_Benchmark_20261211_mr18a.xlsx`).
- **Recommended next bounded experiments (approval-gated downloads):**
  1. **Single + Integral Fusion (`MR-08` / `MR-17` Stage 1):** Acquire `Zenodo 4024677/YOLO.zip` (`7.96 GB`) + `Zenodo 10450971/Code.zip` (`18.84 MB`, MIT PyTorch salience fusion) to benchmark matched **Single Thermal (`SARAOS/img`) vs. Integral Thermal (`SARAOS/AOS`) vs. Single+Integral Fusion** (and published YOLOv3-SPP) — directly testing whether fusing sharp single frames with occlusion-suppressed integral frames resolves the `AP75 ~0.001–0.015` integral-blur ceiling observed here.
  2. **WiSARD (`MR-03` Stage-W0):** Acquire the `971.6 MB` single-flight multimodal `WiSARD` sample first to run a bounded structural, annotation, and RGB–thermal spatial-alignment audit (`src/forestpersons/rgb_thermal_feasibility.py`) before approving the `40.54 GB` full `WiSARDv1` release (`MR-05`/`MR-06`/`MR-07`).
