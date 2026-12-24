# LogXY Publication Results Brief — Davide Handoff (Stages 11.1–11.11)

- **Format:** Compact benchmark & claim brief (no LaTeX, no manuscript prose) | **Date:** 2026-12-24
- **Sources:** `claim_traceability_matrix.csv` · `eaai_grsl_artifact_index.csv` · `LogXY_Publication_Benchmark_Stage11_10.xlsx` (`87` sheets)

## 1. What Was Done (Stages 11.1–11.10) & Lock Status

- **11.1:** Literature & novelty audit (`237`-entry pub bib = `225` preserved + `12` new); Plan A (GRSL) vs Plan B (EAAI) scoped.
- **11.2:** `ViT-L/16 SAT-493M` + Dino U-Net (`IR val600` + `AOS MR-25`, W&B `2gws6vns`).
- **11.3:** 3-way control `ViT-S Web` vs `ViT-L Web` vs `ViT-L SAT-493M` (W&B `itpeu0s5`).
- **11.4:** `DINOvTree-B QT` audit (`freeze_backbone=False`) + 4-arm RGB/IR/AOS transfer (W&B `mxhetvsq`).
- **11.5:** `ViT-S/16 Web` vs `ConvNeXt-Tiny Web` speed/accuracy benchmark (`1.41–1.70×` faster, W&B `8u1kvsar`).
- **11.6:** Cross-representation `Thermal→AOS` Feature KD (6-fold LOSO, `13` ckpts, W&B `b1sihjtp`).
- **11.7:** Collision-guarded spatial InfoNCE KD (`Arm 2/2b`, `15` new ckpts, W&B `7k5jra02`).
- **11.8:** Non-circular 3-tier boundary/occlusion audit (`0` real masks; `36` MR-29 scenes; W&B `v19jh4x2`).
- **11.9:** `B=5,000` bootstrap + Holm–Bonferroni (`71` tests), 3-seed (`8` new ckpts), `cal100` (`B=200`), `POP dev200` (W&B `qn84fsjt`).
- **11.10:** Frozen `15`-system matrix, `16` audited claims, GRSL/EAAI blueprints (`87`-sheet wb `ea3357df...`, W&B `jf1sryv3`).
- **Locks:** `test1376`, AOS `F0–F7/F9/F11`, POP `protected_test900.json`, `AIResQ_Benchmark.zip` untouched · `10` workbooks SHA-256 locked · bibs `225/237` unchanged.

## 2. Core Benchmark Table (`matched_a64`: `mask=0.30, min_area=64, p90, thr=0.99`)

| Model | AOS FROC25 | AOS R25 | AOS FP25 | Empty FP | IR R50 | IR F1@50 | IR AP75 | Syn visBIoU | Syn BF1 | POP ZS R50 | POP FP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-S/16 Web (16C.7, a64) | 0.9948 | 0.9844 | 0.3333 | 0.0 | 0.955 | 0.8445 | 0.7938 | 0.1566 | 0.5051 | 0.1587 | 2.9 |
| ViT-S Box-Mask (a64) | 0.3594 | 0.3698 | 0.6333 | 0.0 | 0.9617 | 0.7688 | 0.1059 | 0.004 | 0.0397 | 0.2251 | 2.525 |
| ViT-L SAT-493M (a64) | 0.9531 | 0.9219 | 0.3 | 0.0 | 0.9733 | 0.8601 | 0.8195 | 0.163 | 0.4901 | 0.1568 | 2.94 |
| ConvNeXt-Tiny Web (a64) | 0.9844 | 0.9688 | 0.3667 | 0.0833 | 0.94 | 0.8468 | 0.8265 | 0.1483 | 0.4853 | 0.1956 | 2.2 |
| DINOvTree-B QT (a64) | 0.9375 | 0.9479 | 0.5 | 0.2167 | 0.9467 | 0.8889 | 0.786 | 0.1687 | 0.5128 | 0.1863 | 0.645 |
| Arm 0 (NoKD, a64) | 0.9844 | 0.9792 | 0.2667 | 0.0 | 0.9467 | 0.8286 | 0.7797 | 0.1621 | 0.5144 | 0.2122 | 2.09 |
| Arm 1 (Feat KD, a64) | 0.9688 | 0.9583 | 0.3 | 0.0167 | 0.9233 | 0.8445 | 0.7169 | 0.2033 | 0.5367 | 0.1218 | 0.985 |
| Arm 2 (Ctr KD, a64) | 0.9583 | 0.9219 | 0.3 | 0.0833 | 0.9133 | 0.8386 | 0.6523 | 0.1933 | 0.5393 | 0.1273 | 1.28 |

- **Refs (not in 8-row grid):** `YOLO11s` hist AOS `FROC25=0.4063, R25=0.3777, FP25=0.5667` · `MR-28 F-P2b` `R25=0.9883, AP50=0.5558, FP25=0.3333` · `MR-28 F-P1a` `AP50=0.9080, FP25=0.4667` (over `0.425`).

## 3. Key Verified Deltas (`p_holm`), 3-Seed Stability & `cal100` HPO

- **Pseudo − Box (AOS MR-25, `n=6` scenes):** `ΔR25=+0.57516`, `p_exact=0.03125`, `p_holm=0.003199` (`6/6` wins).
- **Pseudo − Box (IR `val600`, `n=600`):** `ΔFP50=-0.23333`, `p_holm=0.009598`; `AP75 0.7938 vs 0.1059`.
- **Pseudo − Box (Tier 2 syn, `n=48`):** `Δvis_BIoU=+0.15261`, `p_holm=0.003498`; `HD95 6.39 vs 16.21 px`.
- **ViT-L SAT − Web (IR `val600`):** `ΔR50=+0.04333`, `p_holm=0.009598`; POP recal `+0.06067` (`p_holm=0.003199`).
- **KD − Arm 0 (Tier 2 syn `vis_BIoU`):** `Arm 1 +0.04116` / `Arm 2 +0.03119` (`p_holm=0.003498`); IR `R50` drops `-0.02333`/`-0.03333` (`p_holm=0.015197/0.009598`).
- **KD − Arm 0 (POP ZS `R50`):** `Arm 1 -0.0725` / `Arm 2 -0.06792` (`p_holm=0.003199`).
- **3-Seed (`20261210–20261212`) AOS `a64 R25`:** `Arm 0 0.9705±0.008` (`CV=0.82%`) · `ConvNeXt-T 0.9532±0.0317` · `Arm 1 O6 0.8182±0.0` · `Arm 2 O6 0.8636±0.0455`.
- **3-Seed IR `a64 F1@50`:** `Arm 0 0.8017±0.0443` · `ConvNeXt-T 0.8104±0.0895` · `Arm 1 O6 0.8326±0.0167` · `Arm 2 O6 0.8482±0.0244`.
- **`cal100` HPO `P(min_area < 64)` (`B=200`):** `ConvNeXt-T 0.68` · `ViT-L SAT 0.66` · `ViT-S Box 0.6` · `Arm 0 0.59` (`H=2.20 b`) vs `ViT-S Pseudo 0.0` (`P(=64)=0.945`).

## 4. Frozen Decisions & Dropped Claims

- **Primary Winner:** `DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area=64)` (`2fede9b9...`; `23.6/33.6 ms/img`; `empty_FP=0.0`).
- **Complementary:** `ViT-L SAT-493M` (IR recall `0.9733`, `4.6×` slower) · `ConvNeXt-T` (`1.70×` faster AOS, `IR AP75=0.8265`) · `DINOvTree-B` (RGB FP `0.345→0.225`, null IR/AOS) · `Arm 1/2` KD (syn BIoU↑, IR frag `17/26`).
- **Venue Gate:** **Plan A (IEEE GRSL):** `≤5.0` pp, `3T+4F`, `$0` GRSS / `$460` non-member · **Plan B (Elsevier EAAI, rec.):** `10–14` pp, `6T+8F`, full negative results.
- **DROP `C13`:** Single-seed `±0.02` IR `F1@50` gaps (within seed SD `0.044–0.090`).
- **DROP `C14`:** Real-world pixel-level human silhouettes (`0` real pixel masks locally; Tier 2 synthetic only).
- **DROP `C15`:** `Arm 2 > Arm 1 / 16C.7` on `n=6` AOS scenes (`p_holm=0.819 / 0.224`; `p_exact min=0.03125`).
- **DROP `C16`:** Generalized out-of-domain robustness on `POP dev200` (`ZS R50=0.12–0.23`, `9/10` violate `0.425` FP after recal; locked `AIResQ R50≤0.0288`).

## 5. Stage 11.12 Closure Status

| Action Item | Status | Resolution |
|---|---|---|
| Meta+ / `SAT-439M` → `SAT-493M` | `verified` | Typo resolved; `vitl16-sat493m` cached (`4e6356d9...`), tested Stages 11.2/11.3/11.9 |
| `facebook/dinov3-vit7b16-pretrain-sat493m` | `pending_gpu_check` | Gated ~7B (~28 GB FP32); optional B200/2×RTX only, not required |
| `RolnickLab/DINOvTree` + ViT vs ConvNeXt-T | `verified` | `dinovtreeb_quebectrees.pth` (`3ca1cae2...`, 211/211); 5-seed RTX `pending_gpu_check` |
| Thermal→AOS KD (`Arm 0/1/2` + layer-up) | `pending_gpu_check` | `Arm 0/1/2` verified; custom layer-up code unreceived (`stage_11_12` gate ready) |
| Venue priority (`Plan B` first) | `verified` | **Primary:** EAAI (`6T+8F`, `10–14` pp) · **Secondary:** GRSL (`3T+4F`, `≤5` pp) |
| `C13–C16`, `SAT-439M` literal, `WAN 2.2` | `dropped` | Downgraded claims, typo alias, and unscoped B200 stream excluded |

## 6. Stage 11.12A–11.12E Combined Selection (`129`-sheet wb `920f11bb...`, W&B `pyj4xjr2`)

| Profile | Winner (`≤0.425 FP`) | Key Metrics | Note |
|---|---|---|---|
| AOS Thermal MV | **`ViT-S 16C.7` [FROZEN]** | `R25m=0.9844, FROC25=0.9948, emp=0.0` | `E10a` `1.75×` faster (`89.5 ms`) |
| AOS RGB–T MV | `MR-28 B P2b Rescue` | `R25m=0.9896, AP50=0.5558, FP=0.3333` | `11.12A E` NS (`p_holm=1.0`) |
| Max Loc (0-cost) | `11.12D Arm 3 (SAT KD)` | `AP50=0.6111, R50=0.7187, emp=0.0` | `R25m=0.9375`; `P1a` FP=`0.467` |
| IR Recall+FP | `11.12C E4a WBF SAT` | `R50=0.9733, FP50=0.2883, AP75=0.8223` | Beats `ViT-S` & `Web Ctrl` |
| IR FP Reduction | `11.12B E6a/b Blend50` | `FP50=0.2200, AP75=0.8344, F1=0.8790` | POP ZS FP `2.90→1.51` |
| Cross-Dataset | No universal winner | `POP ZS FP=0.61–4.57`, `AIResQ≤0.029` | CNX recal `FP=0.315` only |

- **Status:** `C01–C26` (`11/11/4`) · `frozen_winner_changed=false` · optional promotions await approval · stopped before `11.13`.
