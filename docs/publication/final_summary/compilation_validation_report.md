# Compilation & Validation Report — Minimalist 4-Page Benchmark & Architecture Summary

Anchor commit: `33ddd6f` (Stages `11.1–11.12I`; **zero** references, **zero** new training, inference, W&B runs, or protected `TEST` access).

## Build & Reproduction Summary

| Check | Result |
|---|---|
| Compiler | `Tectonic 0.17.0` |
| Pages / Geometry | `4` A4 pages (`595.28 x 841.89` pts) |
| Primary PDF | `LogXY_Final_Publication_Benchmark_and_Architectures.pdf` (`66350` bytes, SHA-256 `3725cc1c36f8327cf94f96a6ac5bae980b95942cfb0341db354d90aeba96f755`) |
| Clean Editable ZIP | `Editable_LaTeX.zip` (`16` source files, SHA-256 `147886f334e8ba98b4b751cbbd43f71d705e9b5dc07cdbfa1b7143b623d5317c`) |
| Independent ZIP Rebuild | `4` pages, extracted text **100% identical** |
| LaTeX Warnings / Overfull / Underfull | **`0`** |
| References / Citations | **`0`** (omitted by request) |
| Exhibits | `2` black-box diagram sheets (`12` architectures) + `7` `booktabs` tables (`9` total) |
| All 6 Anchor Profiles Verified | **6/6 exact match** against source CSVs |
| Preserved Workbooks Verified | `19` (`Stage 11.12I` 165-sheet SHA-256 `14ea8284f0f1b6f4c89313199b12e094d5fe0b6c1f411689b89172b96992c7e2`) |
| Bibliographies Preserved | `225` internship / `237` publication (unchanged) |
| Frozen Winner Status | `frozen_winner_changed = false` (`vits16_pseudo_16c7, min_area=64`) |
| Protected `TEST` Accessed | `false` (all 5 locks intact) |
| Stage `11.13` Started | `false` |

## Anchor Profile Verification

| Selected Architecture | R25 micro | R50 | AP50 | FP25/img | Empty FP | Source CSV |
|---|---:|---:|---:|---:|---:|---|
| Original ViT-S + Dino U-Net + consensus | 98.44% | 55.13% | 31.43% | 0.3333 | 0.0000 | `docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv` |
| SAT-distilled ViT-S + consensus | 93.75% | 71.87% | 61.11% | 0.3333 | 0.0000 | `docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv` |
| Original + distilled dual-decoder refinement | 98.44% | 75.22% | 57.73% | 0.3333 | 0.0000 | `docs/publication/stage_11_12f/aos_40vp_experiments_e1_to_e12.csv` |
| Original thermal + RGB LoRA FCOS WBF | 98.96% | 73.31% | 58.47% | 0.4000 | 0.0000 | `docs/publication/stage_11_12a/main_systems_A_to_I.csv` |
| Tri-branch thermal--RGB fusion | 98.44% | 85.54% | 71.26% | 0.3667 | 0.0000 | `docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv` |
| Distilled thermal + RGB pre-consensus fusion | 94.79% | 87.34% | 86.30% | 0.4000 | 0.0000 | `docs/publication/stage_11_12g/aos_40vp_experiments_e1_to_e11.csv` |
